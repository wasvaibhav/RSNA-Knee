"""Run report extraction with the Claude API.

Two paths, used in this order:

* ``run_batch``: the Message Batches API for the bulk pass (4,000+ reports).
  It costs 50% of standard pricing, has no rate-limit babysitting, and nothing
  needs to be interactive.
* ``run_sync``: standard requests for the stragglers (errored, expired or
  refused batch items) and for fast prompt iteration on the gold studies. The
  Batches API rejects server-side ``fallbacks``, so this path also enables
  ``fallbacks="default"``: a request declined by a safety classifier is
  re-run on Anthropic's recommended fallback model rather than lost.

Results are appended to a JSONL cache keyed by (study, prompt version). Every
run is resumable, and a prompt change never mixes old and new outputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from rsna_knee.labels.prompts import PROMPT_VERSION, SYSTEM_PROMPT, user_message
from rsna_knee.labels.schema import output_schema, validate_extraction

DEFAULT_MODEL = "claude-opus-5-5"
# Extraction is reading comprehension, not open-ended reasoning. Medium effort
# is the model's default; it is set explicitly so the choice is visible and
# can be swept (low/medium/high) against the gold studies.
DEFAULT_EFFORT = "medium"
MAX_TOKENS = 8000  # adaptive thinking + ~1.5k tokens of JSON


class ExtractionError(RuntimeError):
    pass


def request_params(report: str, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT) -> dict[str, Any]:
    """Messages API parameters for one report (shared by batch and sync paths)."""
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_message(report)}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": output_schema()},
        },
    }


def parse_message(message: Any) -> dict:
    """Extract and validate the JSON payload from a Messages API response."""
    if message.stop_reason == "refusal":
        category = getattr(message.stop_details, "category", None) if message.stop_details else None
        raise ExtractionError(f"refused (category={category})")
    if message.stop_reason == "max_tokens":
        raise ExtractionError("hit max_tokens before finishing the JSON")
    text = next((b.text for b in message.content if b.type == "text"), None)
    if text is None:
        raise ExtractionError("no text block in response")
    try:
        return validate_extraction(json.loads(text))
    except (json.JSONDecodeError, ValueError) as e:
        raise ExtractionError(f"invalid JSON payload: {e}") from e


# ---------------------------------------------------------------- cache I/O


def cache_key(study_id: str) -> str:
    return f"{PROMPT_VERSION}:{study_id}"


def load_cache(path: str | Path) -> dict[str, dict]:
    """Map study id to extraction for the *current* prompt version."""
    out: dict[str, dict] = {}
    path = Path(path)
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("prompt_version") == PROMPT_VERSION:
                out[rec["study_id"]] = rec["extraction"]
    return out


def append_cache(path: str | Path, study_id: str, extraction: dict, model: str, usage: Any = None) -> None:
    rec = {"study_id": study_id, "prompt_version": PROMPT_VERSION, "model": model, "extraction": extraction}
    if usage is not None:
        rec["usage"] = {
            "input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _pending(reports: dict[str, str], cache_path: str | Path) -> dict[str, str]:
    done = load_cache(cache_path)
    return {sid: r for sid, r in reports.items() if sid not in done and isinstance(r, str) and r.strip()}


# ---------------------------------------------------------------- batch path


def submit_batch(
    client: anthropic.Anthropic,
    reports: dict[str, str],
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
) -> str:
    requests = [
        Request(
            # custom_id must be <=64 chars; StudyInstanceUIDs fit.
            custom_id=sid,
            params=MessageCreateParamsNonStreaming(**request_params(report, model, effort)),
        )
        for sid, report in reports.items()
    ]
    batch = client.messages.batches.create(requests=requests)
    return batch.id


def collect_batch(
    client: anthropic.Anthropic,
    batch_id: str,
    cache_path: str | Path,
    model: str,
    poll_seconds: int = 60,
) -> dict[str, str]:
    """Wait for a batch, write successes to the cache, return {study_id: failure reason}."""
    while client.messages.batches.retrieve(batch_id).processing_status != "ended":
        time.sleep(poll_seconds)
    failures: dict[str, str] = {}
    # Results arrive in any order; custom_id is the key.
    for result in client.messages.batches.results(batch_id):
        sid = result.custom_id
        if result.result.type != "succeeded":
            failures[sid] = result.result.type
            continue
        try:
            msg = result.result.message
            append_cache(cache_path, sid, parse_message(msg), model, msg.usage)
        except ExtractionError as e:
            failures[sid] = str(e)
    return failures


def run_batch(
    reports: dict[str, str],
    cache_path: str | Path,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    client: anthropic.Anthropic | None = None,
    state_path: str | Path | None = None,
) -> dict[str, str]:
    """Extract every uncached report through the Batches API. Returns failures."""
    client = client or anthropic.Anthropic()
    todo = _pending(reports, cache_path)
    if not todo:
        return {}
    state_path = Path(state_path or f"{cache_path}.batch_id")
    # Resume a batch that was submitted before this process was interrupted.
    batch_id = state_path.read_text().strip() if state_path.exists() else submit_batch(client, todo, model, effort)
    state_path.write_text(batch_id)
    failures = collect_batch(client, batch_id, cache_path, model)
    state_path.unlink(missing_ok=True)
    return failures


# ---------------------------------------------------------------- sync path


def extract_one(
    client: anthropic.Anthropic,
    report: str,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
) -> tuple[dict, Any]:
    """Returns (extraction, usage)."""
    message = client.beta.messages.create(
        **request_params(report, model, effort),
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    return parse_message(message), message.usage


def run_sync(
    reports: dict[str, str],
    cache_path: str | Path,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    client: anthropic.Anthropic | None = None,
    progress: bool = True,
) -> dict[str, str]:
    """Extract uncached reports one request at a time. Returns failures."""
    client = client or anthropic.Anthropic()
    failures: dict[str, str] = {}
    todo = _pending(reports, cache_path)
    for i, (sid, report) in enumerate(todo.items(), 1):
        try:
            extraction, usage = extract_one(client, report, model, effort)
            append_cache(cache_path, sid, extraction, model, usage)
        except ExtractionError as e:
            failures[sid] = str(e)
        except anthropic.BadRequestError as e:
            # Not retryable: the request itself is wrong; surface it, don't loop.
            failures[sid] = f"bad request: {e.message}"
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            # The SDK already retried; record and move on so one bad minute
            # doesn't stop the run. Re-running picks these up from the cache gap.
            failures[sid] = f"transient: {type(e).__name__}"
        if progress and i % 25 == 0:
            print(f"[extract] {i}/{len(todo)} done, {len(failures)} failed", flush=True)
    return failures


def reports_from_frame(df: Any, id_col: str = "StudyInstanceUID", text_col: str = "Report") -> dict[str, str]:
    return {str(sid): rep for sid, rep in zip(df[id_col], df[text_col]) if isinstance(rep, str)}



# USD per million tokens (standard API). Batches are billed at 50%.
PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.20},
}


def estimate_cost(cache_path: str | Path, n_reports: int, model: str = DEFAULT_MODEL, batch: bool = True) -> dict | None:
    """Project the cost of extracting ``n_reports`` from token usage already in the cache.

    Uses the mean usage of cached records (e.g. the gold pass). Cache-write
    tokens are priced as input, which slightly underestimates them. Returns
    None when there is no usage to extrapolate from or no price for the model.
    """
    price = PRICES.get(model)
    path = Path(cache_path)
    if price is None or not path.exists():
        return None
    usages = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("prompt_version") == PROMPT_VERSION and "usage" in rec:
                    usages.append(rec["usage"])
    if not usages:
        return None
    mean = {k: sum(u.get(k, 0) for u in usages) / len(usages) for k in usages[0]}
    per_report = (
        (mean["input_tokens"] + mean.get("cache_creation_input_tokens", 0)) * price["input"]
        + mean.get("cache_read_input_tokens", 0) * price["cache_read"]
        + mean["output_tokens"] * price["output"]
    ) / 1e6
    factor = 0.5 if batch else 1.0
    return {"per_report_usd": per_report * factor, "total_usd": per_report * factor * n_reports, "sample": len(usages)}
