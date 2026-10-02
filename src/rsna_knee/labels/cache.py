"""JSONL cache of report extractions (no API dependency).

One record per line: study_id, prompt_version (which extractor produced it),
model, extraction and optional token usage. Readers can filter to a single
version so outputs from different prompts or extractors are never mixed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_cache(path: str | Path, version: str | None = None) -> dict[str, dict]:
    """Map study id to extraction. ``version=None`` accepts any; later lines win."""
    out: dict[str, dict] = {}
    path = Path(path)
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if version is None or rec.get("prompt_version") == version:
                out[rec["study_id"]] = rec["extraction"]
    return out


def append_cache(
    path: str | Path, study_id: str, extraction: dict, model: str, version: str, usage: Any = None
) -> None:
    rec = {"study_id": study_id, "prompt_version": version, "model": model, "extraction": extraction}
    if usage is not None:
        rec["usage"] = {
            "input_tokens": getattr(usage, "input_tokens", 0) or 0,
            "output_tokens": getattr(usage, "output_tokens", 0) or 0,
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
