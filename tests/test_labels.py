import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rsna_knee.constants import LABELS
from rsna_knee.labels import extract
from rsna_knee.labels.prompts import LABEL_GUIDE, SYSTEM_PROMPT, user_message
from rsna_knee.labels.schema import LABEL_KEYS, output_schema, validate_extraction
from rsna_knee.labels.targets import (
    build_training_targets,
    calibrate,
    categories_frame,
    crossfit_quality,
    default_mapping,
    soft_targets,
)


def make_extraction(status: str = "absent", grade: str = "none", **overrides) -> dict:
    findings = {k: {"evidence": "", "status": status, "grade": grade} for k in LABEL_KEYS.values()}
    for key, (s, g) in overrides.items():
        findings[key] = {"evidence": "x", "status": s, "grade": g}
    return {"language": "en", "postoperative": False, "limited_exam": False, "findings": findings}


def fake_message(payload: dict | str, stop_reason: str = "end_turn"):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    usage = SimpleNamespace(input_tokens=3000, output_tokens=1500, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop_reason, stop_details=None, usage=usage, content=[SimpleNamespace(type="text", text=text)])


def test_prompt_covers_every_label_and_is_report_independent():
    for key in LABEL_KEYS.values():
        assert f"### {key}" in SYSTEM_PROMPT
    assert set(LABEL_GUIDE) == set(LABEL_KEYS.values())
    # The report goes only in the user turn, so the system prefix stays cacheable.
    assert "<report>" in user_message("abc") and "abc" not in SYSTEM_PROMPT


def test_schema_is_strict():
    s = output_schema()
    assert s["additionalProperties"] is False
    f = s["properties"]["findings"]
    assert set(f["required"]) == set(LABEL_KEYS.values())
    assert f["properties"]["acl"]["required"] == ["evidence", "status", "grade"]


def test_validate_rejects_bad_status():
    bad = make_extraction()
    bad["findings"]["acl"]["status"] = "yes"
    with pytest.raises(ValueError):
        validate_extraction(bad)


def test_request_params_shape():
    p = extract.request_params("report text")
    assert p["model"] == "claude-opus-5-5"
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert p["output_config"]["effort"] == "medium"
    assert "thinking" not in p  # Opus 5.5 runs adaptive thinking by default


def test_parse_message_handles_refusal_and_truncation():
    ok = make_extraction()
    assert extract.parse_message(fake_message(ok)) == ok
    with pytest.raises(extract.ExtractionError, match="refused"):
        extract.parse_message(fake_message("", stop_reason="refusal"))
    with pytest.raises(extract.ExtractionError, match="max_tokens"):
        extract.parse_message(fake_message("{", stop_reason="max_tokens"))
    with pytest.raises(extract.ExtractionError, match="invalid JSON"):
        extract.parse_message(fake_message("{not json"))


def test_run_sync_uses_fallbacks_and_resumes(tmp_path):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "bad" in kwargs["messages"][0]["content"]:
            return fake_message("", stop_reason="refusal")
        return fake_message(make_extraction())

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    cache = tmp_path / "ext.jsonl"
    reports = {"s1": "fine", "s2": "bad report", "s3": "  "}
    failures = extract.run_sync(reports, cache, client=client, progress=False)
    assert set(failures) == {"s2"}
    assert calls[0]["fallbacks"] == "default"
    assert calls[0]["betas"] == ["server-side-fallback-2026-07-01"]
    assert len(calls) == 2  # blank report skipped
    # Second run only retries what is not cached yet.
    calls.clear()
    extract.run_sync(reports, cache, client=client, progress=False)
    assert len(calls) == 1 and set(extract.load_cache(cache)) == {"s1"}


def test_cache_ignores_other_prompt_versions(tmp_path):
    cache = tmp_path / "ext.jsonl"
    cache.write_text(json.dumps({"study_id": "old", "prompt_version": "v0", "extraction": {}}) + "\n")
    extract.append_cache(cache, "new", make_extraction(), "m")
    assert set(extract.load_cache(cache)) == {"new"}


def test_trace_category_and_default_mapping():
    ext = {"a": make_extraction(effusion=("probable", "trace"), acl=("definite", "severe"))}
    cats = categories_frame(ext)
    assert cats.at["a", "Effusion"] == "trace"
    soft = soft_targets(cats, default_mapping())
    assert soft.at["a", "ACL"] > 0.9 and soft.at["a", "MCL"] < 0.1


def test_calibration_moves_toward_gold_but_is_smoothed():
    # Gold says every "trace" effusion is positive.
    ids = [f"s{i}" for i in range(8)]
    ext = {s: make_extraction(effusion=("probable", "trace")) for s in ids}
    cats = categories_frame(ext)
    gold = pd.DataFrame(0.0, index=ids, columns=LABELS)
    gold["Effusion"] = 1.0
    m = calibrate(cats, gold, strength=4.0)
    p = m.at["Effusion", "trace"]
    assert default_mapping().at["Effusion", "trace"] < p < 1.0
    assert np.isclose(p, (8 + 4 * 0.40) / 12)


def test_training_targets_prefer_gold():
    ext = {"g": make_extraction(acl=("definite", "severe")), "r": make_extraction()}
    gold = pd.DataFrame(np.nan, index=["g", "r", "none"], columns=LABELS)
    gold.loc["g"] = 0.0
    t = build_training_targets(["g", "r", "none"], ext, gold, default_mapping(), gold_weight=3.0)
    assert t.at["g", "ACL"] == 0.0 and t.at["g", "weight"] == 3.0 and t.at["g", "is_gold"]
    assert t.at["r", "ACL"] < 0.1 and not t.at["r", "is_gold"]
    assert t.loc["none", LABELS].isna().all()


def test_crossfit_quality_perfect_extractor():
    rng = np.random.default_rng(1)
    ids = [f"s{i}" for i in range(30)]
    gold = pd.DataFrame(rng.integers(0, 2, (30, len(LABELS))).astype(float), index=ids, columns=LABELS)
    ext = {
        s: make_extraction(**{LABEL_KEYS[l]: ("definite", "moderate") if gold.at[s, l] else ("absent", "none") for l in LABELS})
        for s in ids
    }
    q = crossfit_quality(categories_frame(ext), gold)
    assert q.min() > 0.99


def test_estimate_cost_from_cached_usage(tmp_path):
    cache = tmp_path / "ext.jsonl"
    assert extract.estimate_cost(cache, 100) is None
    extract.append_cache(cache, "a", make_extraction(), "m", fake_message(make_extraction()).usage)
    est = extract.estimate_cost(cache, 1000, batch=True)
    per = (3000 * 4.0 + 1500 * 20.0) / 1e6 * 0.5
    assert est["sample"] == 1 and abs(est["total_usd"] - per * 1000) < 1e-9
