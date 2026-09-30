"""Output schema for report label extraction.

Design rule: *extract rich, decide cheap*. The LLM records what the report says
(certainty + grade + a verbatim quote) and does not decide what counts as a
positive training label. That decision lives in ``targets.py``, where it is
calibrated against the ~58 gold-labelled studies. Changing the mapping costs
nothing; re-running the LLM over 4,000+ reports costs money and hours.
"""

from __future__ import annotations

from rsna_knee.constants import LABELS

# JSON-safe key for each competition label, in LABELS order.
LABEL_KEYS: dict[str, str] = {
    "ACL": "acl",
    "MCL": "mcl",
    "Medial Meniscus": "medial_meniscus",
    "Lateral Meniscus": "lateral_meniscus",
    "Medial OA": "medial_oa",
    "Lateral OA": "lateral_oa",
    "PF OA": "pf_oa",
    "Effusion": "effusion",
    "Synovitis": "synovitis",
    "Baker's": "bakers_cyst",
    "Contusion": "contusion",
    "Fracture": "fracture",
}
assert list(LABEL_KEYS) == LABELS

# Ordered from most to least certain. "not_mentioned" is kept apart from
# "absent": radiologists often skip normal structures, and how often an
# unmentioned finding is truly absent differs by label (e.g. a missed small
# Baker's cyst vs. a never-missed fracture). targets.py learns that per label.
STATUSES: list[str] = ["definite", "probable", "possible", "absent", "not_mentioned"]

GRADES: list[str] = ["none", "trace", "mild", "moderate", "severe", "unspecified"]


def _finding_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            # The quote comes first so the model grounds its decision in the
            # text before committing to a status.
            "evidence": {
                "type": "string",
                "description": "Verbatim quote (original language, <=30 words) supporting the status; empty string if not mentioned.",
            },
            "status": {"type": "string", "enum": STATUSES},
            "grade": {"type": "string", "enum": GRADES},
        },
        "required": ["evidence", "status", "grade"],
        "additionalProperties": False,
    }


def output_schema() -> dict:
    """JSON schema passed to ``output_config.format``."""
    return {
        "type": "object",
        "properties": {
            "language": {"type": "string", "description": "ISO 639-1 code of the report language."},
            "postoperative": {
                "type": "boolean",
                "description": "True if the report describes prior knee surgery (reconstruction, meniscectomy, arthroplasty, hardware).",
            },
            "limited_exam": {
                "type": "boolean",
                "description": "True if the report says image quality or the exam is limited/non-diagnostic.",
            },
            "findings": {
                "type": "object",
                "properties": {key: _finding_schema() for key in LABEL_KEYS.values()},
                "required": list(LABEL_KEYS.values()),
                "additionalProperties": False,
            },
        },
        "required": ["language", "postoperative", "limited_exam", "findings"],
        "additionalProperties": False,
    }


def validate_extraction(obj: dict) -> dict:
    """Raise ``ValueError`` if ``obj`` does not match the schema; return it otherwise.

    Structured outputs already guarantee this, but results are cached to disk
    and may be hand-edited, so re-check on load.
    """
    if not isinstance(obj, dict) or "findings" not in obj:
        raise ValueError("extraction must be an object with 'findings'")
    findings = obj["findings"]
    for key in LABEL_KEYS.values():
        f = findings.get(key)
        if not isinstance(f, dict):
            raise ValueError(f"missing finding {key!r}")
        if f.get("status") not in STATUSES:
            raise ValueError(f"{key}: bad status {f.get('status')!r}")
        if f.get("grade") not in GRADES:
            raise ValueError(f"{key}: bad grade {f.get('grade')!r}")
    return obj
