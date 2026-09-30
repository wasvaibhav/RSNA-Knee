"""Prompt for turning free-text knee MRI reports into structured findings.

How the prompt is built (see docs/PROMPT_DESIGN.md for the reasoning):

1. One source of truth. ``LABEL_GUIDE`` defines every label once, and the prompt
   is rendered from it, so the definitions, schema and docs cannot drift apart.
2. The system prompt is identical for every report. Only the report text
   changes, in the user turn. That keeps the prefix cacheable and makes any
   difference between two outputs attributable to the report alone.
3. Say why, not just what. The model is told the labels train an image model,
   which is why "what is visible on this exam" beats "what the patient has
   had". That one sentence settles many edge cases (old surgery, prior exams)
   without listing them all.
4. Explicit boundaries only where radiology language is genuinely ambiguous
   (trace effusion, degenerative marrow edema vs. contusion, hedging words).
   Everything else is left to the model's own medical knowledge.
5. The model records, the code decides. Output is certainty + grade + a quote.
   Mapping that to a 0-1 training target is done downstream and calibrated
   on the gold studies.
"""

from __future__ import annotations

from rsna_knee.labels.schema import LABEL_KEYS

PROMPT_VERSION = "v1"

# (definition, boundary notes) for each label key. Edit here; everything else follows.
LABEL_GUIDE: dict[str, tuple[str, str]] = {
    "acl": (
        "Anterior cruciate ligament abnormality: partial or complete tear, sprain, "
        "or tear/insufficiency of an ACL graft.",
        "Mucoid degeneration without tear: status 'possible', grade 'mild'. "
        "Intact ACL graft: 'absent' (set postoperative=true).",
    ),
    "mcl": (
        "Medial collateral ligament abnormality: sprain (any grade), partial or complete tear, "
        "or thickening from prior injury.",
        "Periligamentous edema alone counts as a low-grade sprain ('probable', 'mild').",
    ),
    "medial_meniscus": (
        "Medial meniscus tear of any pattern (horizontal, radial, root, bucket-handle, complex), "
        "maceration, extrusion with tear, or post-meniscectomy re-tear.",
        "Intrasubstance degeneration/signal that does not reach an articular surface: "
        "'possible', grade 'mild'. Blunting after known partial meniscectomy without new tear: 'absent'.",
    ),
    "lateral_meniscus": (
        "Lateral meniscus tear of any pattern, maceration, or discoid meniscus with tear.",
        "Same degeneration and post-surgical rules as the medial meniscus.",
    ),
    "medial_oa": (
        "Osteoarthritis of the medial tibiofemoral compartment: cartilage loss, osteophytes, "
        "subchondral sclerosis/cysts/edema, joint-space narrowing.",
        "Grade by cartilage loss: focal/superficial = 'mild', partial-thickness = 'moderate', "
        "full-thickness/bone-on-bone = 'severe'. Generalised 'tricompartmental OA' counts for "
        "medial, lateral and patellofemoral.",
    ),
    "lateral_oa": (
        "Osteoarthritis of the lateral tibiofemoral compartment (same features as medial).",
        "Same grading rules as medial OA.",
    ),
    "pf_oa": (
        "Patellofemoral osteoarthritis: patellar or trochlear cartilage loss, osteophytes, "
        "chondromalacia patellae.",
        "Chondromalacia grade 1 = 'mild', grade 2-3 = 'moderate', grade 4 = 'severe'.",
    ),
    "effusion": (
        "Knee joint effusion (fluid in the joint/suprapatellar recess), including hemarthrosis "
        "and lipohemarthrosis.",
        "'Physiologic', 'trace' or 'minimal' fluid: status 'probable', grade 'trace' "
        "(the gold labels decide whether trace counts).",
    ),
    "synovitis": (
        "Synovitis: synovial thickening or enhancement, effusion-synovitis, Hoffa fat-pad synovitis, "
        "or proliferative synovial disease.",
        "Effusion alone is not synovitis.",
    ),
    "bakers_cyst": (
        "Baker's (popliteal) cyst, including a ruptured or leaking cyst.",
        "Other ganglion or parameniscal cysts are not Baker's cysts.",
    ),
    "contusion": (
        "Bone contusion / bone bruise: traumatic bone marrow edema without a fracture line.",
        "Subchondral marrow edema next to degenerative cartilage loss is OA, not contusion. "
        "Edema that surrounds a fracture belongs to fracture; report contusion only for "
        "separate bruised areas.",
    ),
    "fracture": (
        "Any fracture: tibial plateau, femoral condyle, patella, fibular head, avulsion "
        "(e.g. Segond), osteochondral, stress or insufficiency fracture.",
        "Subchondral insufficiency fracture (SIFK/SONK) counts. Healed fracture with no "
        "residual edema or line: 'possible', grade 'mild'.",
    ),
}
assert set(LABEL_GUIDE) == set(LABEL_KEYS.values())

_STATUS_GUIDE = """\
- definite: stated as present without hedging ("tear of the ACL", "moderate effusion").
- probable: likely but hedged ("likely", "probable", "consistent with", "suggestive of"), \
or explicitly minimal/low-grade as the label notes instruct.
- possible: genuinely uncertain ("possible", "cannot exclude", "questionable", "may represent", \
"differential includes"), or a borderline finding the label notes send here.
- absent: explicitly normal or negated ("intact", "no tear", "no effusion", "unremarkable ligaments").
- not_mentioned: the report says nothing about this structure or finding."""

_GRADE_GUIDE = """\
- none: use with status absent / not_mentioned.
- trace, mild, moderate, severe: the report's own severity words (any language), or the label notes.
- unspecified: present or possible, but the report gives no severity."""


def _render_label_guide() -> str:
    lines = []
    for key, (definition, notes) in LABEL_GUIDE.items():
        lines.append(f"### {key}\n{definition}\nBoundary notes: {notes}")
    return "\n\n".join(lines)


SYSTEM_PROMPT = f"""\
You read knee MRI radiology reports and record, for twelve findings, what the report says \
about each one.

## Why this matters
Your output becomes training labels for an image model that sees only the MRI images of \
this same exam, never the report. So record what the report says is visible on *this* \
exam. Past surgery, earlier exams or clinical history matter only if the report describes \
the finding on the current images. Accuracy matters more than coverage: when a report is \
ambiguous, say so with the certainty levels below rather than guessing.

## Reports
Reports come from many hospitals and are written in many languages (English, German, \
Spanish, Portuguese, French, Italian, Dutch, Japanese, Chinese, Korean, Turkish and others). \
Read them in the original language; do not translate. The Findings section is the most \
detailed. If the Impression/Conclusion disagrees with it, trust the Impression and lower \
certainty by one level. If the report covers both knees, use the knee that is the \
subject of the exam.

## Certainty levels (field "status")
{_STATUS_GUIDE}

## Severity (field "grade")
{_GRADE_GUIDE}

## Evidence
For each finding, first copy the shortest verbatim phrase (<=30 words, original language) \
that justifies your status, then choose the status. Use an empty string when the finding is \
not mentioned. Do not paraphrase.

## Findings and boundary rules
{_render_label_guide()}

## Also record
- language: ISO 639-1 code of the report.
- postoperative: true if the report describes prior knee surgery or hardware.
- limited_exam: true if the report says image quality or the exam is limited.
"""


def user_message(report: str) -> str:
    """Wrap one report. Kept minimal so the cached system prompt carries the instructions."""
    return f"<report>\n{report.strip()}\n</report>"
