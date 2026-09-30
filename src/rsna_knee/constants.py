"""Competition-wide constants.

Label column names follow ``train.csv`` as reported by participants; verify them
against the real file (``Baker's`` contains an apostrophe).
"""

LABELS: list[str] = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture",
]
NUM_LABELS = len(LABELS)

PLANES: list[str] = ["Sagittal", "Coronal", "Axial"]

# Planes where a left-right image flip is anatomically valid. A flipped coronal
# or axial image of a left knee looks like a right knee, so medial/lateral labels
# are preserved. Sagittal images are conventionally shown anterior-left, so a
# flip produces a view that never occurs in real data.
FLIPPABLE_PLANES: frozenset[str] = frozenset({"Coronal", "Axial"})

STUDY_ID = "StudyInstanceUID"
SERIES_ID = "SeriesInstanceUID"

# DICOM tags that identify the scanner. Used to build CV groups so that
# validation measures generalisation to unseen sites/scanners, as the hidden
# test set requires.
SCANNER_TAGS: list[str] = [
    "Manufacturer",
    "ManufacturerModelName",
    "SoftwareVersions",
    "ImagingFrequency",
    "ReceiveCoilName",
]
