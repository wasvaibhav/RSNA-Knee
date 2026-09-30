"""Synthetic DICOM fixtures: a tiny competition-shaped dataset on disk."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from rsna_knee.constants import LABELS, PLANES, SERIES_ID, STUDY_ID  # noqa: E402

ORIENT = {
    "Sagittal": [0, 1, 0, 0, 0, -1],
    "Coronal": [1, 0, 0, 0, 0, -1],
    "Axial": [1, 0, 0, 0, 1, 0],
}


def write_series(path: Path, plane: str, n: int, size: int = 32, seed: int = 0, shuffle_instance: bool = True) -> None:
    """Write n slices whose mean intensity increases along the slice normal."""
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    iop = ORIENT[plane]
    normal = np.cross(iop[:3], iop[3:])
    order = rng.permutation(n) if shuffle_instance else np.arange(n)
    for i in range(n):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Rows = ds.Columns = size
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.ImageOrientationPatient = iop
        ds.ImagePositionPatient = list(map(float, normal * i * 3.0))
        # InstanceNumber deliberately scrambled: ordering must come from geometry.
        ds.InstanceNumber = int(order[i]) + 1
        ds.Manufacturer = "ACME"
        ds.ManufacturerModelName = f"M{seed % 2}"
        ds.SoftwareVersions = "1"
        ds.ImagingFrequency = "63.9"
        ds.ReceiveCoilName = "knee"
        pix = (rng.random((size, size)) * 50 + i * 100).astype(np.uint16)
        ds.PixelData = pix.tobytes()
        ds.save_as(path / f"{generate_uid()}.dcm", enforce_file_format=True)


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory) -> Path:
    return build_fake_dataset(tmp_path_factory.mktemp("comp"))


def build_fake_dataset(root: Path) -> Path:
    """6 studies (4 gold, 2 report-only, one missing its axial plane) in competition layout."""
    rows, studies = [], []
    for s in range(6):
        study = f"1.2.{s}"
        studies.append(study)
        for plane in PLANES:
            if s == 5 and plane == "Axial":
                continue  # one study with a missing plane
            for fs in (0, 1):
                series = f"{study}.{plane[0]}{fs}"
                write_series(root / "train_series" / study / series, plane, n=6 + fs * 4, seed=s)
                rows.append({STUDY_ID: study, SERIES_ID: series, "Fluid_Sensitive": fs, "Fat_Suppression": fs, "Anatomical_Plane": plane})
    series_df = pd.DataFrame(rows)
    series_df.to_csv(root / "train_series.csv", index=False)
    # test split mirrors train (same files) for the inference smoke test
    (root / "test_series").symlink_to(root / "train_series")
    series_df.to_csv(root / "test_series.csv", index=False)
    rng = np.random.default_rng(0)
    train = pd.DataFrame({STUDY_ID: studies, "Report": ["Small joint effusion. ACL intact."] * len(studies)})
    for label in LABELS:
        train[label] = rng.integers(0, 2, len(studies)).astype(float)
    train.loc[4:, LABELS] = np.nan  # report-only studies
    train.to_csv(root / "train.csv", index=False)
    sample = pd.DataFrame({STUDY_ID: studies, **{l: 0.5 for l in LABELS}})
    sample.to_csv(root / "sample_submission.csv", index=False)
    return root
