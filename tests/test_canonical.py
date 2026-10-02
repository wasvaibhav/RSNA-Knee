"""Canonical orientation: the same knee anatomy must give the same array no
matter how it was scanned (row/column conventions, slice order, left vs right knee)."""

from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from rsna_knee.data.dicom import crop_fov, load_volume, read_canonical

N = 12  # phantom is N^3 voxels of 1 mm, in the canonical LEFT-knee frame
PHANTOM = np.arange(N**3, dtype=np.float32).reshape(N, N, N) + 100  # [x, y, z], every voxel unique
CANON = {  # (column dir, row dir, slice dir) in the left-knee frame, as in dicom.CANONICAL
    "Sagittal": ((0, 1, 0), (0, 0, -1), (1, 0, 0)),
    "Coronal": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "Axial": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
}


def phantom_value(q: np.ndarray, side: str, centre_x: float) -> float:
    """Intensity at physical point q (LPS mm). A right knee is the mirror image of a left knee."""
    local = q.copy()
    local[0] = (q[0] - centre_x) if side == "L" else -(q[0] - centre_x)
    idx = np.round(local + (N - 1) / 2).astype(int)
    return float(PHANTOM[tuple(idx)]) if np.all((idx >= 0) & (idx < N)) else 0.0


def write_scan(folder: Path, side: str, r: np.ndarray, c: np.ndarray, n: np.ndarray, laterality_tag: str = "") -> None:
    """Scan the knee with row dir r (columns), column dir c (rows), slices stacked along n."""
    folder.mkdir(parents=True)
    centre_x = 100.0 if side == "L" else -100.0
    centre = np.array([centre_x, 0.0, 0.0])
    half = (N - 1) / 2
    for k in np.random.default_rng(0).permutation(N):  # file order scrambled
        ipp = centre - r * half - c * half + n * (k - half)
        img = np.array([[phantom_value(ipp + j * r + i * c, side, centre_x) for j in range(N)] for i in range(N)], np.uint16)
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Rows = ds.Columns = N
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.ImageOrientationPatient = [float(v) for v in (*r, *c)]
        ds.ImagePositionPatient = [float(v) for v in ipp]
        ds.PixelSpacing = [1.0, 1.0]
        ds.InstanceNumber = int(k) + 1
        if laterality_tag:
            ds.Laterality = laterality_tag
        ds.PixelData = img.tobytes()
        ds.save_as(folder / f"{generate_uid()}.dcm", enforce_file_format=True)


def variants(plane: str):
    col, row, sl = (np.array(v, float) for v in CANON[plane])
    yield "canonical", col, row, sl
    yield "flipped cols", -col, row, sl
    yield "flipped rows + reversed slices", col, -row, -sl
    yield "transposed", row, col, -sl


@pytest.mark.parametrize("plane", ["Sagittal", "Coronal", "Axial"])
def test_same_anatomy_same_array(tmp_path, plane):
    ref = None
    for side in ("L", "R"):
        for name, r, c, n in variants(plane):
            folder = tmp_path / f"{side}-{name.replace(' ', '_')}"
            # Mirror the scanner axes for the right knee too, as a real exam would be set up.
            mirror = np.array([-1.0, 1, 1]) if side == "R" else np.ones(3)
            write_scan(folder, side, r * mirror, c * mirror, n * mirror)
            info = {}
            vol, spacing = read_canonical(folder, plane, info)
            assert info["laterality"] == side and info["laterality_source"] == "geometry"
            assert spacing == (1.0, 1.0)
            if ref is None:
                ref = vol
            assert np.array_equal(vol, ref), f"{plane} {side} {name} differs from the canonical left knee"


def test_laterality_tag_beats_geometry(tmp_path):
    col, row, sl = (np.array(v, float) for v in CANON["Coronal"])
    write_scan(tmp_path / "s", "L", col, row, sl, laterality_tag="R")
    info = {}
    read_canonical(tmp_path / "s", "Coronal", info)
    assert info == {"laterality": "R", "laterality_source": "tag"}


def test_crop_fov_fixed_physical_size():
    vol = np.zeros((2, 100, 50), np.float32)
    vol[:, 40:60, 20:30] = 1  # knee off-centre
    out = crop_fov(vol, (0.5, 1.0), fov_mm=20)  # 0.5 mm rows -> 40 px, 1 mm cols -> 20 px
    assert out.shape == (2, 40, 20)
    assert out.sum() == vol.sum()  # the whole foreground is kept, centred
    assert crop_fov(vol, None, 20) is vol


def test_load_volume_canonical_pipeline(tmp_path):
    col, row, sl = (np.array(v, float) for v in CANON["Axial"])
    write_scan(tmp_path / "s", "R", -col, row, sl)
    v = load_volume(tmp_path / "s", depth=6, size=16, plane="Axial", fov_mm=10)
    assert v.shape == (6, 16, 16) and v.dtype == np.uint8
