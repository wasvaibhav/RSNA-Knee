"""DICOM series -> fixed-size normalised volume.

Decoding is the throughput bottleneck: about 820k training files, some
compressed as JPEG-Lossless / JPEG-2000. Install ``pylibjpeg``,
``pylibjpeg-libjpeg``, ``pylibjpeg-openjpeg`` (bundle them as offline wheels
on Kaggle). Training decodes once into a uint8 cache (scripts/preprocess.py);
only inference decodes on the fly.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pydicom
import torch
import torch.nn.functional as F


def _slice_position(ds: pydicom.Dataset) -> float:
    """Position along the slice normal; falls back to InstanceNumber.

    InstanceNumber alone is unreliable across vendors (it can run in reverse
    or restart), so geometry is preferred whenever it is present.
    """
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    if ipp is not None and iop is not None and len(iop) == 6:
        normal = np.cross(np.asarray(iop[:3], float), np.asarray(iop[3:], float))
        return float(np.dot(normal, np.asarray(ipp, float)))
    return float(getattr(ds, "InstanceNumber", 0) or 0)


def read_series(series_dir: str | Path) -> np.ndarray:
    """Load all slices of a series as float32 [D, H, W], ordered along the slice normal."""
    files = sorted(Path(series_dir).glob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"no .dcm files in {series_dir}")
    slices = []
    for fp in files:
        ds = pydicom.dcmread(fp)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:  # rare multi-frame file: keep the first frame
            arr = arr[0]
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        slices.append((_slice_position(ds), arr * slope + intercept))
    # A few series mix matrix sizes (e.g. a localizer); keep the dominant shape.
    shape = Counter(a.shape for _, a in slices).most_common(1)[0][0]
    slices = sorted((s for s in slices if s[1].shape == shape), key=lambda s: s[0])
    return np.stack([a for _, a in slices])


def normalize(vol: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """Percentile window to [0, 1]. MRI intensities have no absolute scale, so a
    per-volume window is the simplest scanner-independent normalisation."""
    a, b = np.percentile(vol, [lo, hi])
    if b <= a:
        return np.zeros_like(vol, dtype=np.float32)
    return np.clip((vol - a) / (b - a), 0, 1).astype(np.float32)


def resize_volume(vol: np.ndarray, depth: int, size: int) -> np.ndarray:
    """Trilinear resample to [depth, size, size]. Aspect ratio is not preserved;
    knee MRI matrices are near-square, and the fixed shape keeps batching simple."""
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None]
    t = F.interpolate(t, size=(depth, size, size), mode="trilinear", align_corners=False)
    return t[0, 0].numpy()


def load_volume(series_dir: str | Path, depth: int, size: int) -> np.ndarray:
    """Read, normalise and resize a series to uint8 [depth, size, size]."""
    vol = resize_volume(normalize(read_series(series_dir)), depth, size)
    return (np.clip(vol, 0, 1) * 255).round().astype(np.uint8)


def read_header(path: str | Path, tags: list[str]) -> dict[str, str]:
    """Selected header tags of one file as strings (no pixel decode)."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    return {t: str(getattr(ds, t, "")).strip() for t in tags}
