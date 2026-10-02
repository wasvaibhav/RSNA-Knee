"""DICOM series -> fixed-size normalised volume.

Decoding is the throughput bottleneck: about 820k training files, some
compressed as JPEG-Lossless / JPEG-2000. Install ``pylibjpeg``,
``pylibjpeg-libjpeg``, ``pylibjpeg-openjpeg`` (bundle them as offline wheels
on Kaggle). Training decodes once into a uint8 cache (scripts/preprocess.py);
only inference decodes on the fly.
"""

from __future__ import annotations

import re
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


def _read_slices(series_dir: str | Path, keep: int | None = None) -> list[tuple[pydicom.Dataset, np.ndarray]]:
    """Decoded slices of a series in geometric order (dominant matrix size only).

    ``keep``: decode only that many evenly spaced slices. Headers are read
    first (a few KB each), so a 35-slice series resampled to 16 slices reads
    and decodes less than half the pixel data. Input I/O is the bottleneck
    when preprocessing the ~570 GB training set on Kaggle.
    """
    files = sorted(Path(series_dir).glob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"no .dcm files in {series_dir}")
    heads = [(fp, pydicom.dcmread(fp, stop_before_pixels=True)) for fp in files]
    # A few series mix matrix sizes (e.g. a localizer); keep the dominant shape.
    shape = Counter((int(getattr(h, "Rows", 0)), int(getattr(h, "Columns", 0))) for _, h in heads).most_common(1)[0][0]
    heads = sorted(
        ((fp, h) for fp, h in heads if (int(getattr(h, "Rows", 0)), int(getattr(h, "Columns", 0))) == shape),
        key=lambda x: _slice_position(x[1]),
    )
    if keep is not None and 0 < keep < len(heads):
        idx = np.unique(np.linspace(0, len(heads) - 1, keep).round().astype(int))
        heads = [heads[i] for i in idx]
    out = []
    for fp, _ in heads:
        ds = pydicom.dcmread(fp)
        arr = ds.pixel_array.astype(np.float32)
        if arr.ndim == 3:  # rare multi-frame file: keep the first frame
            arr = arr[0]
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        out.append((ds, arr * slope + intercept))
    return out


def read_series(series_dir: str | Path) -> np.ndarray:
    """Load all slices of a series as float32 [D, H, W], ordered along the slice normal."""
    slices = sorted(_read_slices(series_dir), key=lambda s: _slice_position(s[0]))
    return np.stack([a for _, a in slices])


# ------------------------------------------------------------ canonical orientation
#
# Every volume is resampled into one anatomical frame, and every knee is
# mirrored to look like a LEFT knee. Then the same image position means the
# same anatomy in every study: medial is always on the same side, and the
# medial meniscus is always at the same end of the sagittal stack. Without
# this, medial-vs-lateral labels (menisci, OA compartments, MCL) must be
# learned in two mirrored versions, and the slice-position embedding means
# different anatomy in different studies.
#
# DICOM patient coordinates (LPS): +x = patient left, +y = posterior,
# +z = superior. Targets below are for a left knee (+x = lateral).
#   plane     image columns ->   image rows ->     slices ->
#   Sagittal  +y (ant -> post)   -z (sup -> inf)   +x (medial -> lateral)
#   Coronal   +x (med -> lat)    -z (sup -> inf)   +y (ant -> post)
#   Axial     +x (med -> lat)    +y (ant -> post)  -z (sup -> inf)
CANONICAL = {
    "Sagittal": (np.array([0, 1, 0.0]), np.array([0, 0, -1.0]), np.array([1, 0, 0.0])),
    "Coronal": (np.array([1, 0, 0.0]), np.array([0, 0, -1.0]), np.array([0, 1, 0.0])),
    "Axial": (np.array([1, 0, 0.0]), np.array([0, 1, 0.0]), np.array([0, 0, -1.0])),
}

_LEFT = re.compile(r"\b(?:left|links|lt|izq\w*|esquerd\w*|gauche|sinistr\w*)\b", re.I)
_RIGHT = re.compile(r"\b(?:right|rechts|rt|derech\w*|direit\w*|droit\w*|destr\w*|dex)\b", re.I)
LATERALITY_MARGIN_MM = 15.0


def _laterality(datasets: list[pydicom.Dataset], centre_x: float | None) -> tuple[str | None, str]:
    """('L' | 'R' | None, source). Header tags, then descriptions, then geometry."""
    ds = datasets[0]
    for tag in ("Laterality", "ImageLaterality", "FrameLaterality"):
        v = str(getattr(ds, tag, "") or "").strip().upper()
        if v in ("L", "R"):
            return v, "tag"
    text = " ".join(str(getattr(ds, t, "") or "") for t in ("SeriesDescription", "ProtocolName", "BodyPartExamined", "StudyDescription"))
    left, right = bool(_LEFT.search(text)), bool(_RIGHT.search(text))
    if left != right:
        return ("L" if left else "R"), "description"
    # The knee is usually off the patient's midline; x > 0 is the patient's left.
    if centre_x is not None and abs(centre_x) > LATERALITY_MARGIN_MM:
        return ("L" if centre_x > 0 else "R"), "geometry"
    return None, "unknown"


def read_canonical(
    series_dir: str | Path, plane: str | None, info: dict | None = None, keep: int | None = None
) -> tuple[np.ndarray, tuple[float, float] | None]:
    """Volume [D, H, W] in the canonical left-knee frame, plus in-plane pixel spacing (mm).

    Falls back to plain geometric slice order when orientation tags are missing
    or the plane is unknown.
    """
    slices = _read_slices(series_dir, keep)
    ds0 = slices[0][0]
    iop = getattr(ds0, "ImageOrientationPatient", None)
    ps = getattr(ds0, "PixelSpacing", None)
    spacing = (float(ps[0]), float(ps[1])) if ps is not None and len(ps) == 2 else None
    have_geo = iop is not None and len(iop) == 6 and all(getattr(d, "ImagePositionPatient", None) is not None for d, _ in slices)
    if not have_geo or plane not in CANONICAL:
        if info is not None:
            info["laterality"], info["laterality_source"] = None, "no-geometry"
        vol = np.stack([a for _, a in sorted(slices, key=lambda s: _slice_position(s[0]))])
        return vol, spacing

    row_dir = np.asarray(iop[:3], float)  # direction of increasing column index (W)
    col_dir = np.asarray(iop[3:], float)  # direction of increasing row index (H)
    pos = np.array([np.asarray(d.ImagePositionPatient, float) for d, _ in slices])
    h, w = slices[0][1].shape
    sh, sw = spacing if spacing else (1.0, 1.0)
    centre = pos.mean(0) + row_dir * (w - 1) * sw / 2 + col_dir * (h - 1) * sh / 2
    side, source = _laterality([d for d, _ in slices], float(centre[0]))
    if info is not None:
        info["laterality"], info["laterality_source"] = side, source

    mirror = np.array([-1.0 if side == "R" else 1.0, 1.0, 1.0])  # right knee -> looks like a left knee
    r, c, p = row_dir * mirror, col_dir * mirror, pos * mirror
    t_col, t_row, t_slice = CANONICAL[plane]

    vol = np.stack([a for _, a in slices])[np.argsort(p @ t_slice, kind="stable")]
    if abs(c @ t_col) > abs(r @ t_col):  # image axes are swapped relative to the target
        vol = vol.transpose(0, 2, 1)
        r, c = c, r
        if spacing:
            spacing = (spacing[1], spacing[0])
    if r @ t_col < 0:
        vol = vol[:, :, ::-1]
    if c @ t_row < 0:
        vol = vol[:, ::-1, :]
    return np.ascontiguousarray(vol), spacing


def crop_fov(vol: np.ndarray, spacing: tuple[float, float] | None, fov_mm: float | None) -> np.ndarray:
    """Crop/pad to a fixed physical field of view, centred on the knee.

    Sites scan with fields of view from ~120 to ~200 mm. Resizing the whole
    image to a fixed pixel size therefore shows the same anatomy at different
    scales. A fixed physical FOV keeps the scale constant across scanners.
    """
    if not fov_mm or spacing is None:
        return vol
    d, h, w = vol.shape
    nh, nw = max(1, int(round(fov_mm / spacing[0]))), max(1, int(round(fov_mm / spacing[1])))
    proj = vol.mean(0)
    fg = proj > proj.mean()
    if fg.any():
        ys, xs = np.nonzero(fg)
        cy, cx = int(ys.mean()), int(xs.mean())
    else:
        cy, cx = h // 2, w // 2
    out = np.zeros((d, nh, nw), dtype=vol.dtype)
    y0, x0 = cy - nh // 2, cx - nw // 2
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(h, y0 + nh), min(w, x0 + nw)
    out[:, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = vol[:, sy0:sy1, sx0:sx1]
    return out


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


def load_volume(
    series_dir: str | Path,
    depth: int,
    size: int,
    plane: str | None = None,
    fov_mm: float | None = None,
    info: dict | None = None,
) -> np.ndarray:
    """Read -> canonical orientation (if ``plane``) -> physical FOV crop -> normalise -> resize.

    Returns uint8 [depth, size, size]. Without ``plane``/``fov_mm`` this is the
    original behaviour (geometric slice order, whole image).
    """
    # Decode ~1.5x the output depth: enough for a clean resample, far less I/O.
    vol, spacing = read_canonical(series_dir, plane, info, keep=int(depth * 1.5))
    vol = crop_fov(vol, spacing, fov_mm)
    vol = resize_volume(normalize(vol), depth, size)
    return (np.clip(vol, 0, 1) * 255).round().astype(np.uint8)


def read_header(path: str | Path, tags: list[str]) -> dict[str, str]:
    """Selected header tags of one file as strings (no pixel decode)."""
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    return {t: str(getattr(ds, t, "")).strip() for t in tags}
