"""Study-level dataset: three planes, each a stack of 2.5D slices.

A sample is x [P, K, 3, S, S]. P = 3 planes, K slices per plane, and each
slice's 3 channels are the slice and its two neighbours. That gives a 2D
ImageNet backbone some through-plane context for free (useful for thin
meniscal tears) at 2D cost.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from rsna_knee.constants import FLIPPABLE_PLANES, LABELS, slot_plane
from rsna_knee.data.dicom import load_volume


class VolumeSource(Protocol):
    def __call__(self, study_id: str, series_id: str) -> np.ndarray: ...


class CachedVolumes:
    """uint8 volumes pre-computed by scripts/preprocess.py (``{root}/{series}.npy``)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def __call__(self, study_id: str, series_id: str, plane: str | None = None) -> np.ndarray:
        return np.load(self.root / f"{series_id}.npy")


class DicomVolumes:
    """Decode on the fly (inference, or training without a cache)."""

    def __init__(self, image_root: str | Path, depth: int, size: int, canonical: bool = False, fov_mm: float | None = None):
        self.root, self.depth, self.size = Path(image_root), depth, size
        self.canonical, self.fov_mm = canonical, fov_mm

    def __call__(self, study_id: str, series_id: str, plane: str | None = None) -> np.ndarray:
        return load_volume(
            self.root / study_id / series_id, self.depth, self.size,
            plane=plane if self.canonical else None, fov_mm=self.fov_mm,
        )


def stack_25d(vol: np.ndarray, k: int) -> np.ndarray:
    """[D, H, W] -> [k, 3, H, W], neighbours clamped at the volume edges."""
    d = vol.shape[0]
    centers = np.linspace(0, d - 1, k).round().astype(int)
    idx = np.stack([np.clip(centers - 1, 0, d - 1), centers, np.clip(centers + 1, 0, d - 1)], axis=1)
    return vol[idx]


def _augment(x: np.ndarray, plane: str, rng: np.random.Generator, hflip: bool = False) -> np.ndarray:
    """x: float [k, 3, H, W] in [0, 1].

    ``hflip`` must stay off for canonical (laterality-normalised) volumes: a
    flipped canonical left knee becomes a right knee and breaks the convention
    that medial is always on the same side.
    """
    if hflip and plane in FLIPPABLE_PLANES and rng.random() < 0.5:
        x = x[..., ::-1]
    # Intensity: MRI contrast varies with vendor and protocol.
    gamma = float(np.exp(rng.uniform(-0.3, 0.3)))
    x = np.clip(x, 0, 1) ** gamma
    x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)
    # Random crop, then resize back: small scale/translation jitter.
    h = x.shape[-1]
    scale = rng.uniform(0.85, 1.0)
    c = int(round(h * scale))
    y0, x0 = rng.integers(0, h - c + 1, size=2)
    crop = torch.from_numpy(np.ascontiguousarray(x[..., y0 : y0 + c, x0 : x0 + c]))
    k = crop.shape[0]
    crop = torch.nn.functional.interpolate(crop.reshape(k, 3, c, c), size=(h, h), mode="bilinear", align_corners=False)
    return np.clip(crop.numpy(), 0, 1)


class KneeDataset(Dataset):
    def __init__(
        self,
        study_ids: list[str],
        selection: pd.DataFrame,
        source: VolumeSource | Callable[[str, str], np.ndarray],
        slices_per_plane: int,
        image_size: int,
        targets: pd.DataFrame | None = None,
        augment: bool = False,
        hflip: bool = False,
    ):
        self.ids = list(study_ids)
        self.selection = selection
        self.source = source
        self.k = slices_per_plane
        self.size = image_size
        self.targets = targets
        self.augment = augment
        self.hflip = hflip
        self.slots = list(selection.columns)  # e.g. planes, or plane x fluid-sensitivity

    def __len__(self) -> int:
        return len(self.ids)

    def _plane(self, study: str, slot: str, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
        plane = slot_plane(slot)
        series = self.selection.at[study, slot] if study in self.selection.index else None
        if series is None or pd.isna(series):
            return np.zeros((self.k, 3, self.size, self.size), np.float32), False
        try:
            vol = self.source(study, str(series), plane)
        except Exception as e:  # corrupt/undecodable series: mask the plane, keep the study
            print(f"[dataset] {study}/{series}: {type(e).__name__}: {e}", flush=True)
            return np.zeros((self.k, 3, self.size, self.size), np.float32), False
        x = stack_25d(vol, self.k).astype(np.float32) / 255.0
        if x.shape[-1] != self.size:
            t = torch.from_numpy(x).reshape(-1, 1, *x.shape[-2:])
            x = torch.nn.functional.interpolate(t, size=(self.size, self.size), mode="bilinear", align_corners=False)
            x = x.reshape(self.k, 3, self.size, self.size).numpy()
        if self.augment:
            x = _augment(x, plane, rng, self.hflip)
        return x, True

    def __getitem__(self, i: int) -> dict[str, torch.Tensor | str]:
        study = self.ids[i]
        # torch reseeds every DataLoader worker each epoch; deriving the numpy
        # generator from it keeps augmentations distinct across workers/epochs.
        rng = np.random.default_rng([torch.initial_seed() % 2**32, i])
        planes, mask = zip(*(self._plane(study, s, rng) for s in self.slots))
        item: dict[str, torch.Tensor | str] = {
            "study_id": study,
            "x": torch.from_numpy(np.stack(planes)).float(),
            "plane_mask": torch.tensor(mask, dtype=torch.bool),
        }
        if self.targets is not None:
            row = self.targets.loc[study]
            item["y"] = torch.tensor(row[LABELS].to_numpy(float), dtype=torch.float32)
            item["w"] = torch.tensor(float(row.get("weight", 1.0)), dtype=torch.float32)
        return item
