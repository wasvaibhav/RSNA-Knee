import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsna_knee.constants import LABELS, PLANES, STUDY_ID
from rsna_knee.data.cv import make_folds, scanner_fingerprints
from rsna_knee.data.dataset import DicomVolumes, KneeDataset, stack_25d
from rsna_knee.data.dicom import load_volume, read_series
from rsna_knee.data.series import select_series
from rsna_knee.engine import evaluate, train_fold
from rsna_knee.losses import masked_bce
from rsna_knee.metrics import macro_auc
from rsna_knee.models import KneeNet

ROOT = Path(__file__).resolve().parents[1]


def tiny_cfg(tmp: Path, data: Path) -> dict:
    return {
        "seed": 0,
        "paths": {"data_dir": str(data), "work_dir": str(tmp), "volume_cache": str(tmp / "vol")},
        "data": {"slices_per_plane": 4, "cache_depth": 6, "image_size": 32},
        "model": {"backbone": "resnet18", "pretrained": False, "dim": 32, "context_layers": 1},
        "train": {
            "folds": [0], "n_splits": 2, "epochs": 1, "batch_size": 2, "grad_accum": 1, "lr": 1e-3,
            "num_workers": 0, "label_weights": {"Fracture": 2.0},
        },
    }


def test_series_sorted_by_geometry_not_instance_number(fake_data):
    d = fake_data / "train_series" / "1.2.0" / "1.2.0.S1"
    vol = read_series(d)
    means = vol.mean(axis=(1, 2))
    assert vol.shape == (10, 32, 32)
    assert np.all(np.diff(means) > 0)


def test_load_volume_shape_and_range(fake_data):
    v = load_volume(fake_data / "train_series" / "1.2.0" / "1.2.0.C0", depth=8, size=16)
    assert v.shape == (8, 16, 16) and v.dtype == np.uint8 and v.max() > 200


def test_select_series_prefers_fluid_sensitive(fake_data):
    sel = select_series(pd.read_csv(fake_data / "train_series.csv"))
    assert sel.at["1.2.0", "Sagittal"].endswith("S1")
    assert pd.isna(sel.at["1.2.5", "Axial"])


def test_stack_25d_neighbours():
    vol = np.arange(5)[:, None, None] * np.ones((5, 2, 2))
    x = stack_25d(vol, 3)
    assert x.shape == (3, 3, 2, 2)
    assert x[0, :, 0, 0].tolist() == [0, 0, 1]  # clamped at the edge
    assert x[-1, :, 0, 0].tolist() == [3, 4, 4]


def test_folds_never_split_a_group():
    ids = [f"s{i}" for i in range(40)]
    groups = pd.Series([f"g{i % 7}" for i in range(40)], index=ids)
    strat = pd.Series([i % 2 for i in range(40)], index=ids)
    folds = make_folds(ids, groups, strat, n_splits=4)
    assert (folds >= 0).all()
    assert (pd.DataFrame({"g": groups, "f": folds}).groupby("g")["f"].nunique() == 1).all()


def test_fingerprints(fake_data):
    fp = scanner_fingerprints(pd.read_csv(fake_data / "train_series.csv"), fake_data / "train_series")
    assert fp["1.2.0"].startswith("ACME|M0") and fp["1.2.1"].startswith("ACME|M1")


def test_model_forward_and_missing_planes():
    torch.manual_seed(0)
    m = KneeNet("resnet18", pretrained=False, slices_per_plane=4, dim=32).eval()
    x = torch.rand(2, 3, 4, 3, 32, 32)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    logits, att = m(x, mask, return_attention=True)
    assert logits.shape == (2, len(LABELS)) and torch.isfinite(logits).all()
    assert torch.allclose(att[0, 2], torch.zeros_like(att[0, 2]))  # masked plane gets no attention
    assert torch.allclose(att.sum(dim=(1, 2)), torch.ones(2, len(LABELS)))


def test_masked_bce_ignores_nan():
    logits = torch.zeros(2, 3)
    t = torch.tensor([[1.0, float("nan"), 0.0], [float("nan")] * 3])
    loss = masked_bce(logits, t)
    assert torch.isclose(loss, torch.tensor(np.log(2), dtype=torch.float32))


def test_macro_auc_skips_single_class_labels():
    y = np.array([[0, 1], [1, 1], [0, 1], [1, 1]], float)
    p = np.array([[0.1, 0.3], [0.9, 0.2], [0.2, 0.5], [0.8, 0.9]])
    assert macro_auc(y, p) == 1.0


def test_train_then_predict_end_to_end(fake_data, tmp_path):
    cfg = tiny_cfg(tmp_path, fake_data)
    train = pd.read_csv(fake_data / "train.csv").set_index(STUDY_ID)
    targets = train[LABELS].copy()
    targets.loc[targets.index[4:], LABELS] = 0.3  # stand-in for report-derived soft targets
    targets["is_gold"] = train[LABELS].notna().all(axis=1)
    targets["weight"] = 1.0
    selection = select_series(pd.read_csv(fake_data / "train_series.csv"))
    folds = pd.Series([0, 1, 0, 1, 0, 1], index=train.index)
    source = DicomVolumes(fake_data / "train_series", 6, 32)

    ds = KneeDataset(list(train.index), selection, source, 4, 32, targets, augment=True)
    item = ds[5]
    assert item["x"].shape == (3, 4, 3, 32, 32) and item["plane_mask"].tolist() == [True, True, False]

    oof = train_fold(cfg, 0, folds, targets, selection, source, tmp_path / "run")
    assert list(oof.columns) == LABELS and len(oof) == 3
    assert "auc_all" in evaluate(oof, targets)

    out = tmp_path / "submission.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "predict.py"), "--data-dir", str(fake_data),
         "--checkpoints", str(tmp_path / "run"), "--out", str(out), "--workers", "0"],
        check=True,
    )
    sub = pd.read_csv(out)
    assert list(sub.columns) == [STUDY_ID] + LABELS and len(sub) == 6
    assert sub[LABELS].notna().all().all() and ((sub[LABELS] >= 0) & (sub[LABELS] <= 1)).all().all()
    assert len(PLANES) == 3
