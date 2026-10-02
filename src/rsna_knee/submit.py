"""Produce submission.csv from the test DICOMs (Kaggle: no internet, 9 h limit).

Robustness rules (a failed notebook scores nothing):
* Every test study gets a row, including studies with missing or corrupt
  series. Missing planes are masked, and studies not reached before the
  deadline are filled from the fallback model.
* Column order and ids come from sample_submission.csv.
* No checkpoints attached -> the metadata fallback model is used (see baseline.py).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from rsna_knee.baseline import MetadataBaseline, study_features
from rsna_knee.constants import LABELS, SERIES_ID, STUDY_ID
from rsna_knee.data.dataset import DicomVolumes, KneeDataset
from rsna_knee.data.series import select_series
from rsna_knee.engine import build_model, data_options, predict


def load_models(ckpt_dir: Path, max_models: int | None) -> tuple[list[torch.nn.Module], dict | None]:
    paths = sorted(ckpt_dir.glob("**/fold*.pt"))[:max_models] if ckpt_dir.exists() else []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cfg = [], None
    for p in paths:
        state = torch.load(p, map_location="cpu", weights_only=False)
        cfg = state["cfg"]
        m = build_model(cfg, pretrained=False)  # weights come from the checkpoint; no internet
        m.load_state_dict(state["model"])
        models.append(m.to(device).eval())
        print(f"loaded {p} (cv {state.get('score', float('nan')):.4f})")
    return models, cfg


def _with_slice_counts(series_df: pd.DataFrame, root: Path) -> pd.DataFrame:
    series_df = series_df.copy()
    series_df["n_slices"] = [
        len(os.listdir(root / s / r)) if (root / s / r).is_dir() else 0
        for s, r in zip(series_df[STUDY_ID].astype(str), series_df[SERIES_ID].astype(str))
    ]
    return series_df


def fallback_predictions(data: Path, test_series: pd.DataFrame) -> pd.DataFrame:
    """Metadata model fitted on the gold-labelled training studies."""
    train = pd.read_csv(data / "train.csv")
    train[STUDY_ID] = train[STUDY_ID].astype(str)
    gold = train[train[LABELS].notna().all(axis=1)].set_index(STUDY_ID)[LABELS]
    tr_series = pd.read_csv(data / "train_series.csv", dtype={STUDY_ID: str, SERIES_ID: str})
    tr_series = tr_series[tr_series[STUDY_ID].isin(gold.index)]
    tr_series = _with_slice_counts(tr_series, data / "train_series")
    feats_tr = study_features(tr_series, data / "train_series")
    gold = gold.loc[gold.index.intersection(feats_tr.index)]
    print(f"fallback model: fitting on {len(gold)} gold studies")
    model = MetadataBaseline().fit(feats_tr, gold)
    return model.predict(study_features(test_series, data / "test_series"))


def make_submission(
    data_dir: str | Path,
    checkpoints: str | Path | None,
    out: str | Path = "submission.csv",
    max_models: int | None = None,
    tta: bool = True,
    batch_size: int = 2,
    workers: int = 4,
    time_budget_hours: float = 8.5,
) -> pd.DataFrame:
    t_start = time.time()
    data = Path(data_dir)
    sample = pd.read_csv(data / "sample_submission.csv", dtype={STUDY_ID: str})
    label_cols = [c for c in sample.columns if c != STUDY_ID]
    if sorted(label_cols) != sorted(LABELS):
        print(f"WARNING: sample_submission columns differ from LABELS: {label_cols}")
    ids = sample[STUDY_ID].tolist()

    root = data / "test_series"
    series_df = _with_slice_counts(pd.read_csv(data / "test_series.csv", dtype={STUDY_ID: str, SERIES_ID: str}), root)

    # The fallback is cheap, so it is always computed: it fills any study the
    # image model does not reach, and it is the whole answer without weights.
    try:
        fallback = fallback_predictions(data, series_df)
    except Exception as e:  # never let the safety net sink the notebook
        print(f"fallback model failed ({type(e).__name__}: {e}); using 0.5")
        fallback = pd.DataFrame(0.5, index=pd.Index(ids), columns=LABELS)

    models, cfg = load_models(Path(checkpoints), max_models) if checkpoints else ([], None)
    if models:
        d, opt = cfg["data"], data_options(cfg)
        source = DicomVolumes(root, d["cache_depth"], d["image_size"], canonical=opt["canonical"], fov_mm=opt["fov_mm"])
        ds = KneeDataset(ids, select_series(series_df, opt["slots"]), source, d["slices_per_plane"], d["image_size"])
        # A flipped canonical (laterality-normalised) knee is a different knee: no flip TTA then.
        tta = tta and opt["hflip"]
        loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
        preds = predict(models, loader, tta_flip=tta, deadline=t_start + time_budget_hours * 3600)
        source = f"image model ({len(models)} checkpoints)"
    else:
        preds = pd.DataFrame(columns=LABELS, dtype=float)
        source = "metadata fallback (no checkpoints found)"

    sub = pd.DataFrame(index=pd.Index(ids, name=STUDY_ID), columns=LABELS, dtype=float)
    sub.update(preds)
    n_fallback = int(sub.isna().any(axis=1).sum())
    sub = sub.fillna(fallback.reindex(sub.index)).fillna(0.5).clip(0, 1)
    sub = sub.reset_index()[[STUDY_ID] + label_cols]
    sub.to_csv(out, index=False)
    print(f"wrote {out}: {len(sub)} rows via {source}; {n_fallback} rows from fallback; "
          f"{(time.time() - t_start) / 60:.1f} min")
    return sub
