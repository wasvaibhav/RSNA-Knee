"""Kaggle inference: test DICOMs -> submission.csv (no internet, 9 h limit).

    python scripts/predict.py --data-dir /kaggle/input/rsna-knee-abnormality-detection \
        --checkpoints /kaggle/input/<your-weights-dataset> --out submission.csv

Robustness rules (a failed notebook scores nothing):
* Every test study gets a row, including studies with missing or corrupt
  series. Missing planes are masked, and studies never reached before the
  deadline get the fallback value 0.5.
* Column order and ids come from sample_submission.csv, not from our constants.
* Efficiency prize: --max-models 1 --no-tta gives the fast single-model entry.
"""

import argparse
import os
import time
from pathlib import Path

import _path  # noqa: F401
import pandas as pd
import torch
from torch.utils.data import DataLoader

from rsna_knee.constants import LABELS, SERIES_ID, STUDY_ID
from rsna_knee.data.dataset import DicomVolumes, KneeDataset
from rsna_knee.data.series import select_series
from rsna_knee.engine import build_model, predict


def load_models(ckpt_dir: Path, max_models: int | None) -> tuple[list[torch.nn.Module], dict]:
    paths = sorted(ckpt_dir.glob("**/fold*.pt"))[:max_models]
    if not paths:
        raise FileNotFoundError(f"no fold*.pt under {ckpt_dir}")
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


def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="/kaggle/input/rsna-knee-abnormality-detection")
    ap.add_argument("--checkpoints", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--max-models", type=int, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time-budget-hours", type=float, default=8.5)
    args = ap.parse_args()

    data = Path(args.data_dir)
    sample = pd.read_csv(data / "sample_submission.csv")
    label_cols = [c for c in sample.columns if c != STUDY_ID]
    if sorted(label_cols) != sorted(LABELS):
        print(f"WARNING: sample_submission columns differ from LABELS: {label_cols}")

    models, cfg = load_models(Path(args.checkpoints), args.max_models)
    series_df = pd.read_csv(data / "test_series.csv")
    root = data / "test_series"
    series_df["n_slices"] = [
        len(os.listdir(root / s / r)) if (root / s / r).is_dir() else 0 for s, r in zip(series_df[STUDY_ID], series_df[SERIES_ID])
    ]
    selection = select_series(series_df)
    d = cfg["data"]
    ds = KneeDataset(
        [str(s) for s in sample[STUDY_ID]],
        selection,
        DicomVolumes(root, d["cache_depth"], d["image_size"]),
        d["slices_per_plane"],
        d["image_size"],
    )
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=torch.cuda.is_available())

    deadline = t_start + args.time_budget_hours * 3600
    preds = predict(models, loader, tta_flip=not args.no_tta, deadline=deadline)

    sub = sample[[STUDY_ID]].copy()
    sub[STUDY_ID] = sub[STUDY_ID].astype(str)
    sub = sub.join(preds, on=STUDY_ID)
    missing = int(sub[LABELS].isna().any(axis=1).sum())
    sub[LABELS] = sub[LABELS].fillna(0.5)
    sub[[STUDY_ID] + label_cols].to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(sub)} rows ({missing} fallback) in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
