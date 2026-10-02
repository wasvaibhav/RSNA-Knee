"""Step 4: choose one series per plane and build scanner-grouped CV folds.

Writes work/selection.csv (study x plane -> SeriesInstanceUID) and
work/folds.csv (study -> fold, fingerprint).
"""

import argparse
import os
from pathlib import Path

import _path  # noqa: F401
import pandas as pd

from rsna_knee.config import load_config
from rsna_knee.constants import SERIES_ID, STUDY_ID
from rsna_knee.data.cv import make_folds, scanner_fingerprints
from rsna_knee.data.series import select_series


def count_slices(series_df: pd.DataFrame, image_root: Path) -> pd.Series:
    return pd.Series(
        [len(os.listdir(image_root / s / r)) if (image_root / s / r).is_dir() else 0 for s, r in zip(series_df[STUDY_ID], series_df[SERIES_ID])],
        index=series_df.index,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--targets", default="work/targets.csv")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    data_dir = Path(cfg["paths"]["data_dir"])
    work = Path(cfg["paths"]["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    series_df = pd.read_csv(data_dir / "train_series.csv")
    image_root = data_dir / "train_series"

    series_df["n_slices"] = count_slices(series_df, image_root)
    from rsna_knee.engine import data_options

    selection = select_series(series_df, data_options(cfg)["slots"])
    selection.to_csv(work / "selection.csv")
    print(f"selection: {len(selection)} studies; missing planes:\n{selection.isna().sum().to_string()}")

    fp = scanner_fingerprints(series_df, image_root)
    targets = pd.read_csv(args.targets, index_col=0)
    # Stratify on gold flag x effusion (the most common finding) so each fold
    # has gold studies and a similar positive rate.
    strat = targets["is_gold"].astype(int) * 2 + (targets["Effusion"].fillna(0) > 0.5).astype(int)
    folds = make_folds(list(selection.index), fp, strat, n_splits=cfg["train"]["n_splits"], seed=cfg["seed"])
    out = pd.DataFrame({"fold": folds, "fingerprint": fp.reindex(folds.index)})
    out.index.name = STUDY_ID
    out.to_csv(work / "folds.csv")
    print(f"{fp.nunique()} scanner fingerprints; studies per fold:\n{folds.value_counts().sort_index().to_string()}")
    gold_per_fold = targets["is_gold"].reindex(folds.index).fillna(False).groupby(folds).sum()
    print(f"gold studies per fold:\n{gold_per_fold.to_string()}")


if __name__ == "__main__":
    main()
