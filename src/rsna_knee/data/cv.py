"""Cross-validation grouped by scanner.

Random folds put exams from the same scanner in both train and validation.
The model then learns scanner-specific appearance, and CV overstates the
hidden-test score (participants measured about +0.05 AUC from DICOM headers
alone). Grouping folds by a scanner fingerprint makes CV estimate performance
on unseen sites, which is what the private leaderboard rewards.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from rsna_knee.constants import SCANNER_TAGS, SERIES_ID, STUDY_ID
from rsna_knee.data.dicom import read_header


def scanner_fingerprints(series_df: pd.DataFrame, image_root: str | Path) -> pd.Series:
    """study id -> fingerprint string, read from one file of the study's first series."""
    root = Path(image_root)
    out = {}
    for study, grp in series_df.groupby(STUDY_ID):
        series = grp[SERIES_ID].iloc[0]
        first = next(iter(sorted((root / study / series).glob("*.dcm"))), None)
        if first is None:
            out[study] = "unknown"
            continue
        tags = read_header(first, SCANNER_TAGS)
        out[study] = "|".join(tags[t] for t in SCANNER_TAGS)
    return pd.Series(out, name="fingerprint")


def make_folds(
    study_ids: list[str],
    groups: pd.Series,
    stratify: pd.Series,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.Series:
    """Assign each study a fold so that no scanner group spans two folds.

    ``stratify`` should at least include the gold flag, so every fold keeps
    some gold-labelled studies. Those are the only trustworthy validation
    labels.
    """
    ids = pd.Index(study_ids)
    y = stratify.reindex(ids).fillna(0).astype(int).to_numpy()
    g = groups.reindex(ids).fillna("unknown").to_numpy()
    folds = np.full(len(ids), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(splitter.split(np.zeros(len(ids)), y, g)):
        folds[val_idx] = k
    return pd.Series(folds, index=ids, name="fold")
