"""Turn LLM extractions into soft training targets, calibrated on gold labels.

Each (label, extracted category) pair maps to the probability that the gold
label is positive. Defaults encode radiology common sense. When gold studies
are available, each cell becomes a Beta-smoothed posterior:

    p = (positives + s * default) / (count + s)

With only ~58 gold studies, most cells see a handful of examples. Smoothing
keeps a single odd study from flipping a cell, while a consistent pattern
(e.g. "trace effusion" is always labelled positive) still wins.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rsna_knee.constants import LABELS
from rsna_knee.labels.schema import LABEL_KEYS

CATEGORIES = ["definite", "probable", "trace", "possible", "absent", "not_mentioned"]

DEFAULT_P: dict[str, float] = {
    "definite": 0.97,
    "probable": 0.85,
    "trace": 0.40,
    "possible": 0.50,
    "absent": 0.03,
    "not_mentioned": 0.10,
}
# Findings a radiologist would essentially never leave out when present.
NOT_MENTIONED_OVERRIDES: dict[str, float] = {"Fracture": 0.03, "ACL": 0.05}


def category(finding: dict) -> str:
    status = finding["status"]
    if status in ("definite", "probable") and finding.get("grade") == "trace":
        return "trace"
    return status


def default_mapping() -> pd.DataFrame:
    """labels x categories table of P(gold positive)."""
    table = pd.DataFrame(
        [[DEFAULT_P[c] for c in CATEGORIES] for _ in LABELS], index=LABELS, columns=CATEGORIES
    )
    for label, p in NOT_MENTIONED_OVERRIDES.items():
        table.loc[label, "not_mentioned"] = p
    return table


def categories_frame(extractions: dict[str, dict]) -> pd.DataFrame:
    """study_id x label table of extracted categories."""
    rows = {
        sid: [category(ext["findings"][LABEL_KEYS[label]]) for label in LABELS]
        for sid, ext in extractions.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=LABELS)


def calibrate(
    cats: pd.DataFrame,
    gold: pd.DataFrame,
    strength: float = 4.0,
    base: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fit the mapping on studies present in both ``cats`` and ``gold`` (index = study id)."""
    table = (base if base is not None else default_mapping()).copy()
    common = cats.index.intersection(gold.index)
    for label in LABELS:
        y = gold.loc[common, label]
        c = cats.loc[common, label]
        ok = y.notna()
        for cat in CATEGORIES:
            mask = ok & (c == cat)
            n = int(mask.sum())
            if n:
                k = float(y[mask].sum())
                table.loc[label, cat] = (k + strength * table.loc[label, cat]) / (n + strength)
    return table


def soft_targets(cats: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=cats.index, columns=LABELS, dtype=float)
    for label in LABELS:
        out[label] = cats[label].map(mapping.loc[label]).astype(float)
    return out


def build_training_targets(
    study_ids: list[str],
    extractions: dict[str, dict],
    gold: pd.DataFrame,
    mapping: pd.DataFrame,
    gold_weight: float = 3.0,
) -> pd.DataFrame:
    """One row per study: 12 targets, a ``weight`` column and an ``is_gold`` flag.

    Gold labels override LLM targets where present. Studies with neither get
    NaN targets, which the loss masks out.
    """
    cats = categories_frame({s: extractions[s] for s in study_ids if s in extractions})
    soft = soft_targets(cats, mapping).reindex(study_ids)
    gold = gold.reindex(study_ids)
    is_gold = gold[LABELS].notna().all(axis=1)
    targets = soft.where(gold[LABELS].isna(), gold[LABELS].astype(float))
    targets["is_gold"] = is_gold
    targets["weight"] = np.where(is_gold, gold_weight, 1.0)
    return targets


def crossfit_quality(
    cats: pd.DataFrame, gold: pd.DataFrame, n_splits: int = 5, strength: float = 4.0, seed: int = 0
) -> pd.Series:
    """Per-label AUC of calibrated targets vs. gold, with calibration fitted out-of-fold.

    Calibrating and scoring on the same 58 studies would flatter the mapping.
    Each fold is scored with a mapping fitted on the other folds.
    """
    from rsna_knee.metrics import per_label_auc

    common = cats.index.intersection(gold.dropna(how="all").index)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(common))
    folds = np.array_split(common[order], n_splits)
    preds = pd.DataFrame(index=common, columns=LABELS, dtype=float)
    for held in folds:
        train_ids = common.difference(held)
        mapping = calibrate(cats.loc[train_ids], gold.loc[train_ids], strength)
        preds.loc[held] = soft_targets(cats.loc[held], mapping).values
    aucs = per_label_auc(gold.loc[common, LABELS].to_numpy(float), preds.to_numpy(float))
    return pd.Series(aucs, index=LABELS)
