"""Fallback model: series composition + scanner header -> 12 labels, fit on gold studies.

Used only when no trained image-model weights are attached. It needs no GPU,
no pretrained weights and no report labels, and it trains in seconds inside
the notebook, so a valid, better-than-constant submission always exists.
Participants measured roughly 0.60-0.65 AUC for features of this kind, so
treat it as a safety net, not a contender.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rsna_knee.constants import LABELS, PLANES, SERIES_ID, STUDY_ID
from rsna_knee.data.dicom import read_header

HEADER_TAGS = ["Manufacturer", "MagneticFieldStrength", "ImagingFrequency"]
MANUFACTURERS = ["siemens", "ge", "philips", "canon", "toshiba", "hitachi"]


def _header_row(image_root: Path, study: str, series: str) -> dict[str, float]:
    first = next(iter(sorted((image_root / study / series).glob("*.dcm"))), None)
    tags = read_header(first, HEADER_TAGS) if first is not None else {t: "" for t in HEADER_TAGS}
    maker = tags["Manufacturer"].lower()
    row = {f"maker_{m}": float(m in maker) for m in MANUFACTURERS}
    try:
        field = float(tags["MagneticFieldStrength"] or float(tags["ImagingFrequency"] or 0) / 42.58)
    except ValueError:
        field = 0.0
    row["field_T"] = field
    return row


def study_features(series_df: pd.DataFrame, image_root: str | Path | None = None) -> pd.DataFrame:
    """One feature row per study from the series table (+ one DICOM header if ``image_root``)."""
    df = series_df.copy()
    df["fs"] = df.get("Fluid_Sensitive", 0)
    feats = pd.DataFrame(index=pd.Index(df[STUDY_ID].unique(), name=STUDY_ID))
    feats["n_series"] = df.groupby(STUDY_ID).size()
    feats["n_fluid"] = df.groupby(STUDY_ID)["fs"].sum()
    for plane in PLANES:
        sub = df[df["Anatomical_Plane"] == plane].groupby(STUDY_ID)
        feats[f"{plane}_n"] = sub.size()
        feats[f"{plane}_fluid"] = sub["fs"].sum()
        if "n_slices" in df:
            feats[f"{plane}_slices"] = sub["n_slices"].max()
    if image_root is not None:
        first = df.drop_duplicates(STUDY_ID).set_index(STUDY_ID)[SERIES_ID]
        rows = {s: _header_row(Path(image_root), s, str(r)) for s, r in first.items()}
        feats = feats.join(pd.DataFrame.from_dict(rows, orient="index"))
    return feats.fillna(0.0).astype(float)


class MetadataBaseline:
    def fit(self, feats: pd.DataFrame, labels: pd.DataFrame) -> "MetadataBaseline":
        self.columns = list(feats.columns)
        self.models: dict[str, object] = {}
        self.priors: dict[str, float] = {}
        x = feats.loc[labels.index].to_numpy()
        for label in LABELS:
            y = labels[label].to_numpy()
            self.priors[label] = float(np.mean(y)) if len(y) else 0.5
            if len(np.unique(y)) < 2:
                continue
            # Strong L2: ~58 studies, so anything less overfits badly.
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
            self.models[label] = m.fit(x, y.astype(int))
        return self

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        x = feats.reindex(columns=self.columns, fill_value=0.0).to_numpy()
        out = pd.DataFrame(index=feats.index, columns=LABELS, dtype=float)
        for label in LABELS:
            m = self.models.get(label)
            out[label] = m.predict_proba(x)[:, 1] if m is not None else self.priors[label]
        return out
