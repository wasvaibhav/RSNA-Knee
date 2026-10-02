"""Pick one series per anatomical plane for each study.

A study has 3-14 series. The model takes exactly one per plane, which keeps
compute fixed and makes the inference runtime predictable. That matters for
both the 9-hour limit and the efficiency prize. Fluid-sensitive (fat-suppressed
T2/PD/STIR) series are preferred: every target finding except OA bone changes
shows up best on them, and OA cartilage loss is still visible.
"""

from __future__ import annotations

import pandas as pd

from rsna_knee.constants import PLANES, SERIES_ID, STUDY_ID, slot_names

IDEAL_SLICES = (20, 60)


def score_series(row: pd.Series) -> float:
    score = 10.0 * float(row.get("Fluid_Sensitive", 0) or 0)
    n = row.get("n_slices")
    if n is not None and not pd.isna(n):
        lo, hi = IDEAL_SLICES
        # Too few slices misses anatomy; very long series are usually
        # localizers or 3D isotropic acquisitions that resample poorly.
        score += 2.0 if lo <= n <= hi else 0.0
        score += min(float(n), hi) / 1000.0  # tiebreak: more coverage
    return score


def select_series(series_df: pd.DataFrame, mode: str = "planes") -> pd.DataFrame:
    """Return study x slot table of chosen SeriesInstanceUIDs (NaN where a slot is empty).

    ``mode="planes"``: one column per plane. ``mode="plane_fs"``: one column per
    plane x fluid-sensitivity ("Sagittal|fs", "Sagittal|nonfs", ...).
    """
    df = series_df.copy()
    df["_score"] = df.apply(score_series, axis=1)
    df = df[df["Anatomical_Plane"].isin(PLANES)]
    if mode == "plane_fs":
        fs = df.get("Fluid_Sensitive", pd.Series(0, index=df.index)).fillna(0).astype(int)
        df["_slot"] = df["Anatomical_Plane"] + "|" + fs.map({1: "fs", 0: "nonfs"})
    else:
        df["_slot"] = df["Anatomical_Plane"]
    best = df.sort_values([STUDY_ID, "_slot", "_score", SERIES_ID], ascending=[True, True, False, True])
    best = best.drop_duplicates([STUDY_ID, "_slot"])
    table = best.pivot(index=STUDY_ID, columns="_slot", values=SERIES_ID)
    table.columns.name = None
    return table.reindex(columns=slot_names(mode))
