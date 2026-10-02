"""Use report-label tables that other competitors published as Kaggle datasets.

Several participants have shared their LLM-extracted labels for all ~4,400
training reports. For example, `pilkwang/rsna-knee-llm-labels` was made with
Claude Opus 4.5, and others came from flight0234, stevenleehans and yunusgmsoy.
They are public, so every participant can use them. With no API budget they
are the highest-quality labels available: better than our rule-based reader
and comparable to running an LLM ourselves.

The table formats differ and are not documented in one place, so the loader
is deliberately forgiving:
* id column: ``StudyInstanceUID`` (any case), or any column containing "study";
* label columns: matched to the 12 labels by a normalised name, ignoring
  prefixes/suffixes such as ``label_``, ``_prob``, ``_p``, ``_score``;
* values: probabilities in [0, 1] are used as-is. Tri-state strings
  (present/absent/uncertain/unstated) go through the same gold-calibrated
  mapping as our own extractions.
Several tables are fused by averaging the cells they share.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rsna_knee.constants import LABELS, STUDY_ID

_AFFIX = re.compile(r"^(?:label|labels|target|y|llm|report|pred|prob|p)_+|_+(?:prob|probability|p|score|pred|label|llm|soft|target)$")


def _norm(name: str) -> str:
    s = str(name).strip().lower().replace("'", "")
    s = re.sub(r"[\s\-]+", "_", s)
    for _ in range(2):
        s = _AFFIX.sub("", s)
    return re.sub(r"[^a-z0-9]", "", s)


_LABEL_NORM = {_norm(l): l for l in LABELS}
_LABEL_NORM.update({"bakerscyst": "Baker's", "baker": "Baker's", "bakercyst": "Baker's", "patellofemoraloa": "PF OA",
                    "medialmenisc": "Medial Meniscus", "lateralmenisc": "Lateral Meniscus", "jointeffusion": "Effusion"})

# Tri-state strings -> our extraction categories (calibrated in targets.py)
_STATES = {
    "present": "definite", "positive": "definite", "yes": "definite", "true": "definite", "1": "definite",
    "probable": "probable", "likely": "probable",
    "uncertain": "possible", "possible": "possible", "equivocal": "possible", "indeterminate": "possible",
    "absent": "absent", "negative": "absent", "no": "absent", "false": "absent", "0": "absent",
    "unstated": "not_mentioned", "not_mentioned": "not_mentioned", "unknown": "not_mentioned", "none": "not_mentioned", "": "not_mentioned",
}


def _id_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if str(c).strip().lower() == STUDY_ID.lower():
            return c
    return next((c for c in df.columns if "study" in str(c).lower()), None)


def label_columns(df: pd.DataFrame) -> dict[str, str]:
    """{source column: competition label}; first match per label wins."""
    out, used = {}, set()
    for c in df.columns:
        label = _LABEL_NORM.get(_norm(c))
        if label and label not in used:
            out[c] = label
            used.add(label)
    return out


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_label_table(path: str | Path, mapping: pd.DataFrame | None = None) -> pd.DataFrame:
    """study x 12 labels, float in [0, 1] (NaN where the table has no value)."""
    from rsna_knee.labels.targets import default_mapping

    df = _read(Path(path))
    idc = _id_column(df)
    cols = label_columns(df)
    if idc is None or len(cols) < 6:
        raise ValueError(f"{path}: not a label table (id column {idc!r}, {len(cols)} label columns)")
    df = df.drop_duplicates(idc, keep="last").set_index(idc)
    df.index = df.index.astype(str)
    df.index.name = STUDY_ID
    mapping = mapping if mapping is not None else default_mapping()
    out = pd.DataFrame(index=df.index, columns=LABELS, dtype=float)
    for src, label in cols.items():
        col = df[src]
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().mean() > 0.5 and num.dropna().between(0, 1).all():
            out[label] = num.astype(float)
        else:
            cats = col.astype(str).str.strip().str.lower().map(_STATES)
            out[label] = cats.map(mapping.loc[label]).astype(float)
    return out


def fuse(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Cell-wise mean over the tables that have a value."""
    if not tables:
        return pd.DataFrame(columns=LABELS, dtype=float)
    idx = tables[0].index
    for t in tables[1:]:
        idx = idx.union(t.index)
    stack = np.stack([t.reindex(idx)[LABELS].to_numpy(float) for t in tables])
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0) if len(tables) > 1 else stack[0]
    return pd.DataFrame(mean, index=idx, columns=LABELS)


def find_label_tables(root: str | Path = "/kaggle/input", exclude: str | None = None, max_depth: int = 4,
                      max_mb: float = 200) -> list[Path]:
    """CSV/parquet files under ``root`` that look like 12-label report tables."""
    root = Path(root)
    skip = Path(exclude).resolve() if exclude else None
    found, frontier = [], [root] if root.exists() else []
    for _ in range(max_depth):
        nxt = []
        for d in frontier:
            if skip is not None and d.resolve() == skip:
                continue
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    nxt.append(Path(e.path))
                elif e.name.endswith((".csv", ".parquet")) and e.stat().st_size < max_mb * 1e6:
                    p = Path(e.path)
                    try:
                        head = pd.read_parquet(p).head(5) if p.suffix == ".parquet" else pd.read_csv(p, nrows=5)
                    except Exception:
                        continue
                    if _id_column(head) is not None and len(label_columns(head)) >= 8 and "Report" not in head.columns:
                        found.append(p)
        frontier = nxt
    return sorted(found)
