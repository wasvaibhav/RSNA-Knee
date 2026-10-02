"""Find the competition data and attached weights under /kaggle/input.

Kaggle has changed where inputs are mounted (e.g. ``/kaggle/input/<slug>``
vs ``/kaggle/input/competitions/<slug>``). Hard-coding one layout fails with
FileNotFoundError on the other, so both notebooks search instead.
"""

from __future__ import annotations

import os
from pathlib import Path

INPUT = Path("/kaggle/input")


def find_data_dir(explicit: str | None = None, root: Path = INPUT, max_depth: int = 4) -> str:
    """Directory holding sample_submission.csv + test_series.csv (prefers an 'rsna-knee' path)."""
    if explicit:
        return explicit
    for depth in range(max_depth + 1):
        pattern = "/".join(["*"] * depth + ["sample_submission.csv"])
        hits = [p.parent for p in root.glob(pattern) if (p.parent / "test_series.csv").exists()]
        if hits:
            hits.sort(key=lambda p: ("rsna-knee" not in str(p), len(str(p))))
            return str(hits[0])
    listing = sorted(str(p) for p in root.glob("*/*"))[:30] if root.exists() else []
    raise FileNotFoundError(
        f"Competition data not found under {root}. Add it via 'Add Input' → Competitions → "
        f"RSNA Knee Abnormality Detection. Found: {listing}"
    )


def find_weights_dir(explicit: str | None = None, root: Path = INPUT, exclude: str | None = None, max_depth: int = 7) -> str | None:
    """Directory that contains fold*.pt somewhere below it, or None.

    Breadth-first, skipping the competition data (``exclude``) so the ~800k
    DICOM files are never listed.
    """
    if explicit:
        return explicit
    if not root.exists():
        return None
    skip = Path(exclude).resolve() if exclude else None
    frontier = [root]
    for _ in range(max_depth):
        nxt = []
        for d in frontier:
            if skip is not None and d.resolve() == skip:
                continue
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            if any(e.is_file() and e.name.startswith("fold") and e.name.endswith(".pt") for e in entries):
                return str(d)
            nxt += [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
        frontier = nxt
    return None
