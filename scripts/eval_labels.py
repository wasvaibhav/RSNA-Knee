"""Step 2: measure extraction quality on the gold studies and fit the mapping.

Prints cross-fitted per-label AUC (calibration fitted out-of-fold) and the
category-by-gold table for each label. It also writes every disagreement to a
CSV: the input for the next round of prompt edits (see docs/PROMPT_DESIGN.md).
"""

import argparse
from pathlib import Path

import _path  # noqa: F401
import pandas as pd

from rsna_knee.constants import LABELS, STUDY_ID
from rsna_knee.labels.extract import load_cache
from rsna_knee.labels.schema import LABEL_KEYS
from rsna_knee.labels.targets import calibrate, categories_frame, crossfit_quality, default_mapping


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--cache", default="work/extractions.jsonl")
    ap.add_argument("--out-dir", default="work")
    ap.add_argument("--strength", type=float, default=4.0, help="Beta prior strength for calibration")
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv).set_index(STUDY_ID)
    gold = df.loc[df[LABELS].notna().all(axis=1), LABELS].astype(float)
    ext = load_cache(args.cache)
    cats = categories_frame(ext)
    common = cats.index.intersection(gold.index)
    print(f"gold studies: {len(gold)}, with extractions: {len(common)}")
    if len(common) < 10:
        raise SystemExit("Need extractions for the gold studies first (extract_labels.py --only-gold).")

    quality = crossfit_quality(cats.loc[common], gold.loc[common], strength=args.strength)
    print("\nCross-fitted AUC of report-derived targets vs. gold:")
    print(quality.round(3).to_string())
    print(f"macro: {quality.mean():.4f}")

    print("\nCategory x gold (count of gold positives / total):")
    for label in LABELS:
        tab = pd.crosstab(cats.loc[common, label], gold.loc[common, label])
        print(f"\n{label}\n{tab.to_string()}")

    mapping = calibrate(cats.loc[common], gold.loc[common], args.strength)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(out / "label_mapping.csv")
    print(f"\nmapping -> {out / 'label_mapping.csv'} (defaults were:)\n{default_mapping().round(2).to_string()}")

    # Disagreements: a confident category that contradicts gold. These are the
    # cases to read before editing the prompt's boundary notes.
    rows = []
    for sid in common:
        for label in LABELS:
            c, y = cats.at[sid, label], gold.at[sid, label]
            wrong = (c in ("definite", "probable") and y == 0) or (c in ("absent", "not_mentioned") and y == 1)
            if wrong or c in ("possible", "trace"):
                f = ext[sid]["findings"][LABEL_KEYS[label]]
                rows.append({"study": sid, "label": label, "gold": int(y), "category": c, "grade": f["grade"], "evidence": f["evidence"]})
    pd.DataFrame(rows).to_csv(out / "label_disagreements.csv", index=False)
    print(f"{len(rows)} disagreements/borderline cases -> {out / 'label_disagreements.csv'}")


if __name__ == "__main__":
    main()
