"""Step 3: build work/targets.csv (12 soft targets + weight + is_gold per study).

Round 2+ (noisy-student): pass --teacher with out-of-fold predictions from a
previous training run to blend image-model beliefs into the report targets.
Reports miss findings, and the image model catches some of them. Gold labels
are never blended.
"""

import argparse
from pathlib import Path

import _path  # noqa: F401
import pandas as pd

from rsna_knee.constants import LABELS, STUDY_ID
from rsna_knee.labels.extract import load_cache
from rsna_knee.labels.targets import build_training_targets, default_mapping


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--cache", default="work/extractions.jsonl")
    ap.add_argument("--mapping", default="work/label_mapping.csv", help="from eval_labels.py; defaults used if missing")
    ap.add_argument("--gold-weight", type=float, default=3.0)
    ap.add_argument("--teacher", default=None, help="OOF predictions CSV (study x 12 labels)")
    ap.add_argument("--teacher-alpha", type=float, default=0.3)
    ap.add_argument("--out", default="work/targets.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv).set_index(STUDY_ID)
    gold = df[LABELS].astype(float)
    mapping = pd.read_csv(args.mapping, index_col=0) if Path(args.mapping).exists() else default_mapping()
    targets = build_training_targets(list(df.index), load_cache(args.cache), gold, mapping, args.gold_weight)

    if args.teacher:
        teacher = pd.read_csv(args.teacher, index_col=0).reindex(targets.index)
        blend = ~targets["is_gold"] & teacher[LABELS].notna().all(axis=1) & targets[LABELS].notna().all(axis=1)
        a = args.teacher_alpha
        targets.loc[blend, LABELS] = (1 - a) * targets.loc[blend, LABELS] + a * teacher.loc[blend, LABELS]
        print(f"blended teacher into {int(blend.sum())} studies (alpha={a})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    targets.index.name = STUDY_ID
    targets.to_csv(args.out)
    n_lab = int(targets[LABELS].notna().any(axis=1).sum())
    print(f"{len(targets)} studies, {n_lab} with targets, {int(targets['is_gold'].sum())} gold -> {args.out}")


if __name__ == "__main__":
    main()
