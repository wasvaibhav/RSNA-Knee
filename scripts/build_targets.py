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
from rsna_knee.labels.cache import load_cache
from rsna_knee.labels.targets import build_training_targets, default_mapping


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--cache", default="work/extractions.jsonl")
    ap.add_argument("--mapping", default="work/label_mapping.csv", help="from eval_labels.py; defaults used if missing")
    ap.add_argument("--gold-weight", type=float, default=3.0)
    ap.add_argument("--label-table", nargs="*", default=[],
                    help="public report-label tables (CSV/parquet); fused and preferred over --cache extractions")
    ap.add_argument("--table-weight", type=float, default=1.0,
                    help="weight of the fused tables vs. our own extractions where both exist (1 = tables only)")
    ap.add_argument("--teacher", default=None, help="OOF predictions CSV (study x 12 labels)")
    ap.add_argument("--teacher-alpha", type=float, default=0.3)
    ap.add_argument("--out", default="work/targets.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv).set_index(STUDY_ID)
    gold = df[LABELS].astype(float)
    mapping = pd.read_csv(args.mapping, index_col=0) if Path(args.mapping).exists() else default_mapping()
    targets = build_training_targets(list(df.index), load_cache(args.cache), gold, mapping, args.gold_weight)

    if args.label_table:
        from rsna_knee.labels.public_tables import fuse, load_label_table
        from rsna_knee.metrics import per_label_auc

        tables = []
        for path in args.label_table:
            try:
                t = load_label_table(path, mapping)
            except Exception as e:  # a malformed table must not stop training
                print(f"skipping label table {path}: {e}")
                continue
            g = gold.dropna().index.intersection(t.index)
            aucs = per_label_auc(gold.loc[g, LABELS].to_numpy(float), t.loc[g, LABELS].fillna(0.5).to_numpy(float)) if len(g) else []
            print(f"label table {path}: {len(t)} studies, gold AUC {pd.Series(aucs).mean():.4f} on {len(g)} gold")
            tables.append(t)
        if tables:
            table = fuse(tables).reindex(targets.index)
            ok = table[LABELS].notna() & ~targets["is_gold"].to_numpy()[:, None]
            own = targets[LABELS]
            w = args.table_weight
            mixed = table[LABELS].where(own.isna(), w * table[LABELS] + (1 - w) * own)
            targets[LABELS] = own.where(~ok, mixed)
            print(f"label tables applied to {int(ok.any(axis=1).sum())} non-gold studies (weight {w})")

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
