"""Score a model experiment's held-out gold predictions (same protocol as label_bench).

Each argument is a gold-prediction CSV written by the trainer
(<name>_gold_fold0.csv). Several CSVs = their per-column rank average (an
ensemble). --base gives the paired-bootstrap reference (normally M01).

  python tools/score_gold.py runs/m01/m01_gold_fold0.csv
  python tools/score_gold.py runs/m02/m02_gold_fold0.csv --base runs/m01/m01_gold_fold0.csv
  python tools/score_gold.py runs/m01/*.csv runs/m03/*.csv --base runs/m01/m01_gold_fold0.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_bench import HERE, L, N_BOOT, SEED, auc, macro  # noqa: E402


def gold():
    t = pd.read_csv(os.path.join(HERE, "comp", "train.csv"))
    g = t.dropna(subset=["ACL"]).copy()
    g["StudyInstanceUID"] = g["StudyInstanceUID"].astype(str)
    g = g.set_index("StudyInstanceUID")
    assert len(g) == 58
    return g


def load(paths, idx):
    ranks = []
    for p in paths:
        d = pd.read_csv(p)
        d["STUDY_UID"] = d["STUDY_UID"].astype(str)
        d = d.set_index("STUDY_UID").reindex(idx)
        if d[L].isna().any().any():
            raise SystemExit("{0} does not cover all 58 gold studies".format(p))
        ranks.append(d[L].rank(pct=True).to_numpy())
    return np.mean(ranks, axis=0)


def score(preds, base=()):
    """-> dict(macro, ci_lo, ci_hi, per{label: auc}, and delta fields if base)."""
    g = gold()
    Y = g[L].to_numpy(float)
    X = load(preds, g.index)
    rng = np.random.RandomState(SEED)
    boots = [rng.randint(0, 58, 58) for _ in range(N_BOOT)]
    mb = np.array([macro(Y[b], X[b]) for b in boots])
    r = {"macro": macro(Y, X), "ci_lo": np.percentile(mb, 2.5),
         "ci_hi": np.percentile(mb, 97.5),
         "per": {c: auc(Y[:, j], X[:, j]) for j, c in enumerate(L)}}
    if base:
        B = load(base, g.index)
        d = mb - np.array([macro(Y[b], B[b]) for b in boots])
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        r.update(delta=r["macro"] - macro(Y, B), d_lo=lo, d_hi=hi,
                 measurable=bool(lo > 0 or hi < 0))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--base", nargs="*", default=[])
    a = ap.parse_args()
    r = score(a.preds, a.base)
    print("gold macro AUC {0:.4f}  95% CI {1:.4f}-{2:.4f}".format(
        r["macro"], r["ci_lo"], r["ci_hi"]))
    if a.base:
        print("delta vs base {0:+.4f}  95% CI {1:+.4f} to {2:+.4f}  -> {3}".format(
            r["delta"], r["d_lo"], r["d_hi"],
            "measurable" if r["measurable"] else "not measurable"))
    print("  ".join("{0}={1:.3f}".format(c, v) for c, v in r["per"].items()))


if __name__ == "__main__":
    main()
