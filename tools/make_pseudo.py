"""Build round-1 pseudo-label files from the two 5-fold teachers (pre-registered).

Teacher signal per study = mean of teacher A (RadImageNet, ta0..ta4) and teacher B
(ImageNet, tb0..tb4) OUT-OF-FOLD probabilities: every study's teacher value comes
from models that never trained on it. The 58 gold studies are in no teacher's
training set and their labels are left untouched (they are never trained on).

Two variants, fixed in advance (EXPERIMENTS.md) -- no knob is tuned on gold:
  pl_a.csv  report-stated cells (state p/n) kept; silent cells (u) -> 0.5*LLM + 0.5*teacher
  pl_b.csv  every cell -> 0.7*LLM + 0.3*teacher  (soft distillation)

  python tools/make_pseudo.py runs        # reads runs/ta*/ and runs/tb*/ OOF csvs
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_bench import HERE, L  # noqa: E402

OUT = os.path.join(HERE, "exp_labels_ds")


def teacher_oof(runs, arm):
    files = sorted(glob.glob(os.path.join(runs, "{0}[0-4]".format(arm), "*_oof_fold*.csv")))
    if len(files) != 5:
        raise SystemExit("teacher {0}: expected 5 OOF files, found {1}".format(arm, len(files)))
    o = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    o["STUDY_UID"] = o["STUDY_UID"].astype(str)
    if o["STUDY_UID"].duplicated().any():
        raise SystemExit("teacher {0}: a study appears in two folds -- not out of fold".format(arm))
    return o.set_index("STUDY_UID")[L]


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
    opus = pd.read_csv(os.path.join(HERE, "labels_ds", "labels_v1_opus45.csv"))
    opus["STUDY_UID"] = opus["STUDY_UID"].astype(str)
    opus = opus.set_index("STUDY_UID")
    gold = opus["IS_GOLD"].fillna(False).astype(bool)
    nongold = opus.index[~gold]

    ta, tb = teacher_oof(runs, "ta"), teacher_oof(runs, "tb")
    for name, t in (("ta", ta), ("tb", tb)):
        if set(t.index) != set(nongold):
            raise SystemExit("teacher {0} OOF covers {1} studies, expected the {2} non-gold".format(
                name, len(t), len(nongold)))
    teach = (ta.loc[nongold] + tb.loc[nongold]) / 2

    llm = opus.loc[nongold, L]
    silent = np.stack([(opus.loc[nongold, c + "_state"] == "u").to_numpy() for c in L], axis=1)

    a = llm.copy()
    a[:] = np.where(silent, 0.5 * llm.to_numpy() + 0.5 * teach.to_numpy(), llm.to_numpy())
    b = 0.7 * llm + 0.3 * teach

    meta_cols = ["IS_GOLD"] + [c for c in opus.columns if c.startswith("GOLD_")]
    for fname, new in (("pl_a.csv", a), ("pl_b.csv", b)):
        df = opus[L + meta_cols].copy()
        df.loc[nongold, L] = new.to_numpy()          # gold rows keep their LLM labels
        df.insert(0, "STUDY_UID", df.index)
        df.to_csv(os.path.join(OUT, fname), index=False)
        delta = (df.loc[nongold, L] - llm).abs()
        print("{0}: {1} rows; mean |change| {2:.4f}; cells changed >0.05: {3:.1%}".format(
            fname, len(df), float(delta.to_numpy().mean()),
            float((delta.to_numpy() > 0.05).mean())))
        print("   per finding mean |change|: " + ", ".join(
            "{0}={1:.3f}".format(c[:8], delta[c].mean()) for c in L))
    print("silent (u) share of non-gold cells: {0:.1%}".format(silent.mean()))


if __name__ == "__main__":
    main()
