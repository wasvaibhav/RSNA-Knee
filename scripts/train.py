"""Step 6: train the image model fold by fold and save OOF predictions.

    python scripts/train.py --config configs/default.yaml train.folds=[0]
The OOF file doubles as the teacher for the next round (build_targets.py --teacher).
"""

import argparse
import json
import time
from pathlib import Path

import _path  # noqa: F401
import pandas as pd

from rsna_knee.config import load_config
from rsna_knee.constants import LABELS
from rsna_knee.data.dataset import CachedVolumes
from rsna_knee.engine import evaluate, train_fold


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--name", default="baseline", help="run name under work/runs/")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    t_start = time.time()
    cfg = load_config(args.config, args.overrides)
    budget = cfg["train"].get("time_budget_hours")
    deadline = t_start + budget * 3600 if budget else None

    work = Path(cfg["paths"]["work_dir"])
    run_dir = work / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    targets = pd.read_csv(work / "targets.csv", index_col=0)
    folds = pd.read_csv(work / "folds.csv", index_col=0)["fold"]
    selection = pd.read_csv(work / "selection.csv", index_col=0)
    source = CachedVolumes(cfg["paths"]["volume_cache"])

    oof_parts, fold_seconds = [], 0.0
    for fold in cfg["train"]["folds"]:
        if deadline is not None and oof_parts and time.time() + fold_seconds > deadline:
            print(f"skipping fold {fold} and later: not enough time left in the budget", flush=True)
            break
        t0 = time.time()
        preds = train_fold(cfg, fold, folds, targets, selection, source, run_dir, deadline)
        fold_seconds = time.time() - t0
        preds.to_csv(run_dir / f"oof_fold{fold}.csv")
        oof_parts.append(preds)

    oof = pd.concat(oof_parts)
    oof.to_csv(run_dir / "oof.csv")
    metrics = evaluate(oof, targets)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "auc_gold_per_label"}, indent=2))
    if "auc_gold_per_label" in metrics:
        weakest = sorted(metrics["auc_gold_per_label"].items(), key=lambda kv: kv[1])[:4]
        print("weakest labels on gold:", ", ".join(f"{k} {v:.3f}" for k, v in weakest))
    assert list(oof.columns) == LABELS


if __name__ == "__main__":
    main()
