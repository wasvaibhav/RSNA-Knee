"""Step 1: extract structured findings from every training report with Claude.

Iterate on the prompt with the gold studies first (fast, cheap, synchronous):
    python scripts/extract_labels.py --train-csv train.csv --only-gold --mode sync
    python scripts/eval_labels.py --train-csv train.csv
Then run the bulk pass through the Batches API (50% cheaper), and sweep up
any failures synchronously:
    python scripts/extract_labels.py --train-csv train.csv --mode batch
    python scripts/extract_labels.py --train-csv train.csv --mode sync

Credentials: ANTHROPIC_API_KEY, or an `ant auth login` profile.

No API key? Use the free offline rule-based reader instead (seconds, no network):
    python scripts/extract_labels.py --train-csv train.csv --mode rules --cache work/extractions_rules.jsonl
"""

import argparse
import os

import _path  # noqa: F401
import pandas as pd

from rsna_knee.constants import LABELS, STUDY_ID
from rsna_knee.labels.cache import append_cache, load_cache

DEFAULT_MODEL, DEFAULT_EFFORT = "claude-opus-5-5", "medium"  # mirrors labels/extract.py


def run_rules(reports: dict[str, str], cache_path: str, **_: object) -> dict[str, str]:
    from rsna_knee.labels.rules import RULES_VERSION, extract_rules

    done = load_cache(cache_path, RULES_VERSION)
    for sid, report in reports.items():
        if sid not in done:
            append_cache(cache_path, sid, extract_rules(report), "rules", RULES_VERSION)
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--cache", default="work/extractions.jsonl")
    ap.add_argument("--mode", choices=["batch", "sync", "rules"], default="sync")
    ap.add_argument("--only-gold", action="store_true", help="only studies with gold labels (prompt iteration)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv)
    if args.only_gold:
        df = df[df[LABELS].notna().all(axis=1)]
    if args.limit:
        df = df.head(args.limit)
    reports = {str(s): r for s, r in zip(df[STUDY_ID], df["Report"]) if isinstance(r, str) and r.strip()}
    print(f"{len(reports)} reports -> {args.cache} ({args.mode}, {args.model}, effort={args.effort})")

    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    if args.mode == "rules":
        run = run_rules
    else:
        # Imported only here so the rules mode works without the anthropic package.
        from rsna_knee.labels.extract import run_batch, run_sync

        run = run_batch if args.mode == "batch" else run_sync
    failures = run(reports, args.cache, model=args.model, effort=args.effort)
    print(f"done; {len(failures)} failures")
    for sid, why in list(failures.items())[:20]:
        print(f"  {sid}: {why}")
    if failures:
        print("Re-run with --mode sync to retry failures (sync uses refusal fallbacks).")


if __name__ == "__main__":
    main()
