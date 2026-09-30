"""Kaggle inference: test DICOMs -> submission.csv (no internet, 9 h limit).

    python scripts/predict.py --data-dir /kaggle/input/rsna-knee-abnormality-detection \
        --checkpoints /kaggle/input/<your-weights-dataset> --out submission.csv

Without --checkpoints (or with an empty directory) the metadata fallback model
is used. Efficiency prize: --max-models 1 --no-tta. See rsna_knee/submit.py.
"""

import argparse

import _path  # noqa: F401

from rsna_knee.submit import make_submission


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="/kaggle/input/rsna-knee-abnormality-detection")
    ap.add_argument("--checkpoints", default=None)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--max-models", type=int, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time-budget-hours", type=float, default=8.5)
    args = ap.parse_args()
    make_submission(
        args.data_dir, args.checkpoints, args.out, args.max_models, not args.no_tta,
        args.batch_size, args.workers, args.time_budget_hours,
    )


if __name__ == "__main__":
    main()
