"""Step 5: decode each selected series once into a uint8 volume cache.

Decoding 820k DICOMs every epoch would dominate training time. Caching only the
three selected series per study at 32x256x256 uint8 takes about 2 MB per series
(~27 GB for the training set) and turns each epoch into memory-mapped reads.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import pandas as pd

from rsna_knee.config import load_config
from rsna_knee.data.dicom import load_volume


def _one(args: tuple[Path, Path, int, int]) -> str | None:
    src, dst, depth, size = args
    if dst.exists():
        return None
    try:
        vol = load_volume(src, depth, size)
    except Exception as e:  # keep going; the dataset masks missing planes
        return f"{src}: {type(e).__name__}: {e}"
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, vol)
    tmp.rename(dst)  # atomic: an interrupted run never leaves a half-written cache file
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    root = Path(cfg["paths"]["data_dir"]) / "train_series"
    cache = Path(cfg["paths"]["volume_cache"])
    cache.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(Path(cfg["paths"]["work_dir"]) / "selection.csv", index_col=0)
    d = cfg["data"]
    jobs = [
        (root / study / str(series), cache / f"{series}.npy", d["cache_depth"], d["image_size"])
        for study, row in selection.iterrows()
        for series in row.dropna()
    ]
    print(f"{len(jobs)} series to cache -> {cache}")
    errors = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, fut in enumerate(as_completed(ex.submit(_one, j) for j in jobs), 1):
            if (err := fut.result()) is not None:
                errors.append(err)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} ({len(errors)} errors)", flush=True)
    print(f"done; {len(errors)} errors")
    for e in errors[:20]:
        print("  " + e)


if __name__ == "__main__":
    main()
