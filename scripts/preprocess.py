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


def _one(args: tuple) -> tuple[str | None, str]:
    """Returns (error or None, laterality source)."""
    src, dst, depth, size, plane, fov_mm = args
    if dst.exists():
        return None, "cached"
    info: dict = {}
    try:
        vol = load_volume(src, depth, size, plane=plane, fov_mm=fov_mm, info=info)
    except Exception as e:  # keep going; the dataset masks missing planes
        return f"{src}: {type(e).__name__}: {e}", "error"
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, vol)
    tmp.rename(dst)  # atomic: an interrupted run never leaves a half-written cache file
    return None, info.get("laterality_source", "n/a")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-budget-hours", type=float, default=None,
                    help="stop scheduling new series after this long; uncached slots are masked in training")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    root = Path(cfg["paths"]["data_dir"]) / "train_series"
    cache = Path(cfg["paths"]["volume_cache"])
    cache.mkdir(parents=True, exist_ok=True)
    selection = pd.read_csv(Path(cfg["paths"]["work_dir"]) / "selection.csv", index_col=0)
    from collections import Counter

    from rsna_knee.constants import slot_plane
    from rsna_knee.engine import data_options

    d, opt = cfg["data"], data_options(cfg)
    jobs = [
        (root / study / str(series), cache / f"{series}.npy", d["cache_depth"], d["image_size"],
         slot_plane(slot) if opt["canonical"] else None, opt["fov_mm"])
        for study, row in selection.iterrows()
        for slot, series in row.dropna().items()
    ]
    print(f"canonical orientation: {opt['canonical']}, FOV crop: {opt['fov_mm']} mm, slots: {opt['slots']}")
    print(f"{len(jobs)} series to cache -> {cache}")
    import time

    deadline = time.time() + args.time_budget_hours * 3600 if args.time_budget_hours else None
    errors, sources = [], Counter()
    with ProcessPoolExecutor(args.workers) as ex:
        futures = [ex.submit(_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            if deadline is not None and time.time() > deadline:
                ex.shutdown(wait=False, cancel_futures=True)
                print(f"time budget reached after {i} series; the rest stay uncached (masked in training)", flush=True)
                break
            err, source = fut.result()
            sources[source] += 1
            if err is not None:
                errors.append(err)
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} ({len(errors)} errors)", flush=True)
    print(f"done; {len(errors)} errors")
    # If most series say "unknown", laterality normalisation is not happening:
    # check which header tags the competition DICOMs actually keep.
    print(f"laterality source per series: {dict(sources)}")
    for e in errors[:20]:
        print("  " + e)


if __name__ == "__main__":
    main()
