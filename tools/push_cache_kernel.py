"""Generate and push Kaggle script kernels for cache building.

Kaggle script kernels cannot take runtime parameters, so shard configuration is
baked into a generated copy of build_cache.py before each push.

  python tools/push_cache_kernel.py --smoke          # ~9 studies, validates logic
  python tools/push_cache_kernel.py --shard 0 --n 6  # one real shard
  python tools/push_cache_kernel.py --all --n 6      # push all 6 shards
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poll import kaggle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "cache", "build_cache.py")
BUILD = os.path.join(HERE, "cache", "_build")
USER = "vaibhavsinghkaira"
COMP = "rsna-knee-abnormality-detection"


def render(shard, n_shards, threads=8, size=256):
    code = open(SRC, encoding="utf-8").read()
    if size != 256:
        # stored resolution; training crops IMG out of it (256->224, 320->288)
        if code.count("SIZE = 256\n") != 1:
            raise SystemExit("could not find the single 'SIZE = 256' line to override")
        code = code.replace("SIZE = 256\n", "SIZE = {0}\n".format(size), 1)
    code = code.replace(
        'SHARD = int(os.environ.get("RSNA_SHARD", "0"))',
        "SHARD = {0}".format(shard))
    code = code.replace(
        'N_SHARDS = int(os.environ.get("RSNA_N_SHARDS", "6"))',
        "N_SHARDS = {0}".format(n_shards))
    code = code.replace(
        'THREADS = int(os.environ.get("RSNA_THREADS", "8"))',
        "THREADS = {0}".format(threads))
    return code


def push(shard, n_shards, slug, title, enable_gpu=False, size=256):
    d = os.path.join(BUILD, slug)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

    with open(os.path.join(d, "build_cache.py"), "w", encoding="utf-8") as fh:
        fh.write(render(shard, n_shards, size=size))

    meta = {
        "id": "{0}/{1}".format(USER, slug),
        "title": title,
        "code_file": "build_cache.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [COMP],
        "kernel_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    out = kaggle("kernels", "push", "-p", d, timeout=300).strip()
    print(out[-400:])
    # the CLI exits 0 even when a push is rejected, so trust the message
    return "successfully pushed" in out and "error" not in out.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--size", type=int, default=256, help="stored px (320 for 288 training)")
    a = ap.parse_args()

    if a.smoke:
        # 500 shards -> shard 0 holds ~9 studies: enough to validate ordering,
        # cropping, laterality and to measure seconds-per-study
        ok = push(0, 500, "rsna-knee-cache-smoke", "RSNA Knee Cache Smoke")
        print("smoke pushed" if ok else "smoke FAILED")
        return

    targets = range(a.n) if a.all else [a.shard]
    for s in targets:
        if s is None:
            sys.exit("need --shard or --all")
        tag = "" if a.size == 256 else str(a.size)
        # Kaggle derives the slug from the title: "RSNA Knee Cache320 Shard 0"
        # -> rsna-knee-cache320-shard-0, next to the untouched 256 px set
        ok = push(s, a.n,
                  "rsna-knee-cache{0}-s{1}".format(tag, s),
                  "RSNA Knee Cache{0} Shard {1}".format(tag, s), size=a.size)
        print("shard {0}: {1}".format(s, "pushed" if ok else "FAILED"))


if __name__ == "__main__":
    main()
