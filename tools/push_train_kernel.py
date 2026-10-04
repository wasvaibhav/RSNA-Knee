"""Push one training experiment as a Kaggle GPU script kernel.

Kaggle script kernels take no runtime parameters, so config constants are baked
into a generated copy of train_armA.py. Every --set must hit exactly one
`NAME = ...` line or the push aborts -- a silently ignored override would make
the experiment log lie about what was trained.

  python tools/push_train_kernel.py --name m01
  python tools/push_train_kernel.py --name m02 --set LABELS_FILE='"blend5.csv"'
  python tools/push_train_kernel.py --name smoke --smoke
"""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poll import kaggle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "train", "train_armA.py")
BUILD = os.path.join(HERE, "train", "_build")
USER = "vaibhavsinghkaira"

CACHE_KERNELS = ["{0}/rsna-knee-cache-shard-{1}".format(USER, i) for i in range(4)]
DATASETS = [
    "{0}/rsna-knee-exp-labels".format(USER),
    "marwanmath/resnet-50-radimagenet-marwan",
]
# one 10% proxy-val fold of the non-gold studies; gold is held out separately
DEFAULTS = {"N_FOLDS": "10", "FOLDS": "[0]"}


def render(name, sets, smoke):
    code = open(SRC, encoding="utf-8").read()
    kv = dict(DEFAULTS)
    kv["RUN_PREFIX"] = '"{0}"'.format(name)
    kv.update(sets)
    for k, v in kv.items():
        pat = re.compile(r"^{0} = .*$".format(re.escape(k)), re.M)
        if len(pat.findall(code)) != 1:
            raise SystemExit("--set {0}: expected exactly one '{0} = ' line".format(k))
        code = pat.sub(lambda m: "{0} = {1}".format(k, v), code, count=1)
    if smoke:
        old = ('    log("fold {0}: train {1}, val {2}, gold held out {3}".format(\n'
               '        FOLD, len(tr_i), len(va_i), len(gd_i)))')
        if old not in code:
            raise SystemExit("smoke hook not found")
        code = code.replace(old, old + "\n    tr_i, va_i = tr_i[:48], va_i[:24]", 1)
    return code, kv


def push(name, sets, smoke, gpu=True, account=USER):
    """Push as `account`. Cache kernels and the labels dataset always come from
    USER (shared view-only with the teammate), whoever runs the experiment."""
    slug = "rsna-knee-exp-{0}".format(name.lower())
    d = os.path.join(BUILD, account, slug)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    code, kv = render(name, sets, smoke)
    with open(os.path.join(d, "train_armA.py"), "w", encoding="utf-8") as fh:
        fh.write(code)
    meta = {
        "id": "{0}/{1}".format(account, slug),
        # slug derives from the title on Kaggle, so keep them in lockstep
        "title": slug,
        "code_file": "train_armA.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_tpu": False,
        # RadImageNet weights are an attached dataset; every other encoder (torchvision
        # ImageNet, timm) downloads its pretrained weights, so it needs internet
        "enable_internet": kv.get("ENCODER", '"rad"') != '"rad"',
        "dataset_sources": DATASETS,
        "competition_sources": [],
        "kernel_sources": CACHE_KERNELS,
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    out = kaggle("kernels", "push", "-p", d, timeout=300, account=account).strip()
    print(out[-500:])
    print("account:", account, "config:", kv)
    # the CLI exits 0 even when the push is rejected (e.g. "Maximum batch GPU
    # session count of 2 reached"), so trust the message, not the return code
    return ("successfully pushed" in out) and ("error" not in out.lower()), slug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="experiment id, e.g. m01")
    ap.add_argument("--set", nargs="*", default=[], help="NAME=VALUE (python literal)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--account", default=USER, help="Kaggle account that runs it")
    a = ap.parse_args()
    sets = dict(s.split("=", 1) for s in a.set)
    if a.smoke:
        sets.setdefault("EPOCHS", "1")
    ok, slug = push(a.name, sets, a.smoke, account=a.account)
    print("{0}: {1}".format(slug, "pushed" if ok else "FAILED"))


if __name__ == "__main__":
    main()
