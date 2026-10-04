"""Push one fast feature-cache run (train/fast_model.py) as a Kaggle GPU script kernel.

Every --set must hit exactly one `NAME = ...` line in fast_model.py or the push
aborts. Cache kernels and the labels dataset always belong to USER (shared
view-only with the teammate); the 320 px cache has not been shared, so cache
"320" runs must use USER's account.

  python tools/push_fast_kernel.py --name fx1 --account vaibhavsinghkaira
  python tools/push_fast_kernel.py --name fx2 --account busypersonn \
      --set ENCODER='"timm:vit_base_patch14_dinov2.lvd142m"'
"""
import argparse
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poll import USER, kaggle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "train", "fast_model.py")
BUILD = os.path.join(HERE, "train", "_build_fast")
CACHES = {"256": ["{0}/rsna-knee-cache-shard-{1}".format(USER, i) for i in range(4)],
          "320": ["{0}/rsna-knee-cache320-shard-{1}".format(USER, i) for i in range(4)]}
DATASETS = ["{0}/rsna-knee-exp-labels".format(USER),
            "marwanmath/resnet-50-radimagenet-marwan"]


def render(name, sets):
    code = open(SRC, encoding="utf-8").read()
    kv = {"RUN_PREFIX": '"{0}"'.format(name)}
    kv.update(sets)
    for k, v in kv.items():
        pat = re.compile(r"^{0} = .*$".format(re.escape(k)), re.M)
        if len(pat.findall(code)) != 1:
            raise SystemExit("--set {0}: expected exactly one '{0} = ' line".format(k))
        code = pat.sub(lambda m: "{0} = {1}".format(k, v), code, count=1)
    compile(code, name, "exec")
    return code, kv


def push(name, sets, account, cache="256"):
    if cache != "256" and account != USER:
        raise SystemExit("the {0} px cache is only accessible to {1}".format(cache, USER))
    slug = "rsna-knee-{0}".format(name.lower())
    d = os.path.join(BUILD, account, slug)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    code, kv = render(name, sets)
    with open(os.path.join(d, "fast_model.py"), "w", encoding="utf-8") as fh:
        fh.write(code)
    meta = {"id": "{0}/{1}".format(account, slug), "title": slug,
            "code_file": "fast_model.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_tpu": False,
            # timm encoders download their pretrained weights; RadImageNet is attached
            "enable_internet": kv.get("ENCODER", '"rad"') != '"rad"',
            "dataset_sources": DATASETS, "competition_sources": [],
            "kernel_sources": CACHES[cache]}
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    out = kaggle("kernels", "push", "-p", d, timeout=300, account=account).strip()
    print(out[-400:])
    print("account:", account, "cache:", cache, "config:", kv)
    return ("successfully pushed" in out) and ("error" not in out.lower()), slug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--account", default=USER)
    ap.add_argument("--cache", default="256", choices=sorted(CACHES))
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    ok, slug = push(a.name, dict(s.split("=", 1) for s in a.set), a.account, a.cache)
    print("{0}: {1}".format(slug, "pushed" if ok else "FAILED"))


if __name__ == "__main__":
    main()
