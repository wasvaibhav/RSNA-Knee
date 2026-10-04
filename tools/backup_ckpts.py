"""Back up every trained checkpoint on the owner's account, twice:

  1. backups/ckpts/ on this machine (not in git -- ~1.7 GB of binaries)
  2. the private Kaggle dataset <USER>/rsna-knee-ckpt-backup

Resumable: a checkpoint already downloaded and loadable is not fetched again.
Every file is verified with torch.load before upload; name, bytes, SHA-256 and
source kernel go to backups/CKPT_MANIFEST.csv, which is committed to git at the
end. After the upload the dataset's file list is checked against the manifest.

  python tools/backup_ckpts.py            # progress in backups/backup_ckpts.log
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poll import USER, kaggle  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(HERE, "backups", "ckpts")
MANIFEST = os.path.join(HERE, "backups", "CKPT_MANIFEST.csv")
DATASET = "{0}/rsna-knee-ckpt-backup".format(USER)

# kernel slug -> checkpoint files it holds (every trained model behind EXPERIMENTS.md
# that lives on USER's account; failed runs have no checkpoint)
MODELS = ["m01", "m02", "m03", "m04", "m06", "s1", "s2"] + \
         ["ta{0}".format(k) for k in range(5)] + ["tb{0}".format(k) for k in range(5)]
SOURCES = {"rsna-knee-exp-{0}".format(n):
           ["{0}_fold{1}.pt".format(n, n[-1] if n[:2] in ("ta", "tb") else 0)] for n in MODELS}
SOURCES["rsna-knee-fx1"] = ["fx1_head_fold{0}_seed{1}.pt".format(k, s)
                            for k in range(5) for s in range(3)]


def log(m):
    print("{0}  {1}".format(time.strftime("%Y-%m-%d %H:%M:%S"), m), flush=True)


def loadable(path):
    import torch
    try:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        return isinstance(sd, dict) and ("model" in sd or "head" in sd)
    except Exception:
        return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(slug, names):
    pat = "^(" + "|".join(re.escape(n) for n in names) + ")$"
    for attempt in range(5):
        missing = [n for n in names if not (os.path.isfile(os.path.join(DST, n))
                                            and loadable(os.path.join(DST, n)))]
        if not missing:
            return True
        out = kaggle("kernels", "output", "{0}/{1}".format(USER, slug), "-p", DST, "-o",
                     "--file-pattern", pat, timeout=3600)
        log("{0}: attempt {1}, wanted {2}: {3}".format(
            slug, attempt + 1, len(missing), " ".join(out.split())[-160:]))
        time.sleep(10)
    return False


def git(*args):
    p = subprocess.run(["git"] + list(args), cwd=HERE, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main():
    os.makedirs(DST, exist_ok=True)
    bad = [slug for slug, names in SOURCES.items() if not fetch(slug, names)]
    if bad:
        log("FAILED to fetch/verify: {0} -- nothing uploaded".format(bad))
        return
    for f in os.listdir(DST):               # the CLI also drops kernel logs here
        if f.endswith(".log"):
            os.remove(os.path.join(DST, f))

    rows = []
    for slug, names in SOURCES.items():
        for n in names:
            p = os.path.join(DST, n)
            rows.append({"file": n, "bytes": os.path.getsize(p), "sha256": sha256(p),
                         "source_kernel": "{0}/{1}".format(USER, slug)})
    with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log("verified {0} files, {1:.2f} GB; manifest written".format(
        len(rows), sum(r["bytes"] for r in rows) / 1e9))

    with open(os.path.join(DST, "dataset-metadata.json"), "w") as fh:
        json.dump({"title": "rsna-knee-ckpt-backup", "id": DATASET,
                   "licenses": [{"name": "other"}]}, fh, indent=2)
    # a dataset that does not exist answers 403 (not 404), so only "ready" means it exists
    exists = "ready" in kaggle("datasets", "status", DATASET, timeout=120).lower()
    if not exists:                           # private unless --public is passed
        out = kaggle("datasets", "create", "-p", DST, "-q", timeout=6 * 3600)
        exists = "already" in out.lower()    # created by an earlier, interrupted run
    if exists:
        out = kaggle("datasets", "version", "-p", DST, "-m", "checkpoint backup", "-q",
                     timeout=6 * 3600)
    log("upload ({0}): {1}".format("version" if exists else "create", " ".join(out.split())[-200:]))

    want = {r["file"] for r in rows}
    for _ in range(90):
        time.sleep(60)
        st = kaggle("datasets", "status", DATASET, timeout=120).lower()
        listing = kaggle("datasets", "files", DATASET, "--page-size", "200", timeout=300)
        have = {line.split()[0] for line in listing.splitlines() if line.strip().endswith(
            tuple("0123456789")) and line.split() and line.split()[0].endswith(".pt")}
        if "ready" in st and want <= have:
            log("DATASET READY: {0} has all {1} checkpoints".format(DATASET, len(want)))
            break
    else:
        log("dataset not confirmed ready with all files after 90 min -- check on Kaggle")
        return

    rc, out = git("add", os.path.relpath(MANIFEST, HERE))
    rc2, out2 = git("commit", "-m", "Add checkpoint backup manifest ({0} files, Kaggle dataset {1})".format(
        len(rows), DATASET))
    log("git: {0} {1}".format(rc2, out2.splitlines()[0] if out2 else ""))
    log("BACKUP DONE")


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes   # keep the machine from idle-sleeping while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    main()
