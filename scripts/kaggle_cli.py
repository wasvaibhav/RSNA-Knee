"""Push the notebooks to Kaggle, wait for them to run, and submit, all with the Kaggle CLI.

Run this on your own machine (needs `pip install kaggle` and ~/.kaggle/kaggle.json):

    python scripts/kaggle_cli.py train              # push + run the training notebook (GPU, Internet on)
    python scripts/kaggle_cli.py submit -m "v1"     # push + run the submission notebook, then submit it

`submit` attaches the training notebook's output as input when --with-weights
is set (the default), so the trained fold*.pt files are used. Without it, the
notebook falls back to the metadata model.

The final step is exactly:
    kaggle competitions submit -c rsna-knee-abnormality-detection -f submission.csv \\
        -k <user>/<notebook> -v <version> -m "<message>"

One manual step the CLI cannot do: the first time, open the training notebook
on kaggle.com → Add-ons → Secrets and enable ANTHROPIC_API_KEY for it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPETITION = "rsna-knee-abnormality-detection"
TRAIN_SLUG = "rsna-knee-train"
SUBMIT_SLUG = "rsna-knee-submission"


def kaggle(*args: str, capture: bool = True) -> str:
    cmd = ["kaggle", *args]
    print("$", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, capture_output=capture, text=True)
    out = (res.stdout or "") + (res.stderr or "")
    if capture:
        print(out.strip())
    if res.returncode != 0:
        raise SystemExit(f"kaggle CLI failed ({res.returncode})")
    return out


def username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    for p in (Path.home() / ".kaggle" / "kaggle.json", Path.home() / ".config" / "kaggle" / "kaggle.json"):
        if p.exists():
            return json.loads(p.read_text())["username"]
    raise SystemExit("No Kaggle credentials: put kaggle.json in ~/.kaggle/ (Kaggle → Settings → Create New Token).")


def push(user: str, slug: str, title: str, notebook: str, gpu: bool, internet: bool, kernel_sources: list[str]) -> int:
    """Push a notebook as a new kernel version; returns the version number."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(REPO / "kaggle" / notebook, Path(tmp) / notebook)
        meta = {
            "id": f"{user}/{slug}",
            "title": title,
            "code_file": notebook,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": gpu,
            "enable_internet": internet,
            "competition_sources": [COMPETITION],
            "dataset_sources": [],
            "kernel_sources": kernel_sources,
        }
        (Path(tmp) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        out = kaggle("kernels", "push", "-p", tmp)
    m = re.search(r"version\s+(\d+)", out, re.IGNORECASE)
    if not m:
        raise SystemExit("Pushed, but could not read the version number from the CLI output above.")
    return int(m.group(1))


def wait(user: str, slug: str, poll: int, timeout_h: float) -> None:
    deadline = time.time() + timeout_h * 3600
    while True:
        out = kaggle("kernels", "status", f"{user}/{slug}").lower()
        if "complete" in out:
            return
        if "error" in out or "cancel" in out:
            raise SystemExit(f"{slug} failed on Kaggle. Logs: kaggle kernels output {user}/{slug} -p ./logs")
        if time.time() > deadline:
            raise SystemExit(f"timed out waiting for {slug}; check https://www.kaggle.com/code/{user}/{slug}")
        time.sleep(poll)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["train", "submit"])
    ap.add_argument("-m", "--message", default="rsna-knee submission")
    ap.add_argument("--no-weights", action="store_true", help="submit without attaching the training output")
    ap.add_argument("--no-wait", action="store_true", help="push only")
    ap.add_argument("--poll", type=int, default=120, help="seconds between status checks")
    args = ap.parse_args()

    if shutil.which("kaggle") is None:
        raise SystemExit("Kaggle CLI not found: pip install kaggle")
    user = username()

    if args.action == "train":
        version = push(user, TRAIN_SLUG, "RSNA Knee Train", "rsna_knee_train.ipynb", gpu=True, internet=True, kernel_sources=[])
        print(f"training notebook version {version}: https://www.kaggle.com/code/{user}/{TRAIN_SLUG}")
        if not args.no_wait:
            wait(user, TRAIN_SLUG, args.poll, timeout_h=12.5)
            print("training finished; next: python scripts/kaggle_cli.py submit -m '...'")
        return

    sources = [] if args.no_weights else [f"{user}/{TRAIN_SLUG}"]
    version = push(user, SUBMIT_SLUG, "RSNA Knee Submission", "rsna_knee_submission.ipynb", gpu=True, internet=False, kernel_sources=sources)
    print(f"submission notebook version {version}: https://www.kaggle.com/code/{user}/{SUBMIT_SLUG}")
    if args.no_wait:
        print(f"when it completes: kaggle competitions submit -c {COMPETITION} -f submission.csv "
              f"-k {user}/{SUBMIT_SLUG} -v {version} -m \"{args.message}\"")
        return
    wait(user, SUBMIT_SLUG, args.poll, timeout_h=1.0)
    kaggle("competitions", "submit", "-c", COMPETITION, "-f", "submission.csv",
           "-k", f"{user}/{SUBMIT_SLUG}", "-v", str(version), "-m", args.message)
    print(f"submitted. Scores: kaggle competitions submissions -c {COMPETITION}")


if __name__ == "__main__":
    sys.exit(main())
