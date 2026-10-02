"""Drive scripts/kaggle_cli.py against a fake `kaggle` executable."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAKE = """#!/usr/bin/env python3
import json, os, sys
log = os.environ["FAKE_KAGGLE_LOG"]
args = sys.argv[1:]
rec = {"args": args}
if args[:2] == ["kernels", "push"]:
    rec["meta"] = json.load(open(os.path.join(args[3], "kernel-metadata.json")))
    rec["files"] = sorted(os.listdir(args[3]))
    print("Kernel version 7 successfully pushed.  Please check progress at https://www.kaggle.com/code/x")
elif args[:2] == ["kernels", "status"]:
    print(f'{args[2]} has status "KernelWorkerStatus.COMPLETE"')
elif args[:2] == ["competitions", "submit"]:
    print("Successfully submitted to RSNA Knee Abnormality Detection")
open(log, "a").write(json.dumps(rec) + "\\n")
"""


def run_cli(tmp_path: Path, *args: str) -> list[dict]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "kaggle"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    log = tmp_path / "log.jsonl"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_KAGGLE_LOG": str(log), "KAGGLE_USERNAME": "vaibhavsinghkaira"}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "kaggle_cli.py"), *args, "--poll", "0"], check=True, env=env)
    return [json.loads(l) for l in log.read_text().splitlines()]


def test_submit_pushes_waits_and_submits_with_version(tmp_path):
    calls = run_cli(tmp_path, "submit", "-m", "first try")
    push, status, submit = calls
    assert push["meta"]["id"] == "vaibhavsinghkaira/rsna-knee-submission"
    assert push["meta"]["enable_internet"] is False and push["meta"]["competition_sources"] == ["rsna-knee-abnormality-detection"]
    assert push["meta"]["kernel_sources"] == ["vaibhavsinghkaira/rsna-knee-train"]
    assert "rsna_knee_submission.ipynb" in push["files"]
    assert status["args"][:2] == ["kernels", "status"]
    assert submit["args"] == [
        "competitions", "submit", "-c", "rsna-knee-abnormality-detection", "-f", "submission.csv",
        "-k", "vaibhavsinghkaira/rsna-knee-submission", "-v", "7", "-m", "first try",
    ]


def test_train_push_has_gpu_and_internet(tmp_path):
    (push, _status) = run_cli(tmp_path, "train")
    assert push["meta"]["id"] == "vaibhavsinghkaira/rsna-knee-train"
    assert push["meta"]["enable_gpu"] is True and push["meta"]["enable_internet"] is True


def test_submit_without_weights(tmp_path):
    push = run_cli(tmp_path, "submit", "--no-weights")[0]
    assert push["meta"]["kernel_sources"] == []
