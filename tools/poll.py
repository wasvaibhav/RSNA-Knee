"""Poll Kaggle kernel(s) until COMPLETE/ERROR. Writes fresh status to stdout.

  python tools/poll.py rsna-knee-cache-smoke
  python tools/poll.py rsna-knee-cache-s0 rsna-knee-cache-s1 ...
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER = "vaibhavsinghkaira"
# Team accounts. The owner's CLI login is the default; a teammate is reached by
# handing the CLI that teammate's access token (a file the teammate saved) through
# KAGGLE_API_TOKEN for one call only. The token is never printed or logged.
TOKEN_FILES = {"busypersonn": r"C:\Users\acer\.kaggle_teammate\access_token"}
ACCOUNTS = [USER] + list(TOKEN_FILES)
# Call kaggle.exe directly, never through cmd.exe: shell=True let cmd treat the
# "|" in a --file-pattern regex as a pipe and silently broke every download.
KAGGLE = shutil.which("kaggle") or "kaggle"


def kaggle(*args, timeout=300, account=USER):
    """Run the kaggle CLI as `account` -> combined output. A hung call (network
    drop) times out instead of freezing the caller; that once stalled the queue."""
    # UTF-8 mode: the CLI writes kernel logs with open()'s default codec, and
    # cp1252 cannot hold the progress-bar glyphs in the ImageNet runs' logs
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    env.pop("KAGGLE_API_TOKEN", None)
    if account != USER:
        with open(TOKEN_FILES[account], encoding="ascii") as fh:
            env["KAGGLE_API_TOKEN"] = fh.read().strip()
    try:
        p = subprocess.run([KAGGLE] + list(args), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, env=env)
        return (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT after {0}s: kaggle {1}".format(timeout, " ".join(args))


def status(slug, account=USER):
    out = kaggle("kernels", "status", "{0}/{1}".format(account, slug), timeout=120,
                 account=account)
    out = out.strip().replace("\n", " ")
    for s in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if s in out:
            return s, out
    return "UNKNOWN", out


def main():
    slugs = sys.argv[1:]
    if not slugs:
        sys.exit("usage: poll.py <slug> [slug...]")
    timeout = time.time() + 60 * 60 * 12
    last = {}
    while time.time() < timeout:
        done = 0
        for s in slugs:
            st, raw = status(s)
            if last.get(s) != st:
                print("{0}  {1:10s} {2}".format(
                    time.strftime("%H:%M:%S"), st, s), flush=True)
                last[s] = st
            if st in ("COMPLETE", "ERROR", "CANCEL"):
                done += 1
        if done == len(slugs):
            break
        time.sleep(30)
    print("final:", {s: last.get(s) for s in slugs}, flush=True)


if __name__ == "__main__":
    main()
