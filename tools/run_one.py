"""Run ONE pre-registered experiment end to end with the queue runner's machinery.

push (or adopt a run already on Kaggle) -> wait -> harvest -> score vs M01 ->
append its row to EXPERIMENTS.md. Restart-safe like run_queue.py.

  python tools/run_one.py m06 INPUT_25D=True --model "RadImageNet R50, 2.5D ..." \
      --labels opus45_v1 --change "input -> 2.5D (neighbour slices as RGB)"
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_queue as q  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("sets", nargs="*", help="NAME=VALUE overrides for train_armA.py")
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--change", required=True)
    a = ap.parse_args()

    q.META[a.name] = (a.model, a.labels, a.change)
    done, written = {}, q.rows_in_md()
    if a.name in written:
        q.log("{0} already has a row in EXPERIMENTS.md; nothing to do".format(a.name))
        return
    base = q.harvest("m01")
    if not base["ok"]:
        q.log("M01 baseline could not be harvested: {0}".format(base["reason"]))
    done["m01"] = base
    written.add("m01")
    q.run_jobs([(a.name, dict(s.split("=", 1) for s in a.sets))], done, written)
    q.log("{0} DONE".format(a.name))


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes   # keep the machine from idle-sleeping while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    t = time.time()
    main()
    q.log("elapsed {0:.0f} min".format((time.time() - t) / 60))
