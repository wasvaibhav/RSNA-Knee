"""Run a batch of pre-registered experiments across the team's Kaggle accounts.

The plan is a JSON list of {name, sets, model, labels, change}. Jobs are handed
to tools/run_queue.run_jobs, which fills each account's 2 GPU slots in ACCOUNTS
order and adopts runs already on Kaggle (restart-safe); rows land in
EXPERIMENTS.md with the account that ran them.

  python tools/run_batch.py plans/batch1.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_queue as q  # noqa: E402


def main():
    plan = json.load(open(sys.argv[1], encoding="utf-8"))
    for j in plan:
        q.META[j["name"]] = (j["model"], j["labels"], j["change"])
    done, written = {}, q.rows_in_md()
    done["m01"] = q.harvest("m01")
    written.add("m01")
    jobs = [(j["name"], j.get("sets", {})) for j in plan if j["name"] not in written]
    q.log("batch: {0} (already written: {1})".format(
        [n for n, _ in jobs], sorted(j["name"] for j in plan if j["name"] in written)))
    q.run_jobs(jobs, done, written)
    q.log("BATCH DONE")


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes   # keep the machine from idle-sleeping while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    t = time.time()
    main()
    q.log("elapsed {0:.0f} min".format((time.time() - t) / 60))
