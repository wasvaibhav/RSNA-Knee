"""Run the pre-registered fast feature-cache jobs on the team's accounts.

Each job is pushed to a fixed account (restart-safe: a run already on Kaggle is
adopted or harvested, never pushed twice), polled by this script, harvested
(CSVs, summary and log only -- the large feature files stay on Kaggle), scored
on gold as a 5-fold rank-average, and written to EXPERIMENTS.md with its delta
vs M01 and vs TA (the fine-tuned RadImageNet teacher on the identical split).

  python tools/run_fast.py plans/fast1.json
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_queue as q  # noqa: E402
from poll import kaggle, status  # noqa: E402
from push_fast_kernel import push  # noqa: E402
from score_gold import score  # noqa: E402

RUNS = q.RUNS


def slug(name):
    return "rsna-knee-{0}".format(name)


def harvest(name, account):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    for attempt in range(10):
        out = kaggle("kernels", "output", "{0}/{1}".format(account, slug(name)), "-p", d,
                     "-o", "--file-pattern", r"\.(csv|log|json)$", timeout=900, account=account)
        golds = sorted(glob.glob(os.path.join(d, "{0}_gold_fold*.csv".format(name))))
        if len(golds) == 5 and os.path.exists(os.path.join(d, "{0}_summary.json".format(name))):
            return golds
        q.log("{0}: download attempt {1} incomplete: {2}".format(
            name, attempt + 1, " ".join(out.split())[-160:]))
        time.sleep(60)
    return None


def log_tail(name):
    for lf in glob.glob(os.path.join(RUNS, name, "*.log")):
        try:
            t = "".join(e.get("data", "") for e in json.load(open(lf, encoding="utf-8")))
            lines = [x for x in t.splitlines() if x.strip() and "Warning" not in x
                     and "NbConvert" not in x and "re.sub" not in x]
            return " / ".join(lines[-3:])
        except Exception as exc:
            return "log unreadable: {0}".format(exc)
    return "no log"


def main():
    plan = json.load(open(sys.argv[1], encoding="utf-8"))
    written = q.rows_in_md()
    m01 = [os.path.join(RUNS, "m01", "m01_gold_fold0.csv")]
    ta = sorted(glob.glob(os.path.join(RUNS, "ta[0-4]", "ta*_gold_fold*.csv")))
    assert os.path.exists(m01[0]) and len(ta) == 5, "M01/TA gold files missing locally"

    live = {}
    for j in plan:
        if j["name"] in written:
            continue
        st = status(slug(j["name"]), j["account"])[0]
        if st in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL"):
            q.log("adopting {0} on {1} ({2})".format(j["name"], j["account"], st))
        else:
            ok = False
            for _ in range(q.PUSH_RETRY_MIN):
                ok = push(j["name"], j.get("sets", {}), j["account"], j.get("cache", "256"))[0]
                if ok:
                    break
                time.sleep(60)
            q.log("pushed {0} on {1}".format(j["name"], j["account"]) if ok else
                  "{0}: push FAILED".format(j["name"]))
            if not ok:
                continue
        live[j["name"]] = j

    while live:
        time.sleep(60)
        for name, j in list(live.items()):
            st = status(slug(name), j["account"])[0]
            if st not in ("COMPLETE", "ERROR", "CANCEL"):
                continue
            del live[name]
            golds = harvest(name, j["account"])
            tag = name.upper()
            if st != "COMPLETE" or not golds:
                q.md_row([tag, j["model"], j["labels"], j["change"], "FAILED", "", "", "",
                          "kernel `{0}` on {1}: {2}; {3}".format(
                              slug(name), j["account"], st, log_tail(name).replace("|", "/"))])
                q.log("{0} FAILED ({1})".format(tag, st))
                continue
            s = score(golds, m01)
            s_ta = score(golds, ta)
            summ = json.load(open(os.path.join(RUNS, name, "{0}_summary.json".format(name))))
            notes = ("5 folds x {0} seeds, rank-avg; vs TA (fine-tuned, same split) {1}; "
                     "per-fold gold {2}; account {3}").format(
                len(j.get("seeds", [0, 1, 2])), q.fmt_delta(s_ta),
                ", ".join("{0:.4f}".format(v) for v in summ.get("folds", [])), j["account"])
            q.md_row([tag, j["model"], j["labels"], j["change"], "{0:.4f}".format(s["macro"]),
                      "{0:.3f}–{1:.3f}".format(s["ci_lo"], s["ci_hi"]), q.fmt_delta(s), "", notes])
            json.dump({"vs_m01": s, "vs_ta": s_ta}, open(os.path.join(RUNS, name, "score.json"), "w"),
                      indent=2, default=float)
            q.log("{0}: gold {1:.4f} vs M01 {2}; vs TA {3}".format(
                tag, s["macro"], q.fmt_delta(s), q.fmt_delta(s_ta)))
    q.log("FAST BATCH DONE")


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes   # keep the machine from idle-sleeping while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    main()
