"""Run the pre-registered experiment queue on Kaggle unattended.

  cache ready -> GPU smoke test
  stage 1: M01..M04 + teacher folds TA0..4 (RadImageNet) and TB0..4 (ImageNet)
  ensembles: E01, TA, TB, TAB (scored on gold, no new training)
  stage 2: build pseudo labels (tools/make_pseudo.py) -> new dataset version
           -> students S1 (pl_a) and S2 (pl_b)

At most 2 GPU sessions at once. For each finished run: download outputs to
runs/<name>/, parse the kernel log, score the held-out gold predictions
(tools/score_gold.py) and append a row to EXPERIMENTS.md. A failed run gets a
FAILED row with the reason, never a number. Restart-safe: runs already on Kaggle
are adopted or harvested, never pushed twice, and rows already in
EXPERIMENTS.md are not written again.

  python tools/run_queue.py        # progress in runs/queue.log
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poll import ACCOUNTS, kaggle, status  # noqa: E402
from push_train_kernel import USER, push  # noqa: E402
from score_gold import score  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")
MD = os.path.join(HERE, "EXPERIMENTS.md")
LABELS_DS = "{0}/rsna-knee-exp-labels".format(USER)
CACHE = ["rsna-knee-cache-shard-{0}".format(i) for i in range(4)]
MAX_GPU = 2          # Kaggle rejects (does not queue) a 3rd batch GPU session
PUSH_RETRY_MIN = 600  # keep retrying a rejected push (busy GPU slot) for 10 h
RAD = "RadImageNet R50, 224px, 8 slices/slot, 8 ep"
IMNET = "ImageNet R50, 224px, 8 slices/slot, 8 ep"
IMNET_SETS = {"ENCODER": '"imagenet"', "MODEL_SEED": "777"}

# name, --set overrides, model, labels, change vs M01  (pre-registered in EXPERIMENTS.md)
# M05 (epochs) was dropped before it ever ran: the user narrowed the work to labels.
STAGE1 = [
    ("m01", {}, RAD, "opus45_v1", "baseline"),
    ("m02", {"LABELS_FILE": '"blend5.csv"'}, RAD, "BLEND5", "labels -> BLEND5"),
    ("m03", IMNET_SETS, IMNET, "opus45_v1", "encoder -> ImageNet (seed 777)"),
    ("m04", {"TRAIN_SLICES": "12"}, "RadImageNet R50, 224px, 12 slices/slot, 8 ep",
     "opus45_v1", "slices 8 -> 12"),
]
# teacher folds: 5-fold over the 4,349 non-gold studies -> out-of-fold predictions
# for every one of them. Individual folds get no row; their ensembles do.
TEACHERS = ([("ta{0}".format(k), {"N_FOLDS": "5", "FOLDS": "[{0}]".format(k)},
              RAD, "opus45_v1", "teacher A fold {0}".format(k)) for k in range(5)] +
            [("tb{0}".format(k), dict(IMNET_SETS, N_FOLDS="5", FOLDS="[{0}]".format(k)),
              IMNET, "opus45_v1", "teacher B fold {0}".format(k)) for k in range(5)])
STUDENTS = [
    ("s1", {"LABELS_FILE": '"pl_a.csv"'}, RAD, "pl_a (silent cells 50/50 LLM+teacher)",
     "labels -> pseudo pl_a"),
    ("s2", {"LABELS_FILE": '"pl_b.csv"'}, RAD, "pl_b (all cells 0.7 LLM + 0.3 teacher)",
     "labels -> pseudo pl_b"),
]
TA = ["ta{0}".format(k) for k in range(5)]
TB = ["tb{0}".format(k) for k in range(5)]
ENSEMBLES = [
    ("e01", ["m01", "m02", "m03"], "rank-avg of M01+M02+M03", "mixed", "ensemble, no new training"),
    ("ta", TA, "teacher A: 5 fold models, rank-avg", "opus45_v1", "5-fold ensemble (RadImageNet)"),
    ("tb", TB, "teacher B: 5 fold models, rank-avg", "opus45_v1", "5-fold ensemble (ImageNet)"),
    ("tab", TA + TB, "teachers A+B: 10 models, rank-avg", "opus45_v1", "the pseudo-label teacher"),
]
META = {n: (m, lab, ch) for n, _, m, lab, ch in STAGE1 + STUDENTS}


def log(m):
    print("{0}  {1}".format(time.strftime("%Y-%m-%d %H:%M:%S"), m), flush=True)


def slug(name):
    return "rsna-knee-exp-{0}".format(name)


def wait(slugs):
    """Block until every slug is terminal; return {slug: state}."""
    st = {}
    while True:
        for s in slugs:
            st[s] = status(s)[0]
        if all(v in ("COMPLETE", "ERROR", "CANCEL") for v in st.values()):
            return st
        time.sleep(60)


def harvest(name, account=USER):
    """Download outputs (as the account that ran it) and parse the log."""
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    logf = os.path.join(d, "{0}.log".format(slug(name)))

    def have():
        g = glob.glob(os.path.join(d, "{0}_gold_fold*.csv".format(name)))
        return g and os.path.getsize(g[0]) > 0 and os.path.isfile(logf) and os.path.getsize(logf) > 0

    # Only the small CSVs + log are needed to score; the checkpoint stays on Kaggle.
    # A network drop once hung a full download for 2 h and left a 0-byte file,
    # so each attempt is time-boxed and retried until the files are really here.
    for attempt in range(10):
        out = kaggle("kernels", "output", "{0}/{1}".format(account, slug(name)),
                     "-p", d, "-o", "--file-pattern", r"\.(csv|log)$", timeout=900,
                     account=account)
        if have():
            break
        log("{0}: download attempt {1} incomplete: {2}".format(
            name, attempt + 1, " ".join(out.split())[-200:]))
        time.sleep(60)
    text, secs = "", 0.0
    for lf in glob.glob(os.path.join(d, "*.log")):
        try:
            for e in json.load(open(lf, encoding="utf-8")):
                text += e.get("data", "")
                secs = max(secs, float(e.get("time", 0)))
        except Exception as exc:
            text += "\n<log unreadable: {0}>".format(exc)
    gold_csv = glob.glob(os.path.join(d, "{0}_gold_fold*.csv".format(name)))
    oof_csv = glob.glob(os.path.join(d, "{0}_oof_fold*.csv".format(name)))
    r = {"dir": d, "secs": secs, "account": account,
         "gold_csv": gold_csv[0] if gold_csv else None,
         "oof_csv": oof_csv[0] if oof_csv else None,
         "gold_by_ep": re.findall(r"\[gold n=58\] macro ([0-9.]+)", text),
         "proxy_by_ep": re.findall(r"val macro AUC ([0-9.na]+)", text),
         "gpus": (re.findall(r"DataParallel over (\d+) GPUs", text) or ["1"])[0],
         "corpus": (re.findall(r"corpus: (\d+) studies total", text) or ["?"])[0]}
    if "Traceback" in text or "FAILED" in text:
        tb = text[text.rfind("Traceback"):] if "Traceback" in text else text[-600:]
        r["reason"] = " ".join(tb.split())[-300:]
    elif not r["gold_csv"]:
        r["reason"] = "no gold predictions in kernel output (download may have failed)"
    elif r["corpus"] != "4407":
        r["reason"] = "corpus has {0} studies, expected 4407".format(r["corpus"])
    r["ok"] = "reason" not in r
    return r


def md_row(cells):
    with open(MD, "a", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(str(c) for c in cells) + " |\n")


def rows_in_md():
    """Tags of result rows already in EXPERIMENTS.md (9-column rows only)."""
    tags = set()
    for line in open(MD, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("| ") and len(cells) == 9:
            tags.add(cells[0].lower())
    return tags


def fmt_delta(s):
    if "delta" not in s:
        return "—"
    return "{0:+.4f} (CI {1:+.4f} to {2:+.4f}, {3})".format(
        s["delta"], s["d_lo"], s["d_hi"], "measurable" if s["measurable"] else "not measurable")


def write_row(name, h, base_csv):
    model, labels, change = META[name]
    tag = name.upper()
    if not h["ok"]:
        md_row([tag, model, labels, change, "FAILED", "", "", "",
                "kernel `{0}`: {1}".format(slug(name), h["reason"].replace("|", "/"))])
        return
    s = score([h["gold_csv"]], [base_csv] if base_csv and name != "m01" else [])
    notes = "gold by epoch (not used to select): {0}; proxy-val final {1}; {2:.0f} min on {3} GPU(s); account {4}".format(
        ", ".join(h["gold_by_ep"]), (h["proxy_by_ep"] or ["?"])[-1], h["secs"] / 60, h["gpus"],
        h.get("account", USER))
    md_row([tag, model, labels, change, "{0:.4f}".format(s["macro"]),
            "{0:.3f}–{1:.3f}".format(s["ci_lo"], s["ci_hi"]), fmt_delta(s), "", notes])
    with open(os.path.join(h["dir"], "score.json"), "w") as fh:
        json.dump(s, fh, indent=2, default=float)
    log("{0}: gold {1:.4f} {2}".format(tag, s["macro"], fmt_delta(s)))


OWNER = {}   # experiment name -> Kaggle account that runs it


def find_existing(name):
    """(account, state) of a run already on Kaggle under any team account."""
    for acc in ACCOUNTS:
        st = status(slug(name), acc)[0]
        if st != "UNKNOWN":
            return acc, st
    return None, "UNKNOWN"


def run_jobs(jobs, done, written):
    """Push/adopt/harvest jobs, <= MAX_GPU running PER ACCOUNT; write rows as they land."""
    pending = list(jobs)
    running, retries = [], {}
    while pending or running:
        while pending:
            free = [a for a in ACCOUNTS
                    if sum(OWNER.get(n) == a for n in running) < MAX_GPU]
            if not free:
                break
            name, sets = pending[0][0], pending[0][1]
            # restart-safe: a run already on Kaggle is adopted, never pushed twice
            acc0, already = find_existing(name)
            if already in ("RUNNING", "QUEUED"):
                log("adopting {0} ({1}) on {2}".format(name, already, acc0))
                OWNER[name] = acc0
                running.append(name)
                pending.pop(0)
                continue
            if already in ("COMPLETE", "ERROR", "CANCEL"):
                log("{0} already finished on {1} ({2}), harvesting".format(name, acc0, already))
                OWNER[name] = acc0
                done[name] = harvest(name, acc0)
                pending.pop(0)
                continue
            ok = False
            for acc in free:
                ok, _ = push(name, sets, smoke=False, account=acc)
                if ok:
                    OWNER[name] = acc
                    break
            if ok:
                log("pushed {0} on {1} {2}".format(name, OWNER[name], sets))
                running.append(name)
                pending.pop(0)
            else:
                # usually "max 2 GPU sessions": a slot is busy (e.g. the user's own
                # notebook). Keep retrying each minute for up to PUSH_RETRY_MIN.
                retries[name] = retries.get(name, 0) + 1
                if retries[name] % 15 == 1:
                    log("{0}: push rejected (attempt {1}), retrying".format(name, retries[name]))
                if retries[name] > PUSH_RETRY_MIN:
                    log("{0}: push rejected for {1} min, giving up".format(name, PUSH_RETRY_MIN))
                    done[name] = {"ok": False,
                                  "reason": "push rejected for {0} min".format(PUSH_RETRY_MIN)}
                    pending.pop(0)
                break
        if running:
            time.sleep(60)
        for name in list(running):
            s = status(slug(name), OWNER[name])[0]
            if s in ("COMPLETE", "ERROR", "CANCEL"):
                running.remove(name)
                done[name] = harvest(name, OWNER[name])
                log("{0} finished: {1} {2}".format(name, s, done[name].get("reason", "ok")))
        # rows need M01 as the paired baseline, so they are written once it is in
        base = done.get("m01")
        if base is not None:
            base_csv = base.get("gold_csv") if base.get("ok") else None
            for name in [n for n in done if n in META and n not in written]:
                write_row(name, done[name], base_csv)
                written.add(name)


def ensemble_rows(done, written):
    base = done.get("m01", {})
    for name, members, model, lab, ch in ENSEMBLES:
        if name in written:
            continue
        csvs = [done[m]["gold_csv"] for m in members if done.get(m, {}).get("ok")]
        if len(csvs) != len(members) or not base.get("ok"):
            md_row([name.upper(), model, lab, ch, "SKIPPED", "", "", "",
                    "a member run (or M01) failed"])
        else:
            s = score(csvs, [base["gold_csv"]])
            md_row([name.upper(), model, lab, ch, "{0:.4f}".format(s["macro"]),
                    "{0:.3f}–{1:.3f}".format(s["ci_lo"], s["ci_hi"]), fmt_delta(s), "",
                    "members: " + ", ".join(m.upper() for m in members)])
            log("{0}: gold {1:.4f} {2}".format(name.upper(), s["macro"], fmt_delta(s)))
        written.add(name)


def publish_pseudo():
    """make_pseudo.py -> new version of the labels dataset; True once Kaggle serves it."""
    r = subprocess.run([sys.executable, os.path.join(HERE, "tools", "make_pseudo.py"), RUNS],
                       capture_output=True, text=True)
    log("make_pseudo: " + (r.stdout + r.stderr).strip().replace("\n", " | "))
    if r.returncode != 0:
        return False
    log("dataset version: " + " ".join(kaggle(
        "datasets", "version", "-p", os.path.join(HERE, "exp_labels_ds"),
        "-m", "round-1 pseudo labels pl_a pl_b", "-q", timeout=900).split())[-200:])
    for _ in range(60):
        time.sleep(60)
        st = kaggle("datasets", "status", LABELS_DS, timeout=120)
        files = kaggle("datasets", "files", LABELS_DS, timeout=120)
        if "ready" in st.lower() and "pl_a.csv" in files and "pl_b.csv" in files:
            log("labels dataset version ready with pl_a.csv + pl_b.csv")
            return True
    log("labels dataset version never became ready")
    return False


def main():
    os.makedirs(RUNS, exist_ok=True)
    if os.name == "nt":
        # block idle sleep while this process lives (ES_CONTINUOUS|ES_SYSTEM_REQUIRED);
        # released automatically on exit, no power settings are changed
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    log("waiting for cache shards")
    st = wait(CACHE)
    if any(v != "COMPLETE" for v in st.values()):
        log("cache failed: {0}".format(st))
        md_row(["—", "cache build", "", "", "FAILED", "", "", "", str(st)])
        return

    log("GPU smoke test")
    st0 = status(slug("smoke"))[0]
    if st0 in ("RUNNING", "QUEUED", "COMPLETE"):
        log("smoke already on Kaggle ({0}), adopting it".format(st0))
    else:
        for _ in range(PUSH_RETRY_MIN):
            if push("smoke", {"EPOCHS": "1"}, smoke=True)[0]:
                break
            time.sleep(60)
        else:
            log("smoke push rejected for {0} min".format(PUSH_RETRY_MIN))
            return
    wait([slug("smoke")])
    h = harvest("smoke")
    if not h["ok"]:
        log("SMOKE FAILED: {0}".format(h["reason"]))
        md_row(["SMOKE", "GPU smoke test", "", "", "FAILED", "", "", "",
                h["reason"].replace("|", "/") + " — queue stopped, nothing else launched"])
        return
    log("smoke ok: corpus {0}, gpus {1}".format(h["corpus"], h["gpus"]))

    done, written = {}, rows_in_md()
    log("rows already in EXPERIMENTS.md: {0}".format(sorted(written)))
    run_jobs(STAGE1 + TEACHERS, done, written)
    ensemble_rows(done, written)

    if not all(done.get(n, {}).get("ok") for n in TA + TB):
        log("a teacher fold failed -> no pseudo labels, students skipped")
        for n, _, m, lab, ch in STUDENTS:
            if n not in written:
                md_row([n.upper(), m, lab, ch, "SKIPPED", "", "", "", "a teacher fold failed"])
        return
    if not publish_pseudo():
        for n, _, m, lab, ch in STUDENTS:
            if n not in written:
                md_row([n.upper(), m, lab, ch, "SKIPPED", "", "", "",
                        "pseudo-label dataset could not be published"])
        return
    run_jobs(STUDENTS, done, written)
    log("QUEUE FINISHED")


if __name__ == "__main__":
    main()
