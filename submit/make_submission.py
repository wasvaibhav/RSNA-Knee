"""Build and push a STANDALONE submission notebook: rank-average of our own members.

Geometry, resampler and model are spliced verbatim from cache/build_cache.py and
train/train_armA.py by make_blend_cell.py's extractors -- one definition of each,
the one the members were trained against.

Members are checkpoints written by our training kernels (rsna-knee-exp-<name>),
attached as kernel sources. Each member is normalised the way it was trained
(RadImageNet -> [-1, 1], ImageNet -> mean/std) and members are rank-averaged per
column, exactly how their gold scores were measured (tools/score_gold.py).

Self-check: when the visible test set is tiny (the non-submission run), the same
inference path is also run on the 58 gold TRAIN studies and compared with the
predictions each training kernel saved for them. A train/test preprocessing skew
shows up there as a gap, before any submission is spent.

  python submit/make_submission.py --name sub-tab --members ta0..ta4 tb0..tb4 --cpu   # validate
  python submit/make_submission.py --name sub-tab --members ...                       # GPU version
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
from poll import kaggle  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "mbc", os.path.join(HERE, "submit", "make_blend_cell.py"))
mbc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mbc)

USER = "vaibhavsinghkaira"
COMP = "rsna-knee-abnormality-detection"
BUILD = os.path.join(HERE, "submit", "_push")
# member name -> encoder spec it was trained with. Checkpoints older than the
# "encoder" key rely on this table; newer ones are cross-checked against it.
ENCODERS = dict({"tb{0}".format(k): "imagenet" for k in range(5)},
                m03="imagenet",
                m07="timm:convnext_tiny.fb_in22k_ft_in1k",
                m08="timm:vit_small_patch14_dinov2.lvd142m",
                m09="timm:efficientnet_b3.ra2_in1k")
TWO_FIVE_D = {"m06"}                                     # trained with INPUT_25D=True
CKPT_DATASET = "{0}/rsna-knee-team-ckpts".format("vaibhavsinghkaira")

HEADER = '''# ===================================================================
# RSNA Knee -- standalone submission: rank-average of our trained members.
# Geometry + model are spliced verbatim from the training code.
# ===================================================================
import os, re, sys, time, traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from concurrent.futures import ThreadPoolExecutor
import pydicom
from pydicom.pixel_data_handlers.util import apply_modality_lut

# checkpoint file -> [encoder spec, 2.5D input?] exactly as the member was trained
MEMBERS = __MEMBERS__
# fast-model runs (train/fast_model.py): frozen RadImageNet features -> heads.
# Each fold is one member = mean of its seed heads, as in their gold scoring.
HEADS = __HEADS__
_T0 = time.time()
def _bl_log(m):
    print("[sub {0:7.1f}s] {1}".format(time.time() - _T0, m), flush=True)
'''

DRIVER = '''

# ---------------------------------------------------------------- inference
N_SLOT = len(SLOTS)
SKIP_DIRS = {"train_series", "test_series", "train_images", "test_images",
             "competitions", "train", "test"}

def find_comp():
    for c in ["/kaggle/input/competitions/rsna-knee-abnormality-detection",
              "/kaggle/input/rsna-knee-abnormality-detection"]:
        if os.path.isdir(c):
            return c
    raise RuntimeError("competition root not found")

def find_files(names):
    # prune the competition tree: walking 24k DICOM dirs once cost 251 s
    hits = {}
    for dirpath, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            if f in names:
                hits[f] = os.path.join(dirpath, f)
    return hits

def norm(x, spec):
    if spec == "rad":
        return x.div_(127.5).sub_(1.0)
    return x.div_(255.0).sub_(0.449).div_(0.226)

def build_study(root, st, rows):
    # same slot selection as the cache: deepest series wins each slot
    vol = np.zeros((N_SLOT, N_SLICE, SIZE, SIZE), np.uint8)
    pres = np.zeros(N_SLOT, np.float32)
    depth = {}
    for sid in rows["SeriesInstanceUID"]:
        d = os.path.join(root, st, str(sid))
        try:
            depth[sid] = sum(1 for e in os.scandir(d) if e.name.endswith(".dcm"))
        except Exception:
            depth[sid] = 0
    for si, (plane, fluid) in enumerate(SLOTS):
        cand = rows[(rows["Anatomical_Plane"] == plane) & (rows["Fluid_Sensitive"] == fluid)]
        if not len(cand):
            continue
        sid = max(cand["SeriesInstanceUID"], key=lambda s: depth.get(s, 0))
        if depth.get(sid, 0) == 0:
            continue
        try:
            v = build_slot(os.path.join(root, st, str(sid)), plane)
        except Exception:
            v = None
        if v is not None:
            vol[si] = v
            pres[si] = 1.0
    return vol, pres

def to_batch(vol, spec, is25d):
    # deterministic centre crop + evenly spaced slices == the training val path;
    # 2.5D members get each slice with its two cache neighbours as channels
    sel = np.linspace(0, N_SLICE - 1, TRAIN_SLICES).round().astype(int)
    if is25d:
        nb = np.clip(np.stack([sel - 1, sel, sel + 1], axis=1), 0, N_SLICE - 1)
        v = vol[:, nb]
    else:
        v = vol[:, sel]
    o = (SIZE - IMG) // 2
    v = v[..., o:o + IMG, o:o + IMG]
    return norm(torch.from_numpy(np.ascontiguousarray(v)).float(), spec).unsqueeze(0)

def batch_key(f):
    spec, is25d = MEMBERS[f]
    return ("rad" if spec == "rad" else "imagenet", is25d)

def load_members(dev):
    global _ENC
    paths = find_files(set(MEMBERS))
    missing = sorted(set(MEMBERS) - set(paths))
    if missing:
        raise RuntimeError("missing checkpoints: {0}".format(missing))
    models = {}
    for f in sorted(MEMBERS):
        sd = torch.load(paths[f], map_location="cpu", weights_only=False)
        spec, is25d = MEMBERS[f]
        if sd.get("encoder", spec) != spec or bool(sd.get("input_25d", False)) != is25d:
            raise RuntimeError("{0}: checkpoint says encoder={1} 2.5D={2}, table says {3}/{4}".format(
                f, sd.get("encoder"), sd.get("input_25d"), spec, is25d))
        _ENC = spec
        if sd.get("img") != IMG or sd.get("slices") != TRAIN_SLICES:
            raise RuntimeError("{0} trained at img={1} slices={2}, inference uses {3}/{4}".format(
                f, sd.get("img"), sd.get("slices"), IMG, TRAIN_SLICES))
        m = Net()
        m.load_state_dict(sd["model"], strict=True)
        models[f] = m.to(dev).eval()
    _bl_log("loaded {0} members".format(len(models)))
    return models

def load_heads(dev):
    """-> (frozen RadImageNet encoder, {"<run>_fold<k>": [seed heads]}) or (None, {})."""
    if not HEADS:
        return None, {}
    want = {"ResNet50.pt"} | {"{0}_head_fold{1}_seed{2}.pt".format(h, k, s)
                              for h, c in HEADS.items() for k in range(c["folds"])
                              for s in c["seeds"]}
    paths = find_files(want)
    missing = sorted(want - set(paths))
    if missing:
        raise RuntimeError("missing head files: {0}".format(missing))
    enc = RadEncoder()
    sd = torch.load(paths["ResNet50.pt"], map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    enc.load_state_dict(sd, strict=True)
    if sum(q.numel() for q in enc.parameters()) != 23508032:
        raise RuntimeError("frozen RadImageNet encoder has the wrong parameter count")
    heads = {}
    for h, c in HEADS.items():
        for k in range(c["folds"]):
            ms = []
            for s in c["seeds"]:
                ck = torch.load(paths["{0}_head_fold{1}_seed{2}.pt".format(h, k, s)],
                                map_location="cpu", weights_only=False)
                if ck["encoder"] != "rad" or ck["img"] != IMG:
                    raise RuntimeError("{0} fold {1}: head trained on {2}@{3}, inference is rad@{4}".format(
                        h, k, ck["encoder"], ck["img"], IMG))
                m = Head(ck["dim"], hid=ck["hid"])
                m.load_state_dict(ck["head"], strict=True)
                ms.append(m.to(dev).eval())
            heads["{0}_fold{1}".format(h, k)] = ms
    _bl_log("loaded {0} head members ({1} heads)".format(
        len(heads), sum(len(v) for v in heads.values())))
    return enc.to(dev).eval(), heads

def head_features(enc, vol, pres, dev):
    """Frozen-encoder features exactly as train/fast_model.py extracted them:
    all 16 slices of each present slot, centre crop IMG, [-1, 1], fp16-stored."""
    o = (SIZE - IMG) // 2
    f = torch.zeros(1, N_SLOT, N_SLICE, 2048, device=dev)
    idx = np.where(pres > 0)[0]
    x = torch.from_numpy(np.ascontiguousarray(vol[idx][:, :, o:o + IMG, o:o + IMG])).to(dev)
    x = (x.float().reshape(-1, 1, IMG, IMG).expand(-1, 3, -1, -1) - 127.5) / 127.5
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
        e = enc(x).float().half().float()           # stored as fp16 in training
    f[0, torch.from_numpy(idx).to(dev)] = e.reshape(len(idx), N_SLICE, -1)
    return f

def predict(models, dev, root, ser, uids, enc=None, heads=None):
    heads = heads or {}
    by_study = {st: g for st, g in ser.groupby("StudyInstanceUID")}
    P = {f: np.full((len(uids), N_LAB), np.nan) for f in list(models) + list(heads)}
    ok = np.zeros(len(uids), bool)
    t_dec = t_fwd = 0.0
    for i, st in enumerate(uids):
        g = by_study.get(st)
        if g is None:
            continue
        try:
            t = time.time()
            vol, pres = build_study(root, st, g)
            t_dec += time.time() - t
            if pres.sum() == 0:
                continue
            t = time.time()
            pt = torch.from_numpy(pres).unsqueeze(0).to(dev)
            xs = {batch_key(f): to_batch(vol, MEMBERS[f][0], MEMBERS[f][1]).to(dev)
                  for f in models}
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                for f, m in models.items():
                    P[f][i] = torch.sigmoid(m(xs[batch_key(f)], pt))[0].float().cpu().numpy()
            if heads:
                feats = head_features(enc, vol, pres, dev)
                with torch.no_grad():                 # heads were trained in fp32
                    for h, ms in heads.items():
                        P[h][i] = np.mean([torch.sigmoid(m(feats, pt))[0].cpu().numpy()
                                           for m in ms], 0)
            t_fwd += time.time() - t
            ok[i] = True
        except Exception:
            _bl_log("study {0} failed:\\n{1}".format(st, traceback.format_exc()))
        if (i + 1) % 100 == 0:
            _bl_log("{0}/{1} studies".format(i + 1, len(uids)))
    n = max(int(ok.sum()), 1)
    _bl_log("predicted {0}/{1}; per study decode {2:.2f}s forward {3:.2f}s".format(
        int(ok.sum()), len(uids), t_dec / n, t_fwd / n))
    return P, ok

def rank_mix(P, ok):
    # rank-average per column over members, ranked within the predicted studies;
    # a study we could not read gets the neutral middle rank
    out = np.full((len(ok), N_LAB), 0.5)
    if ok.any():
        acc = np.zeros((int(ok.sum()), N_LAB))
        for f in P:
            acc += pd.DataFrame(P[f][ok]).rank(pct=True).to_numpy()
        out[ok] = acc / len(P)
    return out

def series_table(comp, name):
    ser = pd.read_csv(os.path.join(comp, name),
                      dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
    if "Fluid_Sensitive" not in ser.columns:
        # measured identical to Fat_Suppression on every train and test row
        ser["Fluid_Sensitive"] = ser["Fat_Suppression"]
    # Same (unstable) sort as cache/build_cache.py. It reorders series inside 2,373
    # of 4,407 studies, and "deepest series wins" breaks depth ties by that order.
    # Without it, tied slots picked a different (valid) series than training did:
    # ranks matched, but single studies moved by up to 0.48.
    return ser.sort_values("StudyInstanceUID")

def auc(y, s):
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)

def gold_csv_name(f):
    # "ta0_fold0.pt" -> "ta0_gold_fold0.csv"; head member "fx1_fold0" -> "fx1_gold_fold0.csv"
    return f.replace("_fold", "_gold_fold").replace(".pt", "") + ".csv"

def verify_on_gold(models, dev, comp, enc=None, heads=None):
    """Run THIS inference path on the 58 gold train studies and compare with what
    each training kernel saved for them. A gap here = train/test skew."""
    tr = pd.read_csv(os.path.join(comp, "train.csv"), dtype={"StudyInstanceUID": str})
    g = tr.dropna(subset=[LABELS[0]])
    uids = g["StudyInstanceUID"].tolist()
    P, ok = predict(models, dev, os.path.join(comp, "train_series"),
                    series_table(comp, "train_series.csv"), uids, enc, heads)
    Y = g[LABELS].to_numpy(float)
    mix = rank_mix(P, ok)
    _bl_log("GOLD via inference path: ensemble macro AUC {0:.4f} on {1} studies".format(
        np.nanmean([auc(Y[:, j], mix[:, j]) for j in range(N_LAB)]), int(ok.sum())))
    saved = find_files({gold_csv_name(f) for f in P})
    worst = 0.0
    for f in P:
        sf = gold_csv_name(f)
        if sf not in saved:
            _bl_log("  {0}: no saved gold csv to compare".format(f))
            continue
        s = pd.read_csv(saved[sf], dtype={"STUDY_UID": str}).set_index("STUDY_UID").reindex(uids)
        diff = np.abs(s[LABELS].to_numpy() - P[f])
        d = float(np.nanmax(diff))
        a_new = np.nanmean([auc(Y[:, j], P[f][:, j]) for j in range(N_LAB)])
        a_old = np.nanmean([auc(Y[:, j], s[LABELS].to_numpy()[:, j]) for j in range(N_LAB)])
        _bl_log("  {0}: max |prob diff| {1:.4f}, mean {2:.4f}, studies >0.05: {3}; "
                "gold AUC train-time {4:.4f} vs now {5:.4f}".format(
                    f, d, float(np.nanmean(diff)), int((np.nanmax(diff, axis=1) > 0.05).sum()),
                    a_old, a_new))
        worst = max(worst, d)
    _bl_log("GOLD CHECK worst max|diff| = {0:.4f} ({1})".format(
        worst, "OK" if worst < 0.05 else "SKEW -- investigate before submitting"))

def main():
    comp = find_comp()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _bl_log("device {0}; resize backend {1}".format(
        dev, "cv2" if "cv2" in sys.modules else "PIL"))
    test = pd.read_csv(os.path.join(comp, "test.csv"), dtype={"StudyInstanceUID": str})
    uids = list(dict.fromkeys(test["StudyInstanceUID"].tolist()))
    ss = os.path.join(comp, "sample_submission.csv")
    cols = pd.read_csv(ss, nrows=1).columns.tolist()[1:] if os.path.exists(ss) else LABELS
    if sorted(cols) != sorted(LABELS):
        raise RuntimeError("submission columns {0} != model labels".format(cols))
    models = load_members(dev)
    enc, heads = load_heads(dev)
    P, ok = predict(models, dev, os.path.join(comp, "test_series"),
                    series_table(comp, "test_series.csv"), uids, enc, heads)
    mix = rank_mix(P, ok)
    if not np.isfinite(mix).all() or not ok.any():
        raise RuntimeError("no usable predictions -- refusing to write a submission")
    sub = pd.DataFrame(mix, columns=LABELS)[cols]
    sub.insert(0, "StudyInstanceUID", uids)
    sub.to_csv("/kaggle/working/submission.csv", index=False)
    _bl_log("wrote submission.csv: {0} rows, {1} predicted, {2} neutral".format(
        len(sub), int(ok.sum()), int((~ok).sum())))
    if len(uids) <= 10:          # the visible example set, never the hidden run
        verify_on_gold(models, dev, comp, enc, heads)

main()
'''


SHIM = """

_ENC = "rad"     # set per member by load_members() before Net() is built

def load_encoder():
    # inference-only: weights arrive from the checkpoint, never from disk or network
    if _ENC.startswith("timm:"):
        return TimmEncoder(_ENC[5:], pretrained=False)
    return RadEncoder()
"""


FAST_SRC = os.path.join(HERE, "train", "fast_model.py")


def head_source():
    """Head + its attention, spliced from train/fast_model.py. Its Attn differs from
    train_armA's (hidden 128 vs 256), so it is renamed HAttn to avoid shadowing it."""
    src = mbc.extract(FAST_SRC, ["HEAD_HID", "Attn", "Head"])
    if src.count("class Attn(") != 1 or src.count("= Attn(hid)") != 2:
        raise SystemExit("fast_model.py Head/Attn layout changed -- update head_source()")
    return src.replace("class Attn(", "class HAttn(").replace("= Attn(hid)", "= HAttn(hid)")


def build(members, heads=()):
    mem = {"{0}_fold{1}.pt".format(n, n[-1] if n[:2] in ("ta", "tb") else 0):
           [ENCODERS.get(n, "rad"), n in TWO_FIVE_D] for n in members}
    hd = {h: {"folds": 5, "seeds": [0, 1, 2]} for h in heads}
    cell = (HEADER.replace("__MEMBERS__", repr(mem)).replace("__HEADS__", repr(hd))
            + "\n# ---- resampler spliced verbatim from cache/build_cache.py ----\n"
            + mbc.extract_try_defining(mbc.CACHE_SRC, "resize")
            + "\n# ---- geometry spliced verbatim from cache/build_cache.py ----\n"
            + mbc.extract(mbc.CACHE_SRC, mbc.CACHE_NAMES)
            + "\n\n# ---- model spliced verbatim from train/train_armA.py ----\n"
            + mbc.extract(mbc.TRAIN_SRC, mbc.TRAIN_NAMES + ["TimmEncoder"])
            + "\n\n# ---- head spliced from train/fast_model.py (Attn renamed HAttn) ----\n"
            + head_source()
            + SHIM + DRIVER)
    compile(cell, "submission", "exec")
    bad = mbc.check_names(cell)
    if bad:
        raise SystemExit("unresolved names in the notebook: {0}".format(bad))
    return cell, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="kernel slug suffix, e.g. sub-tab")
    ap.add_argument("--members", nargs="+", required=True, help="e.g. ta0 ta1 ... s1")
    ap.add_argument("--cpu", action="store_true", help="validation run without GPU")
    ap.add_argument("--dry", action="store_true", help="build only, do not push")
    ap.add_argument("--from-dataset", nargs="*", default=[],
                    help="members whose checkpoints live in CKPT_DATASET (teammate runs)")
    ap.add_argument("--heads", nargs="*", default=[],
                    help="fast-model runs (frozen RadImageNet + heads), e.g. fx1")
    a = ap.parse_args()

    cell, mem = build(a.members, a.heads)
    slug = "rsna-knee-{0}".format(a.name)
    d = os.path.join(BUILD, slug)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                     "outputs": [], "source": cell.splitlines(True)}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                      "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(os.path.join(d, slug + ".ipynb"), "w", encoding="utf-8"))
    meta = {"id": "{0}/{1}".format(USER, slug), "title": slug,
            "code_file": slug + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": not a.cpu, "enable_tpu": False,
            "enable_internet": False,     # code competition: must run offline
            # heads need the frozen RadImageNet weights (public dataset, offline-safe)
            "dataset_sources": ([CKPT_DATASET] if a.from_dataset else []) +
                               (["marwanmath/resnet-50-radimagenet-marwan"] if a.heads else []),
            "competition_sources": [COMP],
            "kernel_sources": ["{0}/rsna-knee-exp-{1}".format(USER, n)
                               for n in a.members if n not in a.from_dataset] +
                              ["{0}/rsna-knee-{1}".format(USER, h) for h in a.heads]}
    if not a.cpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print("built {0}: {1} members {2}, {3} lines".format(
        slug, len(mem), mem, cell.count("\n") + 1))
    if a.dry:
        return
    out = kaggle("kernels", "push", "-p", d, timeout=300).strip()
    print(out[-400:])
    print("{0}: {1}".format(slug, "pushed" if "successfully pushed" in out
                            and "error" not in out.lower() else "FAILED"))


if __name__ == "__main__":
    main()
