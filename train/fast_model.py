"""
RSNA Knee -- fast feature-cache model (FAST_MODEL.md).

One Kaggle session does both stages:
  1. EXTRACT: a frozen encoder turns every present cached slice into a feature
     vector, written as fp16 (studies, 6 slots, 16 slices, D). Both T4s work in
     parallel: one worker process per GPU, no DataParallel, no backward pass --
     none of the host-RAM growth that killed the fine-tuned timm runs (M07, M09).
  2. HEAD: a small slice-attention -> slot-attention head is trained on those
     features with the SAME protocol as the teachers: the 58 gold studies are
     held out, 5 folds over the 4,349 non-gold studies with the teachers' exact
     split (seed 1234), final epoch = checkpoint. Several seeds are averaged per
     fold because head runs are cheap.

Outputs (/kaggle/working): <prefix>_feats_s<i>.npy + present/studies per shard,
<prefix>_oof_fold<k>.csv, <prefix>_gold_fold<k>.csv, head checkpoints, summary.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- config
ENCODER = "rad"            # "rad" (RadImageNet ResNet50) | "timm:<model name>"
IMG = 224                  # encoder input, centre-cropped from the cache's stored size
FEAT_BATCH = 192           # images per encoder forward (12 slots x 16 slices)
N_FOLDS = 5
SEED = 1234                # fold split: identical to the teachers TA/TB
HEAD_SEEDS = [0, 1, 2]
HEAD_EPOCHS = 30
HEAD_LR = 1e-3
HEAD_WD = 0.05
HEAD_BATCH = 64            # studies per step
HEAD_SLICES = 8            # slices per slot sampled each training step; eval uses all 16
HEAD_HID = 256
LABELS_FILE = "labels_v1_opus45.csv"
RUN_PREFIX = "fx"
N_CACHE_SHARDS = 4
N_SLOT, N_SLICE = 6, 16
OUT = "/kaggle/working"
INPUT_ROOT = "/kaggle/input"

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus",
          "Medial OA", "Lateral OA", "PF OA", "Effusion",
          "Synovitis", "Baker's", "Contusion", "Fracture"]
N_LAB = len(LABELS)
GOLD_COLS = ["GOLD_ACL", "GOLD_MCL", "GOLD_MEDIAL_MENISCUS", "GOLD_LATERAL_MENISCUS",
             "GOLD_MEDIAL_OA", "GOLD_LATERAL_OA", "GOLD_PF_OA", "GOLD_EFFUSION",
             "GOLD_SYNOVITIS", "GOLD_BAKERS", "GOLD_CONTUSION", "GOLD_FRACTURE"]

T0 = time.time()


def log(m):
    print("[{0:7.1f}s] {1}".format(time.time() - T0, m), flush=True)


def rss_gb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


def find_file(filename, required=True):
    for dirpath, _d, filenames in os.walk(INPUT_ROOT):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    if required:
        raise SystemExit("could not find {0} under {1}".format(filename, INPUT_ROOT))
    return None


# ---------------------------------------------------------------- encoders

class RadEncoder(nn.Module):
    """RadImageNet ResNet50 trunk; key layout identical to train_armA.RadEncoder."""

    def __init__(self):
        super().__init__()
        import torchvision
        self.backbone = nn.Sequential(
            *list(torchvision.models.resnet50(weights=None).children())[:-2])

    def forward(self, x):
        return self.backbone(x).mean(dim=(2, 3))     # (N, 2048)


def build_encoder():
    """-> (module, feature fn, feature dim, mean, std) with mean/std on the 0-255 scale."""
    if ENCODER == "rad":
        enc = RadEncoder()
        sd = torch.load(find_file("ResNet50.pt"), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        enc.load_state_dict(sd, strict=True)
        n = sum(q.numel() for q in enc.parameters())
        if n != 23508032:
            raise SystemExit("Rad encoder has {0} params, expected 23508032".format(n))
        return enc, enc, 2048, [127.5] * 3, [127.5] * 3            # -> [-1, 1]
    if ENCODER.startswith("timm:"):
        import timm
        name = ENCODER[5:]
        kw = {"num_classes": 0}
        if "dinov2" in name:
            kw["img_size"] = IMG          # pretrained at 518; timm resamples pos-embed
        enc = timm.create_model(name, pretrained=True, **kw)
        mean = [v * 255 for v in (0.485, 0.456, 0.406)]
        std = [v * 255 for v in (0.229, 0.224, 0.225)]
        if "vit" in name:
            def feat(x):
                t = enc.forward_features(x)            # (B, 1+N, D), final norm applied
                return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
            return enc, feat, 2 * enc.num_features, mean, std
        return enc, enc, enc.num_features, mean, std
    raise SystemExit("unknown ENCODER {0!r}".format(ENCODER))


# ---------------------------------------------------------------- stage 1: extract

def shard_paths(i):
    cp = find_file("cache_shard{0}.npy".format(i))
    d = os.path.dirname(cp)
    return cp, os.path.join(d, "present_shard{0}.npy".format(i)), \
        os.path.join(d, "studies_shard{0}.csv".format(i))


def extract_worker(shards):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc, feat, dim, mean, std = build_encoder()
    enc = enc.to(dev).eval()
    m = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    per = max(1, FEAT_BATCH // N_SLICE)
    for i in shards:
        cp, pp, sp = shard_paths(i)
        arr = np.load(cp, mmap_mode="r")             # (n, 6, 16, S, S) uint8
        pres = np.load(pp)
        n, S = arr.shape[0], arr.shape[-1]
        o = (S - IMG) // 2
        if o < 0:
            raise SystemExit("cache stores {0}px, cannot crop {1}".format(S, IMG))
        out = np.lib.format.open_memmap(
            os.path.join(OUT, "{0}_feats_s{1}.npy".format(RUN_PREFIX, i)),
            mode="w+", dtype=np.float16, shape=(n, N_SLOT, N_SLICE, dim))
        jobs = [(k, sl) for k in range(n) for sl in range(N_SLOT) if pres[k, sl]]
        t = time.time()
        for b in range(0, len(jobs), per):
            grp = jobs[b:b + per]
            x = np.stack([arr[k, sl, :, o:o + IMG, o:o + IMG] for k, sl in grp])
            x = torch.from_numpy(x).to(dev).float().reshape(-1, 1, IMG, IMG)
            x = (x.expand(-1, 3, -1, -1) - m) / s
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                 enabled=(dev == "cuda")):
                f = feat(x).float().reshape(len(grp), N_SLICE, dim).cpu().numpy()
            for j, (k, sl) in enumerate(grp):
                out[k, sl] = f[j]
            if (b // per) % 400 == 0:
                done = b + len(grp)
                log("shard {0}: {1}/{2} slots, {3:.0f} img/s, RSS {4:.2f} GB".format(
                    i, done, len(jobs), done * N_SLICE / max(time.time() - t, 1e-6), rss_gb()))
        out.flush()
        np.save(os.path.join(OUT, "{0}_present_s{1}.npy".format(RUN_PREFIX, i)), pres)
        pd.read_csv(sp).to_csv(os.path.join(OUT, "{0}_studies_s{1}.csv".format(RUN_PREFIX, i)),
                               index=False)
        log("shard {0} done: {1} slots in {2:.0f}s".format(i, len(jobs), time.time() - t))


def extract_all():
    if all(os.path.exists(os.path.join(OUT, "{0}_feats_s{1}.npy".format(RUN_PREFIX, i)))
           for i in range(N_CACHE_SHARDS)):
        log("features already present, skipping extraction")
        return
    n_gpu = torch.cuda.device_count()
    log("extracting with {0} on {1} GPU(s), IMG {2}".format(ENCODER, n_gpu, IMG))
    if n_gpu < 2:
        extract_worker(range(N_CACHE_SHARDS))
        return
    # one process per GPU; shards interleaved so both finish together
    procs = []
    for g in range(2):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g),
                   RSNA_FX_SHARDS=",".join(str(i) for i in range(g, N_CACHE_SHARDS, 2)))
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))
    rcs = [p.wait() for p in procs]
    if any(rcs):
        raise SystemExit("extraction worker failed: {0}".format(rcs))


# ---------------------------------------------------------------- stage 2: head

class Attn(nn.Module):
    """Gated attention pooling (Ilse et al), as in train_armA.Attn."""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.v = nn.Linear(dim, hidden)
        self.u = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)

    def forward(self, x, mask=None):
        a = self.w(torch.tanh(self.v(x)) * torch.sigmoid(self.u(x)))
        if mask is not None:
            a = a.masked_fill(mask.unsqueeze(-1) < 0.5, float("-inf"))
        a = torch.nan_to_num(torch.softmax(a, dim=1), nan=0.0)
        return (a * x).sum(1)


class Head(nn.Module):
    def __init__(self, dim, hid=HEAD_HID, p=0.2):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hid), nn.GELU(),
                                  nn.Dropout(p))
        self.slice_pool = Attn(hid)
        self.slot_emb = nn.Parameter(torch.zeros(N_SLOT, hid))
        self.slot_pool = Attn(hid)
        self.out = nn.Sequential(nn.LayerNorm(hid), nn.Dropout(p), nn.Linear(hid, N_LAB))

    def forward(self, f, pres):                         # f (B, 6, S, D)
        B, SL, S, _ = f.shape
        h = self.proj(f)
        h = self.slice_pool(h.reshape(B * SL, S, -1)).reshape(B, SL, -1) + self.slot_emb
        return self.out(self.slot_pool(h, mask=pres))


def auc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    p, n = (y == 1).sum(), (y == 0).sum()
    if p == 0 or n == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def load_features(uids):
    """-> (X fp16 (N, 6, 16, D), present (N, 6)) in `uids` order."""
    parts, pres, index = [], [], {}
    for i in range(N_CACHE_SHARDS):
        f = np.load(os.path.join(OUT, "{0}_feats_s{1}.npy".format(RUN_PREFIX, i)), mmap_mode="r")
        st = pd.read_csv(os.path.join(OUT, "{0}_studies_s{1}.csv".format(RUN_PREFIX, i)))
        for k, u in enumerate(st["StudyInstanceUID"].astype(str)):
            index[u] = (len(parts), k)
        parts.append(f)
        pres.append(np.load(os.path.join(OUT, "{0}_present_s{1}.npy".format(RUN_PREFIX, i))))
    X = np.stack([np.asarray(parts[a][k]) for a, k in (index[u] for u in uids)])
    P = np.stack([pres[a][k] for a, k in (index[u] for u in uids)]).astype(np.float32)
    if not np.isfinite(X.astype(np.float32)).all():
        raise SystemExit("non-finite features")
    return X, P


def predict(head, X, P, idx, dev):
    head.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 256):
            j = idx[b:b + 256]
            out.append(torch.sigmoid(head(X[j].float(), P[j])).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_LAB))


def train_heads():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lab = pd.read_csv(find_file(LABELS_FILE))
    lab["STUDY_UID"] = lab["STUDY_UID"].astype(str)
    uids = lab["STUDY_UID"].tolist()
    Xn, Pn = load_features(uids)
    dim = Xn.shape[-1]
    log("features {0} ({1:.2f} GB fp16), RSS {2:.2f} GB".format(
        Xn.shape, Xn.nbytes / 1e9, rss_gb()))
    X = torch.from_numpy(Xn).to(dev)
    P = torch.from_numpy(Pn).to(dev)
    Y = torch.from_numpy(lab[LABELS].to_numpy(np.float32)).to(dev)
    has_gold = lab["IS_GOLD"].fillna(False).to_numpy(bool)
    ygold = lab.loc[has_gold, GOLD_COLS].to_numpy(float)
    gd = torch.from_numpy(np.where(has_gold)[0]).to(dev)
    pool = np.where(~has_gold)[0]
    fold_id = np.random.RandomState(SEED).permutation(len(pool)) % N_FOLDS
    gold_folds, summary = [], {"encoder": ENCODER, "img": IMG, "dim": int(dim), "folds": []}

    for k in range(N_FOLDS):
        tr = torch.from_numpy(pool[fold_id != k]).to(dev)
        va_np = pool[fold_id == k]
        va = torch.from_numpy(va_np).to(dev)
        Pv, Pg = [], []
        for sd in HEAD_SEEDS:
            torch.manual_seed(1000 * k + sd)
            head = Head(dim).to(dev)
            opt = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=HEAD_WD)
            steps_ep = math.ceil(len(tr) / HEAD_BATCH)
            total, warm = steps_ep * HEAD_EPOCHS, steps_ep
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm
                                                      else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(total - warm, 1))))
            for ep in range(HEAD_EPOCHS):
                head.train()
                perm = tr[torch.randperm(len(tr), device=dev)]
                for b in range(0, len(perm), HEAD_BATCH):
                    j = perm[b:b + HEAD_BATCH]
                    sl = torch.randperm(N_SLICE, device=dev)[:HEAD_SLICES].sort().values
                    f = X[j][:, :, sl].float()
                    loss = F.binary_cross_entropy_with_logits(head(f, P[j]), Y[j])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
            Pv.append(predict(head, X, P, va, dev))
            Pg.append(predict(head, X, P, gd, dev))
            torch.save({"head": head.state_dict(), "dim": int(dim), "encoder": ENCODER,
                        "img": IMG, "hid": HEAD_HID, "fold": k, "seed": sd},
                       os.path.join(OUT, "{0}_head_fold{1}_seed{2}.pt".format(RUN_PREFIX, k, sd)))
        pv, pg = np.mean(Pv, 0), np.mean(Pg, 0)      # same fold, same calibration
        g = float(np.nanmean([auc(ygold[:, c], pg[:, c]) for c in range(N_LAB)]))
        log("fold {0}: [gold n={1}] macro {2:.4f} (mean of {3} seeds)".format(
            k, len(pg), g, len(HEAD_SEEDS)))
        summary["folds"].append(g)
        gold_folds.append(pg)
        for name, rows, pred in (("oof", va_np, pv), ("gold", np.where(has_gold)[0], pg)):
            df = pd.DataFrame(pred, columns=LABELS)
            df.insert(0, "STUDY_UID", [uids[r] for r in rows])
            df.to_csv(os.path.join(OUT, "{0}_{1}_fold{2}.csv".format(RUN_PREFIX, name, k)),
                      index=False)
    rk = np.mean([pd.DataFrame(p).rank(pct=True).to_numpy() for p in gold_folds], 0)
    ens = float(np.nanmean([auc(ygold[:, c], rk[:, c]) for c in range(N_LAB)]))
    summary["ensemble_gold"] = ens
    log("FOLD-ENSEMBLE gold macro {0:.4f}; per fold {1}".format(
        ens, ", ".join("{0:.4f}".format(v) for v in summary["folds"])))
    json.dump(summary, open(os.path.join(OUT, "{0}_summary.json".format(RUN_PREFIX)), "w"),
              indent=2)


def main():
    shards = os.environ.get("RSNA_FX_SHARDS")
    if shards is not None:                          # extraction worker process
        extract_worker([int(i) for i in shards.split(",") if i])
        return
    extract_all()
    log("extraction done, RSS {0:.2f} GB".format(rss_gb()))
    train_heads()
    log("DONE")


if __name__ == "__main__":
    main()
