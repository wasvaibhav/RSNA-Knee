"""Training loop and batched inference."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from rsna_knee.constants import FLIPPABLE_PLANES, LABELS, slot_names, slot_plane
from rsna_knee.data.dataset import KneeDataset
from rsna_knee.losses import masked_bce
from rsna_knee.metrics import macro_auc, per_label_auc
from rsna_knee.models import KneeNet


def data_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Preprocessing options with defaults that reproduce checkpoints made before they existed."""
    d = cfg["data"]
    return {
        "slots": d.get("slots", "planes"),
        "canonical": bool(d.get("canonical", False)),
        "fov_mm": d.get("fov_mm"),
        "hflip": bool(d.get("hflip", not d.get("canonical", False))),
    }


def build_model(cfg: dict[str, Any], pretrained: bool | None = None) -> KneeNet:
    m = cfg["model"]
    want = m.get("pretrained", True) if pretrained is None else pretrained
    if want:
        try:
            return _build(cfg, True)
        except Exception as e:  # e.g. Kaggle notebook with Internet off: weights can't download
            print(f"WARNING: pretrained weights unavailable ({type(e).__name__}: {e}); training from scratch.", flush=True)
    return _build(cfg, False)


def _build(cfg: dict[str, Any], pretrained: bool) -> KneeNet:
    m = cfg["model"]
    return KneeNet(
        backbone=m["backbone"],
        pretrained=pretrained,
        slices_per_plane=cfg["data"]["slices_per_plane"],
        dim=m.get("dim", 256),
        context_layers=m.get("context_layers", 1),
        dropout=m.get("dropout", 0.2),
        grad_checkpointing=m.get("grad_checkpointing", False),
        n_slots=len(slot_names(data_options(cfg)["slots"])),
    )


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(ds: KneeDataset, cfg: dict[str, Any], shuffle: bool) -> DataLoader:
    t = cfg["train"]
    return DataLoader(
        ds,
        batch_size=t["batch_size"],
        shuffle=shuffle,
        num_workers=t.get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=t.get("num_workers", 4) > 0,
    )


def _optimizer(model: KneeNet, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    t = cfg["train"]
    enc = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    # The pretrained backbone moves slower than the freshly initialised head.
    return torch.optim.AdamW(
        [{"params": enc, "lr": t["lr"] * t.get("backbone_lr_mult", 0.1)}, {"params": rest, "lr": t["lr"]}],
        weight_decay=t.get("weight_decay", 0.01),
    )


def _cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.no_grad()
def predict(
    models: list[torch.nn.Module],
    loader: DataLoader,
    tta_flip: bool = True,
    deadline: float | None = None,
) -> pd.DataFrame:
    """Average sigmoid outputs over models (and a flip TTA). Returns study x label probs.

    ``deadline`` (a ``time.time()`` value): studies not reached before it are
    left out, so the caller can fill them with a fallback. A partial submission
    that scores beats a notebook that times out and scores nothing.
    """
    device = _device()
    slots = getattr(loader.dataset, "slots", None) or []
    flip_planes = torch.tensor([slot_plane(s) in FLIPPABLE_PLANES for s in slots], device=device)
    tta_flip = tta_flip and bool(flip_planes.any())
    ids, probs = [], []
    for batch in loader:
        if deadline is not None and time.time() > deadline:
            print("[predict] deadline reached; remaining studies use the fallback", flush=True)
            break
        x = batch["x"].to(device, non_blocking=True)
        mask = batch["plane_mask"].to(device)
        acc = torch.zeros(x.shape[0], len(LABELS), device=device)
        n = 0
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            for model in models:
                acc += model(x, mask).float().sigmoid()
                n += 1
                if tta_flip:
                    # Flip only the planes where a mirror image is anatomically valid.
                    xf = torch.where(flip_planes[None, :, None, None, None, None], x.flip(-1), x)
                    acc += model(xf, mask).float().sigmoid()
                    n += 1
        ids.extend(batch["study_id"])
        probs.append((acc / n).cpu().numpy())
    arr = np.concatenate(probs) if probs else np.zeros((0, len(LABELS)))
    return pd.DataFrame(arr, index=pd.Index(ids, name="StudyInstanceUID"), columns=LABELS)


def evaluate(preds: pd.DataFrame, targets: pd.DataFrame) -> dict[str, Any]:
    """Macro AUC on all val studies (report-derived labels) and on the gold subset."""
    t = targets.loc[preds.index]
    out = {"auc_all": macro_auc(t[LABELS].to_numpy(float), preds.to_numpy())}
    gold = t["is_gold"].astype(bool).to_numpy() if "is_gold" in t else np.zeros(len(t), bool)
    if gold.sum() >= 2:
        g = t.loc[gold, LABELS].to_numpy(float)
        out["auc_gold"] = macro_auc(g, preds.loc[gold].to_numpy())
        out["auc_gold_per_label"] = dict(zip(LABELS, per_label_auc(g, preds.loc[gold].to_numpy())))
    return out


def train_fold(
    cfg: dict[str, Any],
    fold: int,
    folds: pd.Series,
    targets: pd.DataFrame,
    selection: pd.DataFrame,
    source: Any,
    out_dir: str | Path,
    deadline: float | None = None,
) -> pd.DataFrame:
    """Train one fold, save the best checkpoint, return out-of-fold predictions.

    ``deadline`` (a ``time.time()`` value): stop before an epoch that would not
    finish in time. The best checkpoint so far is kept, so a Kaggle session that
    runs short still produces usable weights.
    """
    t, d = cfg["train"], cfg["data"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.get("seed", 42) + fold)
    device = _device()

    labelled = targets.index[targets[LABELS].notna().any(axis=1)]
    tr_ids = [s for s in labelled if folds.get(s, -1) != fold and s in selection.index]
    va_ids = [s for s in labelled if folds.get(s, -1) == fold and s in selection.index]
    common = dict(selection=selection, source=source, slices_per_plane=d["slices_per_plane"], image_size=d["image_size"],
                  targets=targets, hflip=data_options(cfg)["hflip"])
    tr_loader = _loader(KneeDataset(tr_ids, augment=True, **common), cfg, shuffle=True)
    va_loader = _loader(KneeDataset(va_ids, augment=False, **common), cfg, shuffle=False)

    model = build_model(cfg).to(device)
    opt = _optimizer(model, cfg)
    accum = t.get("grad_accum", 1)
    total = t["epochs"] * max(1, len(tr_loader) // accum)
    warmup = int(total * t.get("warmup_frac", 0.05))
    base_lrs = [g["lr"] for g in opt.param_groups]
    label_weight = torch.tensor([t.get("label_weights", {}).get(l, 1.0) for l in LABELS], device=device)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, best_preds, step = float("-inf"), None, 0
    ckpt = out_dir / f"fold{fold}.pt"
    epoch_seconds = 0.0
    for epoch in range(t["epochs"]):
        if deadline is not None and best_preds is not None and time.time() + epoch_seconds > deadline:
            print(f"[fold {fold}] stopping after {epoch} epochs: time budget reached", flush=True)
            break
        model.train()
        t0, running = time.time(), 0.0
        for i, batch in enumerate(tr_loader):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(batch["x"].to(device, non_blocking=True), batch["plane_mask"].to(device))
            loss = masked_bce(logits, batch["y"].to(device), batch["w"].to(device), label_weight) / accum
            scaler.scale(loss).backward()
            running += loss.item() * accum
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip_grad", 1.0))
                for g, lr in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr * _cosine(step, total, warmup)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1

        preds = predict([model.eval()], va_loader, tta_flip=False)
        metrics = evaluate(preds, targets)
        # Select on the large report-labelled val set; the ~12 gold studies
        # per fold are too few to pick epochs from without overfitting to noise.
        score = metrics["auc_all"]
        print(
            f"[fold {fold}] epoch {epoch} loss {running / max(1, len(tr_loader)):.4f} "
            f"auc_all {score:.4f} auc_gold {metrics.get('auc_gold', float('nan')):.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        epoch_seconds = time.time() - t0
        if best_preds is None or score > best:
            best, best_preds = score, preds
            torch.save({"model": model.state_dict(), "cfg": cfg, "fold": fold, "score": best}, ckpt)
    return best_preds
