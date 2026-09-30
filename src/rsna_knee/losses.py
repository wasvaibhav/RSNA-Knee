"""Masked, weighted BCE on soft targets."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    label_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE that ignores NaN targets.

    Soft targets (e.g. 0.85 for a hedged "probable tear") are used as-is: BCE
    against a probability teaches the model the report's uncertainty rather
    than a forced 0/1. ``label_weight`` lets rare or weak labels pull harder,
    which matters because every label counts equally in the macro-AUC metric.
    """
    mask = ~torch.isnan(targets)
    t = torch.nan_to_num(targets, nan=0.0)
    loss = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none")
    w = mask.float()
    if label_weight is not None:
        w = w * label_weight[None, :]
    if sample_weight is not None:
        w = w * sample_weight[:, None]
    return (loss * w).sum() / w.sum().clamp_min(1e-6)
