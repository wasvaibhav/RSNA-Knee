"""Multi-plane 2.5D network with label-wise attention pooling.

    slices (B*P*K, 3, S, S) -> shared 2D backbone -> tokens (B, P, K, D)
      + plane embedding + slice-position embedding
      -> small transformer over slices within each plane (context)
      -> label-wise attention: every label gets its own softmax over *all*
         (plane, slice) tokens -> pooled (B, L, D) -> per-label linear head

Why label-wise attention: the findings sit in different places. The medial
and lateral meniscus are on opposite ends of a sagittal stack, the MCL is best
on coronal, PF OA on axial. One shared pooled vector would make all twelve
labels compete for it. Letting each label choose its own slices and planes
also handles a missing plane naturally (it is masked out of the softmax), and
the attention maps show where the model looked.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

from rsna_knee.constants import NUM_LABELS, PLANES


class KneeNet(nn.Module):
    def __init__(
        self,
        backbone: str = "tf_efficientnetv2_s",
        pretrained: bool = True,
        slices_per_plane: int = 16,
        dim: int = 256,
        context_layers: int = 1,
        num_labels: int = NUM_LABELS,
        dropout: float = 0.2,
        grad_checkpointing: bool = False,
        n_slots: int = len(PLANES),
    ):
        super().__init__()
        self.encoder = timm.create_model(backbone, pretrained=pretrained, num_classes=0, in_chans=3)
        if grad_checkpointing:
            self.encoder.set_grad_checkpointing(True)
        feat = self.encoder.num_features
        self.proj = nn.Sequential(nn.Linear(feat, dim), nn.LayerNorm(dim))
        self.plane_emb = nn.Parameter(torch.zeros(n_slots, dim))  # one embedding per input slot
        self.slice_emb = nn.Parameter(torch.zeros(slices_per_plane, dim))
        nn.init.trunc_normal_(self.plane_emb, std=0.02)
        nn.init.trunc_normal_(self.slice_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, context_layers, enable_nested_tensor=False) if context_layers > 0 else nn.Identity()
        self.attn = nn.Linear(dim, num_labels)
        self.dropout = nn.Dropout(dropout)
        self.head_w = nn.Parameter(torch.empty(num_labels, dim))
        self.head_b = nn.Parameter(torch.zeros(num_labels))
        nn.init.trunc_normal_(self.head_w, std=0.02)
        # ImageNet normalisation for a grayscale-in-3-channels input.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor, plane_mask: torch.Tensor, return_attention: bool = False):
        """x: [B, P, K, 3, S, S] in [0, 1]; plane_mask: [B, P] bool. Returns logits [B, L]."""
        b, p, k = x.shape[:3]
        imgs = (x.flatten(0, 2) - self.mean) / self.std
        tok = self.proj(self.encoder(imgs)).view(b, p, k, -1)
        tok = tok + self.plane_emb[None, :p, None] + self.slice_emb[None, None, :k]
        tok = self.context(tok.flatten(0, 1)).view(b, p, k, -1)

        scores = self.attn(tok).float()  # [B, P, K, L]
        # A study with every plane missing would give an all -inf softmax (NaN);
        # keep one plane "on" so those rows fall back to near-uniform pooling of zeros.
        mask = plane_mask.clone()
        mask[~mask.any(1), 0] = True
        scores = scores.masked_fill(~mask[:, :, None, None], float("-inf"))
        weights = scores.flatten(1, 2).softmax(dim=1)  # [B, P*K, L]
        pooled = torch.einsum("bnl,bnd->bld", weights, tok.flatten(1, 2).float())
        logits = (self.dropout(pooled) * self.head_w).sum(-1) + self.head_b
        if return_attention:
            return logits, weights.view(b, p, k, -1)
        return logits
