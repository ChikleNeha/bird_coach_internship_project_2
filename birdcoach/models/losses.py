"""Masked losses for the composite objective."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def masked_log2h_huber(z: torch.Tensor, y_log2_h: torch.Tensor, mask_h: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    loss = F.huber_loss(z, y_log2_h, reduction="none", delta=delta)
    return (loss * mask_h).sum() / mask_h.sum().clamp(min=1.0)


def consistency_loss(z: torch.Tensor, ndt_h: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """BCE( y_correct, 2^(-dt_next / 2^z) ) — ties the half-life head to the next answer (bonus)."""
    valid = mask * (ndt_h > 0).float()
    p = torch.exp2(-ndt_h.clamp(min=0) / torch.exp2(z)).clamp(1e-4, 1 - 1e-4)
    loss = F.binary_cross_entropy(p, y, reduction="none")
    return (loss * valid).sum() / valid.sum().clamp(min=1.0)


def composite_loss(
    out: dict[str, torch.Tensor], b: dict[str, torch.Tensor], lam: float = 0.5, delta: float = 1.0,
    cons_weight: float = 0.0, temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    l_bce = masked_bce(out["logits"] / temperature, b["y"], b["mask"])
    l_h = masked_log2h_huber(out["z"], b["y_log2_h"], b["mask_h"], delta)
    total = l_bce + lam * l_h
    parts = {"bce": float(l_bce.detach()), "huber": float(l_h.detach())}
    if cons_weight > 0:
        l_c = consistency_loss(out["z"], b["ndt_h"], b["y"], b["mask"])
        total = total + cons_weight * l_c
        parts["cons"] = float(l_c.detach())
    return total, parts
