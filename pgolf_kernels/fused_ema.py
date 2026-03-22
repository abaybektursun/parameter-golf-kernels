"""Fused parameter step + EMA update.

Applies optimizer update and EMA in minimal ops:
    param = param - lr * scale * update    (BF16)
    ema   = decay * ema + (1-decay) * param (FP32)
"""
import torch


def fused_step_ema(
    param: torch.Tensor,
    update: torch.Tensor,
    ema: torch.Tensor,
    lr: float,
    decay: float,
    scale: float,
) -> None:
    """Fused parameter step + EMA update. Mutates param and ema in-place."""
    param.sub_(update, alpha=lr * scale)
    ema.lerp_(param.float(), 1 - decay)
