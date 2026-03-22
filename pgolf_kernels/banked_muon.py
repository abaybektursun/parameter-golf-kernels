"""BankedMuon: Muon optimizer with Polar Express on parameter banks.

Replaces per-matrix Newton-Schulz with batched Polar Express over
contiguous 3D parameter banks. Fuses EMA into the parameter update.
"""
import torch
from pgolf_kernels.polar_express import polar_express
from pgolf_kernels.fused_ema import fused_step_ema


def create_muon_state(
    bank: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create optimizer state buffers for a parameter bank.

    Args:
        bank: The parameter bank tensor (BF16).

    Returns:
        (momentum, ema) — momentum is BF16 zeros, ema is FP32 clone.
    """
    momentum = torch.zeros_like(bank)
    ema = bank.detach().clone().float()
    return momentum, ema


@torch.no_grad()
def banked_muon_step(
    bank: torch.Tensor,
    momentum: torch.Tensor,
    ema: torch.Tensor,
    lr: float,
    beta: float = 0.95,
    ema_decay: float = 0.997,
    ns_steps: int = 5,
    nesterov: bool = True,
) -> None:
    """In-place Muon update with Polar Express + fused EMA.

    Reads bank.grad, updates bank.data and ema in-place.

    Args:
        bank: (B, M, N) parameter bank with .grad populated.
        momentum: (B, M, N) momentum buffer, same dtype as bank.
        ema: (B, M, N) EMA buffer, FP32.
        lr: Learning rate.
        beta: Momentum decay.
        ema_decay: EMA decay (0.997).
        ns_steps: Polar Express iterations (1-5).
        nesterov: Use Nesterov momentum.
    """
    grad = bank.grad

    # Momentum: momentum = beta * momentum + (1 - beta) * grad
    momentum.lerp_(grad, 1 - beta)

    # Nesterov lookahead (out-of-place to avoid mutating grad)
    if nesterov:
        update = torch.lerp(grad, momentum, beta)
    else:
        update = momentum

    # Batched Polar Express orthogonalization
    update = polar_express(update, steps=ns_steps)

    # Muon scale correction for non-square matrices
    rows, cols = bank.shape[-2], bank.shape[-1]
    scale = max(1, rows / cols) ** 0.5

    # Fused parameter step + EMA update
    fused_step_ema(bank.data, update, ema, lr, ema_decay, scale)
