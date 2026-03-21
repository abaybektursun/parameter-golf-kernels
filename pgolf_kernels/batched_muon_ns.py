"""
K1: Batched Muon Newton-Schulz iteration.

THE SINGLE BIGGEST OPTIMIZATION OPPORTUNITY.

Problem: Muon runs Newton-Schulz on each 2D weight matrix independently.
Per rank: ~8 matrices x 15 GEMMs = 120 kernel launches on SMALL matrices
(512x512 or smaller). These are latency-bound — GPU barely utilized.

Solution: Batch all same-shaped matrices into one tensor, run batched GEMMs.
Converts 120 tiny latency-bound launches into ~15 large compute-bound ones.

Shape groups (11 layers):
  A: (512, 512)  — c_q.weight + proj.weight = 22 matrices
  B: (256, 512)  — c_k.weight + c_v.weight = 22 matrices (NS transposes these)
  C: (512, 1536) — mlp.fc.weight + mlp.proj.weight = 22 matrices

With 8 GPUs, each rank handles ~1/8 of each group.

NOTE: zeropower_via_newtonschulz5 is already torch.compiled.
Batching is orthogonal to and stacks with compile.
"""

import torch
from torch import Tensor


def batched_newton_schulz5(G_batch: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """
    Batched Newton-Schulz orthogonalization.

    Args:
        G_batch: (B, M, N) batch of gradient matrices (same shape per matrix)
        steps: NS iterations (default 5)
        eps: numerical stability

    Returns:
        (B, M, N) batch of orthogonalized matrices
    """
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G_batch.bfloat16()

    # Per-matrix normalization
    norms = X.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1) + eps
    X = X / norms

    # Handle transpose: if M > N, transpose all matrices
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)

    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))       # (B, M, M) — one batched launch
        B = b * A + c * torch.bmm(A, A)            # (B, M, M) — one batched launch
        X = a * X + torch.bmm(B, X)                # (B, M, N) — one batched launch

    if transposed:
        X = X.transpose(1, 2)

    return X


def group_and_batch_muon_step(
    matrix_params: list[Tensor],
    momentum_buffers: list[Tensor],
    lr: float,
    momentum: float,
    weight_decay: float,
    ns_steps: int = 5,
):
    """
    Full batched Muon optimizer step.

    Groups parameters by shape, runs batched NS, applies momentum + WD.

    Args:
        matrix_params: list of 2D parameter tensors
        momentum_buffers: list of momentum tensors (same shapes)
        lr: learning rate
        momentum: momentum coefficient
        weight_decay: weight decay coefficient
        ns_steps: Newton-Schulz iterations
    """
    # Group by shape
    shape_groups: dict[tuple[int, int], list[int]] = {}
    for i, p in enumerate(matrix_params):
        shape = tuple(p.shape)
        shape_groups.setdefault(shape, []).append(i)

    for shape, indices in shape_groups.items():
        # Stack gradients into batch
        grads = torch.stack([matrix_params[i].grad for i in indices])

        # Batched Newton-Schulz
        updates = batched_newton_schulz5(grads, steps=ns_steps)

        # Apply per-matrix: momentum + weight decay
        for batch_idx, param_idx in enumerate(indices):
            buf = momentum_buffers[param_idx]
            buf.mul_(momentum).add_(updates[batch_idx])

            p = matrix_params[param_idx]
            p.data.add_(buf, alpha=-lr)
            if weight_decay > 0:
                p.data.add_(p.data, alpha=-lr * weight_decay)
