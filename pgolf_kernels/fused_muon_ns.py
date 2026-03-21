"""
K2: Fused Muon Newton-Schulz iteration.

Current: 15 kernel launches per parameter matrix (3 GEMMs x 5 iterations).
Target: 1 persistent kernel launch per parameter matrix.

For small matrices (512x512 attention params):
  Entire matrix fits ~in shared memory. Keep all intermediates in SRAM.

For larger matrices (1536x512 MLP params):
  Tiled persistent kernel. Each tile stays resident, iterates 5 times.

Polynomials: a=3.4445, b=-4.7750, c=2.0315
Iteration: A = X @ X.T; B = b*A + c*A@A; X = a*X + B@X
"""

import torch
import triton
import triton.language as tl


@triton.jit
def muon_ns_kernel_small(
    G_ptr, Out_ptr,
    M, N,
    stride_gm, stride_gn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_STEPS: tl.constexpr,
):
    """
    Fused Newton-Schulz for small matrices (e.g. 512x512).
    Loads entire matrix, runs NUM_STEPS iterations in registers/shared memory.

    TODO: Implement full persistent kernel that avoids 15 separate launches.
    This is a stub showing the structure.
    """
    # Constants
    a: tl.constexpr = 3.4445
    b: tl.constexpr = -4.7750
    c: tl.constexpr = 2.0315

    # TODO: implement tiled persistent NS iteration
    # For now, this is a placeholder showing the intended structure
    pass


def fused_muon_ns(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Fused Newton-Schulz orthogonalization for Muon optimizer.

    Drop-in replacement for zeropower_via_newtonschulz5().

    Args:
        G: Gradient matrix (2D, any shape)
        steps: Number of NS iterations (default 5)
        eps: Numerical stability epsilon

    Returns:
        Approximately orthogonalized matrix (same shape as G)
    """
    # TODO: dispatch to fused Triton kernel
    # Fallback to reference implementation for now
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X
