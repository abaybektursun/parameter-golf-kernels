"""Polar Express: Minimax-optimal batched orthogonalization (arXiv:2505.16932).

Replaces the standard quintic Newton-Schulz iteration in Muon optimizer.
Same structure (matrix-matrix multiplies only), but per-iteration minimax-optimal
coefficients guarantee worst-case optimal convergence in BF16.
"""
import torch

# Pre-computed minimax-optimal coefficients for l=1e-3, u=1, T=5.
# From arXiv:2505.16932 Table (equation 17).
# BF16 safety factor applied: a/1.01, b/1.01^3, c/1.01^5.
_S1 = 1.01
_S3 = 1.01 ** 3   # 1.030301
_S5 = 1.01 ** 5   # 1.0510100501

POLAR_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.20516 / _S1, -22.90193 / _S3, 16.46072 / _S5),
    (4.06692 / _S1,  -2.86128 / _S3,  0.51838 / _S5),
    (3.91349 / _S1,  -2.82425 / _S3,  0.52485 / _S5),
    (3.30601 / _S1,  -2.43023 / _S3,  0.48695 / _S5),
    (2.30402 / _S1,  -1.64272 / _S3,  0.40091 / _S5),
)


def polar_express(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched minimax-optimal orthogonalization.

    Computes an approximation to the polar factor of each matrix in G.
    Equivalent to zeropower_via_newtonschulz5 but with better convergence.

    Args:
        G: (B, M, N) or (M, N) gradient tensor.
        steps: Number of iterations (1-5).

    Returns:
        X: Same shape as G. Approximation to U of the polar decomposition G = U @ H.
    """
    assert 1 <= steps <= len(POLAR_COEFFS)

    was_2d = G.ndim == 2
    if was_2d:
        G = G.unsqueeze(0)

    X = G.bfloat16()

    # Ensure the smaller dimension is rows (fewer matmul FLOPs for A = X @ X.mT)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT

    # Normalize each matrix to spectral norm <= 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)

    # Minimax-optimal iterations
    for i in range(steps):
        a, b, c = POLAR_COEFFS[i]
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT

    if was_2d:
        X = X.squeeze(0)

    return X
