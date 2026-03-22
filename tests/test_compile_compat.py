"""Phase 0 gate: torch.compile compatibility with 3D parameter banks.

Run this FIRST. If any test fails, the Parameter Banking plan needs redesign.
Requires GPU.
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Test 1: F.linear(x, bank[i]) compiles with fullgraph=True
# ---------------------------------------------------------------------------
class BankedModel(nn.Module):
    def __init__(self, n_layers: int, dim: int):
        super().__init__()
        self.bank = nn.Parameter(torch.randn(n_layers, dim, dim))
        self.n_layers = n_layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.n_layers):
            x = F.linear(x, self.bank[i])
        return x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_bank_indexing_compiles():
    """F.linear(x, bank[i]) with 3D nn.Parameter compiles fullgraph=True."""
    device = "cuda"
    model = BankedModel(n_layers=4, dim=8).to(device).bfloat16()
    compiled = torch.compile(model, fullgraph=True)

    x = torch.randn(2, 8, device=device, dtype=torch.bfloat16)
    out = compiled(x)
    assert out.shape == (2, 8)

    # backward works through compiled graph
    out.sum().backward()
    assert model.bank.grad is not None
    assert model.bank.grad.shape == (4, 8, 8)


# ---------------------------------------------------------------------------
# Test 2: batched bmm with per-iteration coefficients compiles
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_batched_ns_compiles():
    """Batched Newton-Schulz-style iteration compiles fullgraph=True."""
    COEFFS = (
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
    )

    def batched_ns(G: torch.Tensor, steps: int = 2) -> torch.Tensor:
        X = G / (G.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for i in range(steps):
            a, b, c = COEFFS[i]
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        return X

    compiled = torch.compile(batched_ns, fullgraph=True)
    G = torch.randn(4, 8, 8, device="cuda", dtype=torch.bfloat16)
    X = compiled(G)
    assert X.shape == (4, 8, 8)
    assert X.dtype == torch.bfloat16
