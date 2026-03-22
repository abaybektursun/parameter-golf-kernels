"""Tests for Polar Express batched orthogonalization."""
import pytest
import torch

from pgolf_kernels.polar_express import polar_express, POLAR_COEFFS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
class TestPolarExpress:

    def test_convergence_square(self):
        """After 5 steps on square matrices, X @ X.T should be close to identity."""
        G = torch.randn(11, 512, 512, device="cuda", dtype=torch.bfloat16)
        X = polar_express(G, steps=5)

        # X @ X.T should approximate identity
        I = torch.eye(512, device="cuda", dtype=torch.bfloat16)
        for i in range(11):
            product = X[i] @ X[i].mT
            err = (product - I).norm() / I.norm()
            assert err < 0.25, f"Matrix {i}: relative error {err:.4f} > 0.25"

    def test_convergence_rectangular(self):
        """Rectangular (256, 512) matrices also converge."""
        G = torch.randn(22, 256, 512, device="cuda", dtype=torch.bfloat16)
        X = polar_express(G, steps=5)

        # X @ X.T should approximate identity (256x256)
        I = torch.eye(256, device="cuda", dtype=torch.bfloat16)
        for i in range(22):
            product = X[i] @ X[i].mT
            err = (product - I).norm() / I.norm()
            assert err < 0.25, f"Matrix {i}: relative error {err:.4f} > 0.25"

    def test_batched_equals_unbatched(self):
        """Processing a batch should give bitwise-identical results to per-slice."""
        G = torch.randn(8, 64, 64, device="cuda", dtype=torch.bfloat16)

        batched = polar_express(G, steps=5)

        for i in range(8):
            single = polar_express(G[i], steps=5)  # 2D input
            assert torch.equal(batched[i], single), f"Mismatch at slice {i}"

    def test_all_bank_shapes(self):
        """All 4 bank shapes run without error."""
        shapes = [
            (22, 512, 512),   # qo bank
            (22, 256, 512),   # kv bank
            (11, 1536, 512),  # mlp_up (triggers transpose)
            (11, 512, 1536),  # mlp_down (no transpose)
        ]
        for shape in shapes:
            G = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            X = polar_express(G, steps=5)
            assert X.shape == shape, f"Shape mismatch: {X.shape} != {shape}"

    def test_conditional_transpose(self):
        """(1536, 512) triggers the transpose path; output shape is preserved."""
        G = torch.randn(11, 1536, 512, device="cuda", dtype=torch.bfloat16)
        X = polar_express(G, steps=5)
        assert X.shape == (11, 1536, 512)

        # After transpose back, X.T @ X should be close to identity (512x512)
        I = torch.eye(512, device="cuda", dtype=torch.bfloat16)
        product = X[0].mT @ X[0]
        err = (product - I).norm() / I.norm()
        assert err < 0.25, f"Transpose path: relative error {err:.4f} > 0.25"

    def test_2d_input(self):
        """2D input (M, N) works and returns 2D output."""
        G = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        X = polar_express(G, steps=5)
        assert X.ndim == 2
        assert X.shape == (512, 512)

    def test_fewer_steps(self):
        """Steps 1-4 run without error (lower quality but valid)."""
        G = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16)
        for s in range(1, 5):
            X = polar_express(G, steps=s)
            assert X.shape == (4, 64, 64)

    def test_beats_standard_ns(self):
        """Polar Express converges tighter than standard Newton-Schulz."""
        G = torch.randn(4, 512, 512, device="cuda", dtype=torch.bfloat16)
        I = torch.eye(512, device="cuda", dtype=torch.bfloat16)

        X_pe = polar_express(G, steps=5)

        # Standard NS reference
        a, b, c = 3.4445, -4.7750, 2.0315
        X_ns = G / (G.norm(dim=(-2, -1), keepdim=True) + 1e-7)
        for _ in range(5):
            A = X_ns @ X_ns.mT
            B = b * A + c * (A @ A)
            X_ns = a * X_ns + B @ X_ns

        for i in range(4):
            pe_err = (X_pe[i] @ X_pe[i].mT - I).norm()
            ns_err = (X_ns[i] @ X_ns[i].mT - I).norm()
            assert pe_err < ns_err, f"Matrix {i}: PE {pe_err:.4f} >= NS {ns_err:.4f}"

    def test_coefficients_count(self):
        """We have exactly 5 coefficient triples."""
        assert len(POLAR_COEFFS) == 5
        for a, b, c in POLAR_COEFFS:
            assert isinstance(a, float)
            assert isinstance(b, float)
            assert isinstance(c, float)
