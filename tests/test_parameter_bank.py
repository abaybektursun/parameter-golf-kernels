"""Tests for parameter bank creation and gradient flow."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from pgolf_kernels.parameter_bank import create_banks


class TestCreateBanks:

    def test_shapes(self):
        """Bank shapes match the 11-layer, 512-dim, 8-head, 4-KV-head architecture."""
        banks = create_banks(n_layers=11, dim=512, n_kv_heads=4, n_heads=8)

        assert banks["qo"].shape == (22, 512, 512)
        assert banks["kv"].shape == (22, 256, 512)
        assert banks["mlp_up"].shape == (11, 1536, 512)
        assert banks["mlp_down"].shape == (11, 512, 1536)

    def test_all_are_parameters(self):
        """All returned values are nn.Parameter."""
        banks = create_banks(n_layers=4, dim=64, n_kv_heads=2, n_heads=4)
        for name, bank in banks.items():
            assert isinstance(bank, nn.Parameter), f"{name} is not nn.Parameter"
            assert bank.requires_grad

    def test_different_configs(self):
        """Works with non-default configs."""
        banks = create_banks(n_layers=6, dim=256, n_kv_heads=2, n_heads=8, mlp_mult=4)
        assert banks["qo"].shape == (12, 256, 256)
        assert banks["kv"].shape == (12, 64, 256)  # head_dim=32, 2 kv heads
        assert banks["mlp_up"].shape == (6, 1024, 256)
        assert banks["mlp_down"].shape == (6, 256, 1024)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
class TestBankForward:

    def test_linear_matches_standalone(self):
        """F.linear(x, bank[i]) matches nn.Linear with same weights."""
        device = "cuda"
        banks = create_banks(n_layers=2, dim=64, n_kv_heads=2, n_heads=4)
        bank = banks["qo"].to(device)
        nn.init.normal_(bank)

        x = torch.randn(4, 64, device=device)

        # Bank access
        out_bank = F.linear(x, bank[0])

        # Standalone nn.Linear with same weight
        linear = nn.Linear(64, 64, bias=False, device=device)
        linear.weight.data.copy_(bank[0])
        out_linear = linear(x)

        assert torch.allclose(out_bank, out_linear, atol=1e-6)

    def test_gradient_shape(self):
        """bank.grad has the full 3D shape after backward."""
        device = "cuda"
        bank = nn.Parameter(torch.randn(4, 32, 32, device=device))
        x = torch.randn(8, 32, device=device)

        # Use all slices
        out = sum(F.linear(x, bank[i]) for i in range(4))
        out.sum().backward()

        assert bank.grad is not None
        assert bank.grad.shape == (4, 32, 32)

    def test_gradient_correctness(self):
        """Gradients through bank[i] match nn.Linear gradients."""
        device = "cuda"
        bank = nn.Parameter(torch.randn(2, 16, 16, device=device))
        x = torch.randn(4, 16, device=device)

        # Forward + backward through bank
        out = F.linear(x, bank[0])
        out.sum().backward()
        bank_grad_0 = bank.grad[0].clone()

        # Forward + backward through standalone linear
        w = nn.Parameter(bank.data[0].clone())
        out2 = F.linear(x, w)
        out2.sum().backward()

        assert torch.allclose(bank_grad_0, w.grad, atol=1e-6)

    def test_contiguous_slices(self):
        """bank[i] returns a contiguous tensor (important for cuBLAS)."""
        bank = nn.Parameter(torch.randn(4, 32, 32))
        for i in range(4):
            assert bank[i].is_contiguous()
