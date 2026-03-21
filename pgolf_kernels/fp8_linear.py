"""
P0 — FP8 Forward Pass with Static Scaling

H100 NVL: 1,670 TFLOPS FP8 vs 835 BF16. 2x forward GEMM throughput.
Current cuBLAS BF16 hits only 45-56% peak. FP8 at same utilization = ~2x.
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def fp8_linear_forward(x: Tensor, weight: Tensor, x_scale: float = 1.0, w_scale: float = 1.0) -> Tensor:
    """
    FP8 matrix multiply using torch._scaled_mm.

    Args:
        x: input (*, K) in bf16
        weight: weight (N, K) in bf16
        x_scale: static scale for input
        w_scale: static scale for weight

    Returns:
        output (*, N) in bf16
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])

    # Scale and cast to FP8 E4M3
    x_fp8 = (x_2d / x_scale).to(torch.float8_e4m3fn)
    w_fp8 = (weight / w_scale).to(torch.float8_e4m3fn)

    # Scaled matmul on Tensor Cores — FP8 path
    out = torch._scaled_mm(
        x_fp8,
        w_fp8.t(),
        scale_a=torch.tensor(x_scale, device=x.device),
        scale_b=torch.tensor(w_scale, device=x.device),
        out_dtype=torch.bfloat16,
    )

    return out.reshape(*orig_shape[:-1], weight.shape[0])


def benchmark_fp8_vs_bf16():
    """Benchmark FP8 vs BF16 for all Parameter Golf GEMM shapes."""
    import time

    device = "cuda"
    shapes = [
        ("Q/Out proj", 98304, 512, 512),
        ("K/V proj", 98304, 512, 256),
        ("MLP up", 98304, 512, 1536),
        ("MLP down", 98304, 1536, 512),
        ("LM head", 98304, 512, 1024),
    ]

    H100_NVL_BF16 = 835
    H100_NVL_FP8 = 1670

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"\n{'Name':<15} {'BF16 ms':>8} {'FP8 ms':>8} {'Speedup':>8} {'BF16 TF':>8} {'FP8 TF':>8} {'BF16 %pk':>8} {'FP8 %pk':>8}")
    print("-" * 80)

    for name, M, K, N in shapes:
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=device, dtype=torch.bfloat16)
        flops = 2 * M * K * N

        # BF16 baseline
        for _ in range(5):
            F.linear(x, w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            F.linear(x, w)
        torch.cuda.synchronize()
        bf16_ms = (time.perf_counter() - t0) / 50 * 1000

        # FP8
        x_scale = x.abs().max().item() / 448.0
        w_scale = w.abs().max().item() / 448.0
        x_fp8 = (x / x_scale).to(torch.float8_e4m3fn)
        w_fp8 = (w / w_scale).to(torch.float8_e4m3fn)
        sa = torch.tensor(x_scale, device=device)
        sb = torch.tensor(w_scale, device=device)

        for _ in range(5):
            torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        fp8_ms = (time.perf_counter() - t0) / 50 * 1000

        bf16_tf = flops / bf16_ms / 1e9
        fp8_tf = flops / fp8_ms / 1e9
        speedup = bf16_ms / fp8_ms

        print(f"{name:<15} {bf16_ms:>7.3f} {fp8_ms:>7.3f} {speedup:>7.2f}x {bf16_tf:>7.0f} {fp8_tf:>7.0f} {bf16_tf/H100_NVL_BF16*100:>7.1f}% {fp8_tf/H100_NVL_FP8*100:>7.1f}%")


if __name__ == "__main__":
    benchmark_fp8_vs_bf16()
