"""
Benchmark tuned GEMMs against cuBLAS for all 7 Parameter Golf shapes.

Usage:
    python bench/bench_gemm.py              # benchmark all shapes
    python bench/bench_gemm.py --shape G3   # benchmark specific shape

Requires H100 GPU.
"""

import argparse
import time

import torch

# The 7 exact shapes from Parameter Golf training
SHAPES = {
    "G1": (98304, 512, 512),    # Q proj, output proj (66/step)
    "G2": (98304, 512, 256),    # K proj, V proj (66/step)
    "G3": (98304, 512, 1536),   # MLP up (33/step) [HOTTEST]
    "G4": (98304, 1536, 512),   # MLP down (33/step) [HOTTEST]
    "G5": (98304, 512, 1024),   # LM head (3/step)
    "G6": (512, 512, 512),      # Muon NS attn (330/step)
    "G7": (1536, 512, 1536),    # Muon NS MLP (330/step)
}


def bench_cublas(M, K, N, warmup=10, iters=100):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    for _ in range(warmup):
        torch.mm(a, b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.mm(a, b)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def bench_triton(M, K, N, warmup=10, iters=100):
    from pgolf_kernels.tuned_gemm import tuned_mm
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    for _ in range(warmup):
        tuned_mm(a, b)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        tuned_mm(a, b)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", type=str, default=None, help="Specific shape ID (G1-G7)")
    args = parser.parse_args()

    shapes = {args.shape: SHAPES[args.shape]} if args.shape else SHAPES

    print(f"{'Shape':>5} {'(M, K, N)':>25} {'cuBLAS (ms)':>12} {'Triton (ms)':>12} {'Speedup':>8} {'Calls/step':>10}")
    print("-" * 80)

    for name, (M, K, N) in shapes.items():
        cublas_ms = bench_cublas(M, K, N)
        triton_ms = bench_triton(M, K, N)
        speedup = cublas_ms / triton_ms
        calls = {"G1": 66, "G2": 66, "G3": 33, "G4": 33, "G5": 3, "G6": 330, "G7": 330}[name]
        print(f"{name:>5} {str((M,K,N)):>25} {cublas_ms:>11.4f} {triton_ms:>11.4f} {speedup:>7.3f}x {calls:>10}")


if __name__ == "__main__":
    main()
