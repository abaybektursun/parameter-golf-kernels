"""Benchmark: Our batched Polar Express vs PR #315 individual compiled NS."""
import torch
import time

device = "cuda"
torch.manual_seed(42)

from pgolf_kernels.polar_express import polar_express

# ============================================================
# PR #315 exact approach: compiled individual NS, 5 steps
# ============================================================
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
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

compiled_ns = torch.compile(zeropower_via_newtonschulz5, fullgraph=True, dynamic=False)

# PR #315 model weights: 11 layers x 6 projections = 66 matrices
weights = []
for _ in range(11):
    weights.append(torch.randn(512, 512, device=device, dtype=torch.bfloat16))   # Q
    weights.append(torch.randn(256, 512, device=device, dtype=torch.bfloat16))   # K
    weights.append(torch.randn(256, 512, device=device, dtype=torch.bfloat16))   # V
    weights.append(torch.randn(512, 512, device=device, dtype=torch.bfloat16))   # Out
    weights.append(torch.randn(1536, 512, device=device, dtype=torch.bfloat16))  # MLP up
    weights.append(torch.randn(512, 1536, device=device, dtype=torch.bfloat16))  # MLP down

N = 100

# Warmup compiled NS on each unique shape
for w in [weights[0], weights[1], weights[4], weights[5]]:
    for _ in range(5):
        compiled_ns(w, steps=5)
torch.cuda.synchronize()

# --- Benchmark: 66 individual compiled NS calls ---
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    for w in weights:
        compiled_ns(w, steps=5)
torch.cuda.synchronize()
t1 = time.perf_counter()
all66_ms = (t1 - t0) / N * 1000

# --- Benchmark: 8 matrices (1 GPU's share with 8 GPUs) ---
my_weights = weights[::8]  # every 8th = ~8 matrices
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(N):
    for w in my_weights:
        compiled_ns(w, steps=5)
torch.cuda.synchronize()
t1 = time.perf_counter()
per_gpu_ms = (t1 - t0) / N * 1000

# --- Benchmark: Our batched Polar Express ---
banks = {
    "qo":       torch.randn(22, 512, 512, device=device, dtype=torch.bfloat16),
    "kv":       torch.randn(22, 256, 512, device=device, dtype=torch.bfloat16),
    "mlp_up":   torch.randn(11, 1536, 512, device=device, dtype=torch.bfloat16),
    "mlp_down": torch.randn(11, 512, 1536, device=device, dtype=torch.bfloat16),
}
compiled_pe = torch.compile(polar_express, fullgraph=True, dynamic=False)
for _ in range(10):
    for g in banks.values():
        compiled_pe(g, steps=5)
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(N):
    for g in banks.values():
        compiled_pe(g, steps=5)
torch.cuda.synchronize()
t1 = time.perf_counter()
batched_ms = (t1 - t0) / N * 1000

print("=== PR #315 approach (compiled individual NS) ===")
print(f"  All 66 matrices (1 GPU):       {all66_ms:.2f} ms")
print(f"  8 matrices (per-GPU, 8x dist): {per_gpu_ms:.2f} ms")
print(f"  + all_reduce overhead:          ~1-2 ms (NCCL)")
print()
print("=== Ours (batched Polar Express, compiled) ===")
print(f"  4 batched calls (all 66 in banks): {batched_ms:.2f} ms")
print()
print(f"Speedup vs all-66:    {all66_ms / batched_ms:.1f}x")
print(f"Speedup vs per-GPU+allreduce: ~{(per_gpu_ms + 1.5) / batched_ms:.1f}x")
print(f"Savings vs per-GPU:   {per_gpu_ms + 1.5 - batched_ms:.2f} ms (incl ~1.5ms all_reduce est)")
