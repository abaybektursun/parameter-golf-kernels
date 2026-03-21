# parameter-golf-kernels

Custom H100-tuned kernel library for the [Parameter Golf](https://github.com/openai/parameter-golf) challenge.

**Goal:** Maximize training steps in 600 seconds for an 11-layer, 512-dim transformer on 8×H100 SXM. Current baseline: ~7,100 steps at ~85ms/step. Target: ~9,200 steps at ~65ms/step (30% more training = ~0.01-0.02 BPB improvement).

## Architecture

The library provides drop-in replacements for the hot path of `train_gpt.py`. Every kernel is tuned for the EXACT tensor shapes and hardware configuration of the competition:

- **8×H100 SXM** (80GB HBM3, 900 GB/s NVLink)
- **B×T = 98,304** per GPU (786K batch / 8 GPUs, seq_len=2048)
- **Model: 512 dim, 8 heads, 4 KV heads, MLP 3×1536, 11 layers**
- **BF16 training, FP32 EMA, Int6 QAT export**

## Components

Each component is independent — engineers can work in parallel.

| Component | Abstraction | Priority | Est. Savings |
|-----------|-------------|----------|-------------|
| [K1: Tuned GEMMs](#k1-tuned-gemms) | Triton (→ CUTLASS upgrade) | P0 | ~8ms/step |
| [K2: Fused Muon NS](#k2-fused-muon-newton-schulz) | Triton | P0 | ~5ms/step |
| [K3: Fused Elementwise](#k3-fused-elementwise-chains) | Triton | P1 | ~3ms/step |
| [K4: Fused Loss](#k4-fused-cross-entropy) | Triton | P1 | ~1ms/step |
| [K5: Training Loop](#k5-c-training-loop) | C++ / libtorch | P2 | ~4ms/step |
| [K6: Comm Overlap](#k6-ddp-backward-overlap) | Python + NCCL | P2 | ~2ms/step |
| [K7: FP8 Forward](#k7-fp8-forward-pass) | Triton + Transformer Engine | P3 (risky) | ~15ms/step |

**Not custom (use existing):**
- Flash Attention 3 — use Tri Dao's Hopper-optimized implementation as-is
- NCCL — use as-is, just schedule overlap
- Data loading — already <1ms, not worth optimizing

---

## K1: Tuned GEMMs

**Owner:** TBD | **Abstraction:** Triton (with optional CUTLASS 3.x upgrade path)

The model executes ~860 GEMMs per training step across only **7 unique shapes**. Generic cuBLAS handles any shape; we tune for exactly these.

### Shapes (per GPU, B×T=98304)

| ID | Shape (M, K) × (K, N) | Forward/step | Backward/step | Muon NS/step | Total/step |
|----|----------------------|-------------|--------------|-------------|-----------|
| G1 | (98304, 512) × (512, 512) | 22 | 44 | — | 66 |
| G2 | (98304, 512) × (512, 256) | 22 | 44 | — | 66 |
| G3 | **(98304, 512) × (512, 1536)** | 11 | 22 | — | 33 |
| G4 | **(98304, 1536) × (1536, 512)** | 11 | 22 | — | 33 |
| G5 | (98304, 512) × (512, 1024) | 1 | 2 | — | 3 |
| G6 | (512, 512) × (512, 512) | — | — | 330 | 330 |
| G7 | (1536, 512) × (512, 1536) | — | — | 330 | 330 |

**G3 and G4 are the hottest** — largest matrices, 33 calls each. G6/G7 are small but called 330 times (Muon NS).

### Implementation Plan

1. Write Triton GEMM kernels with `tl.dot` for each shape
2. Use `triton.autotune` with a grid of `BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps` configs tuned on H100
3. Benchmark against `torch.mm` / cuBLAS for each shape
4. If Triton is >5% slower than cuBLAS on G3/G4: implement CUTLASS 3.x versions using TMA + warp-group MMA

### Interface

```python
from pgolf_kernels import tuned_mm

# Drop-in replacement for torch.mm / F.linear
out = tuned_mm(input, weight)  # auto-selects kernel by shape
```

### Success Metric
Each kernel must be **≥cuBLAS speed** on H100 SXM for the exact shape. Target: 5-15% faster than cuBLAS on G3/G4.

---

## K2: Fused Muon Newton-Schulz

**Owner:** TBD | **Abstraction:** Triton

Muon's optimizer step runs a 5-iteration Newton-Schulz loop per 2D parameter matrix. Currently this is 15 separate kernel launches per parameter (3 GEMMs × 5 iterations), totaling ~330 launches per step. The launch overhead alone is ~3-5ms.

### Current Code (from train_gpt.py)
```python
def zeropower_via_newtonschulz5(G, steps=10, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps
    if transposed: X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X
```

### Optimization Strategy

Fuse the entire 5-step loop into a **single persistent Triton kernel** that:
1. Loads G into shared memory once
2. Runs all 5 iterations keeping intermediates in SRAM
3. Writes the final result once

For the 512×512 attention matrices, the entire matrix fits in H100 shared memory (512×512×2 = 512KB, H100 has 228KB shared per SM — need 3 SMs or tiled approach). For 1536×512 MLP matrices, use tiled persistent kernel.

### Interface
```python
from pgolf_kernels import fused_muon_ns

# Replaces zeropower_via_newtonschulz5
orthogonalized = fused_muon_ns(gradient, steps=5)
```

### Success Metric
330 kernel launches → ~22 launches (one per unique parameter matrix). Target: 5ms → <1ms.

---

## K3: Fused Elementwise Chains

**Owner:** TBD | **Abstraction:** Triton

The forward/backward pass launches ~50 tiny elementwise kernels per step. Each one is memory-bandwidth-bound — the actual compute is trivial, but each launch reads/writes the full (98304, 512) activation tensor from HBM. Fusing N consecutive elementwise ops into 1 kernel gives ~N× reduction in HBM traffic.

### Fusion Groups

**Group A: Pre-Attention (per layer)**
Fuse into 1 kernel: RMSNorm → LN Scale (1/√(l+1)) → Q/K RMSNorm → Q gain → Partial RoPE (16 dims)

**Group B: Post-Attention (per layer, last 4 layers)**
Fuse into 1 kernel: XSA projection → residual add → attn_scale → resid_mix(x, x0)

**Group C: Post-MLP (per layer)**
Fuse into 1 kernel: relu² → residual add → mlp_scale → SmearGate

**Group D: Loss**
Fuse into 1 kernel: logit softcap(30.0) → cross-entropy forward → backward

### Interface
```python
from pgolf_kernels import fused_pre_attn, fused_post_attn, fused_post_mlp

x_normed, q_normed, k_normed = fused_pre_attn(x, x0, layer_idx, rope_cos, rope_sin, q_gain, ...)
x = fused_post_attn(x, attn_out, v, attn_scale, resid_mix, use_xsa=True)
x = fused_post_mlp(x, mlp_out, mlp_scale, smear_gate, x_prev)
```

### Success Metric
~50 elementwise kernel launches → ~15. Target: 3ms saved.

---

## K4: Fused Cross-Entropy

**Owner:** TBD | **Abstraction:** Triton

Standard PyTorch cross-entropy materializes the full (98304, 1024) logit tensor, applies softmax, computes log-probs, indexes. A fused kernel computes the loss in a single pass without materializing the softmax output:

1. Load logit row (1024 elements — fits in registers)
2. Apply softcap: `30 * tanh(x/30)`
3. Online softmax (numerically stable, single pass)
4. Index correct class, compute -log(p)
5. Write scalar loss

### Interface
```python
from pgolf_kernels import fused_cross_entropy_with_softcap

loss = fused_cross_entropy_with_softcap(logits, targets, softcap=30.0)
```

### Success Metric
Eliminate ~300MB of intermediate tensor allocation. Target: ~1ms saved + reduced memory pressure.

---

## K5: C++ Training Loop

**Owner:** TBD | **Abstraction:** C++ with libtorch / custom dispatcher

The Python training loop adds ~5ms/step of overhead from:
- Python interpreter dispatch
- PyTorch operator dispatch
- Autograd graph construction
- DDP hook callbacks
- Logging/bookkeeping

Replace the inner training loop (forward → backward → optimizer → EMA) with a compiled C++ function that calls our custom kernels directly via `torch::autograd` or raw CUDA streams.

### Approach
- Write as a `torch.utils.cpp_extension` that exposes a single `train_step()` function
- Internally dispatches all kernels on pre-allocated CUDA streams
- Returns only the scalar loss to Python for logging
- Keep the outer loop (data loading, wallclock check, SWA/export) in Python

### Interface
```python
from pgolf_kernels import CompiledTrainStep

step = CompiledTrainStep(model, optimizer_config)
loss = step(input_ids)  # entire forward+backward+optimizer in C++
```

### Success Metric
Python overhead: 5ms → <0.5ms. Target: ~4ms saved.

---

## K6: DDP Backward Overlap

**Owner:** TBD | **Abstraction:** Python + NCCL hooks

PyTorch DDP already overlaps gradient all-reduce with backward computation via bucketed communication. But the default bucketing isn't optimal for our specific model:

- 26.8M params total, ~107MB gradient buffer (FP32)
- 11 layers with known parameter sizes
- NVLink 900 GB/s can move the entire buffer in <0.2ms

### Optimization
1. Profile the default DDP bucket boundaries
2. Re-configure bucket sizes to align with layer boundaries (each layer's gradients are ready simultaneously)
3. Ensure the backward of layer N triggers the all-reduce of layer N+1's gradients immediately
4. Consider: gradient compression (FP16 all-reduce instead of FP32) if it doesn't hurt convergence

### Interface
Transparent — just configure DDP differently. No API change.

### Success Metric
Overlap ratio: measure how much communication is hidden behind computation. Target: ~2ms saved.

---

## K7: FP8 Forward Pass (Experimental)

**Owner:** TBD | **Abstraction:** Triton + Transformer Engine

H100 Tensor Cores do **1,979 TFLOPS in FP8** vs **990 TFLOPS in BF16** — a 2× speedup on GEMMs. If the forward pass can run in FP8 (with BF16 backward for gradient precision), we could nearly halve the forward GEMM time.

### Risk
FP8 training for language models is still evolving. The dynamic range of FP8 (E4M3: ±448, E5M2: ±57344) may not be sufficient for all activation ranges, especially with relu² which squares values. Quality impact is unknown for this specific architecture.

### Approach
1. Use NVIDIA Transformer Engine's FP8 recipe as starting point
2. Measure BPB impact on a single training run
3. If quality holds: implement FP8 GEMMs for forward pass only (backward stays BF16)
4. May need per-tensor dynamic scaling (amax tracking)

### Interface
```python
from pgolf_kernels import fp8_linear

# Drop-in replacement for nn.Linear forward
out = fp8_linear(input, weight, scale_input, scale_weight)
```

### Success Metric
Forward GEMMs: ~18ms → ~10ms. But ONLY if BPB impact is <0.002.

---

## Benchmarking

Every kernel must be benchmarked against the PyTorch/cuBLAS baseline on **H100 SXM** with the exact tensor shapes from training. We use a shared benchmarking harness:

```bash
# Benchmark all kernels
python bench/run_all.py --device h100

# Benchmark single kernel
python bench/bench_gemm.py --shape 98304,512,1536

# End-to-end step time comparison
python bench/bench_step.py --baseline train_gpt.py --custom pgolf_step.py
```

## Integration

The kernels integrate into the existing `train_gpt.py` via monkey-patching or drop-in replacement:

```python
# At the top of train_gpt.py:
try:
    import pgolf_kernels
    pgolf_kernels.patch_model(model)      # replaces nn.Linear forward/backward
    pgolf_kernels.patch_optimizer(optim)  # replaces Muon NS
    pgolf_kernels.patch_loss(loss_fn)     # replaces cross-entropy
except ImportError:
    pass  # fallback to standard PyTorch
```

## Dependencies

- PyTorch >= 2.4
- Triton >= 3.0
- CUDA >= 12.4
- Flash Attention 3 (flash-attn package)
- CUTLASS 3.x (optional, for K1 upgrade path)
- NCCL (bundled with PyTorch)
