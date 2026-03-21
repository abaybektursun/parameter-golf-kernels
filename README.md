# parameter-golf-kernels

Custom H100-tuned kernel library for the [Parameter Golf](https://github.com/openai/parameter-golf) challenge.

**Goal:** Maximize training steps in 600 seconds for the SOTA transformer (PR #315) on 8×H100 SXM. Current: ~7,050 steps at ~85ms/step. Target: ~8,500+ steps at ~70ms/step.

**Important:** The training code uses `torch.compile(fullgraph=True)`. This already fuses most elementwise ops and eliminates Python dispatch overhead. Our custom kernels must either (a) integrate via `torch.library.custom_op` to be compile-compatible, or (b) target operations OUTSIDE the compiled graph (optimizer, communication, data loading).

## Target Architecture (PR #315, 1.1248 BPB)

Actual shapes verified from code. Run config: `NUM_LAYERS=11`, all other shapes fixed.

- **11 layers** (set via env var; code defaults to 9)
- 512 dim, 8 heads, 4 KV heads (GQA), head_dim=64
- 3× MLP (hidden=1536), relu² activation
- **U-Net skip**: 5 encoder layers, 6 decoder layers, 5 skip connections
- **SmearGate**: applied ONCE after embedding (not per-layer)
- **resid_mix**: applied at the START of each Block (before attention, not after)
- **LN Scale**: RMSNorm output multiplied by `1/sqrt(layer_idx + 1)` — a scalar multiply
- **XSA** on last 4 layers: projects out self-value component from attention output
- **Partial RoPE**: rotary embeddings on first `rope_dims` dims only (16 of 64 at runtime)
- **EMA** (β=0.997) every step in FP32 — replaces SWA
- **Late QAT**: Int6 STE activated only when lr_scale < 0.1 (~last 4% of training)
- Muon optimizer (5-step Newton-Schulz) + AdamW for 1D params
- Flash Attention 3
- Bigram hash (2048 buckets, 128-dim, with 128→512 projection)
- Logit softcap 30.0, tied FP16 embeddings, zstd-22 compression
- `torch.compile(fullgraph=True)` on model, eval, AND Newton-Schulz function

### Per-GPU Tensor Shapes (B×T = 98,304)

With `TRAIN_BATCH_TOKENS=786432 / 8 GPUs = 98304 tokens/GPU`, `seq_len=2048` → 48 sequences × 2048 = (48, 2048, 512) reshaped to (98304, 512) for linear layers.

---

## Actual GEMM Inventory (verified from code)

### Forward Pass GEMMs (per layer, 11 layers)

| Op | Input Shape | Weight Shape | Output Shape | Per Layer | Total Fwd |
|----|------------|-------------|-------------|-----------|-----------|
| Q proj (c_q) | (98304, 512) | (512, 512) | (98304, 512) | 1 | 11 |
| K proj (c_k) | (98304, 512) | (256, 512).T | (98304, 256) | 1 | 11 |
| V proj (c_v) | (98304, 512) | (256, 512).T | (98304, 256) | 1 | 11 |
| Out proj | (98304, 512) | (512, 512) | (98304, 512) | 1 | 11 |
| MLP up (fc) | (98304, 512) | (1536, 512).T | (98304, 1536) | 1 | 11 |
| MLP down (proj) | (98304, 1536) | (512, 1536).T | (98304, 512) | 1 | 11 |

Plus: LM head `F.linear(x, tok_emb.weight)` = (98304, 512) × (512, 1024) — 1 per step
Plus: Bigram proj (98304, 128) × (128, 512) — 1 per step

**Forward: 11×6 + 2 = 68 GEMMs**
**Backward: 2 × 68 = 136 GEMMs** (dL/dInput + dL/dWeight per forward GEMM)
**Total fwd+bwd: 204 GEMMs per step**

### Muon Newton-Schulz GEMMs

Per layer, 6 weight matrices get Muon NS (all 2D params in blocks):
- c_q.weight: (512, 512)
- c_k.weight: (256, 512) — NOTE: NS transposes when rows < cols
- c_v.weight: (256, 512)
- proj.weight: (512, 512)
- mlp.fc.weight: (1536, 512) — NS transposes to (512, 1536)
- mlp.proj.weight: (512, 1536)

11 layers × 6 = 66 matrices total. With 8 GPUs, each rank processes ~8 matrices.
Per matrix: 3 GEMMs × 5 iterations = 15 GEMMs.
**Per rank: ~8 × 15 = 120 Muon NS GEMMs** (small matrices, latency-bound).

NS GEMM shapes (3 distinct classes):
- (512, 512) class: Q, proj weights → NS GEMMs are (512,512)×(512,512)
- (256, 512) class: K, V weights → NS operates on (256,512), GEMMs are (256,256) and (256,512)
- (512, 1536) class: MLP weights → NS operates on (512,1536), GEMMs are (512,512) and (512,1536)

### Other Operations NOT in GEMM count
- Flash Attention 3: 11 forward + 11 backward = 22 calls
- RMSNorm: ~24 calls (2 per layer + embedding + final)
- XSA: 4 layers × (normalize + dot + subtract) — elementwise
- SmearGate: 1 call (at embedding)
- BigramHash: 1 hash + 1 embedding lookup
- Grad clipping: 1 global norm reduction + conditional scale
- U-Net skip: 5 weighted adds in decoder
- EMA update: 1 full pass over all params in FP32
- Muon momentum + WD: elementwise per 2D param
- Wallclock sync: 1 all-reduce scalar per step
- Muon gradient all-reduce: `dist.all_reduce(updates_flat)` — separate from DDP

---

## Components (Corrected)

| Component | Abstraction | Priority | Why | Est. Savings |
|-----------|-------------|----------|-----|-------------|
| [K1: Batched Muon NS](#k1-batched-muon-newton-schulz) | Triton / torch.compile | **P0** | 120 tiny latency-bound GEMMs → few large ones | ~5ms/step |
| [K2: Profiled GEMM Tuning](#k2-profiled-gemm-tuning) | cuBLAS tuning / CUTLASS | **P0** | Only pursue if profiling shows cuBLAS suboptimal | ~3-5ms/step |
| [K3: Fused Cross-Entropy](#k3-fused-cross-entropy-with-backward) | Triton + custom_op | **P1** | Eliminates 300MB intermediate, needs backward | ~1-2ms/step |
| [K4: FP8 Forward Pass](#k4-fp8-forward-pass) | Transformer Engine | **P1** | 2× TFLOPS on H100 — highest ceiling | ~10-15ms/step |
| [K5: Muon Comm Overlap](#k5-muon-communication-overlap) | NCCL scheduling | **P2** | Muon has its own all-reduce separate from DDP | ~1-2ms/step |
| [K6: Profile-Driven Fusion](#k6-profile-driven-fusion) | Triton + custom_op | **P2** | Only if torch.compile misses fusions | ~1-3ms/step |

**DROPPED from original plan:**
- ~~K3 Fused Elementwise~~ → `torch.compile(fullgraph=True)` already does this
- ~~K5 C++ Training Loop~~ → torch.compile eliminates Python dispatch; saves <0.5ms
- ~~K6 DDP Overlap~~ → gradient buffer is only ~55MB BF16, already hidden behind backward

---

## K1: Batched Muon Newton-Schulz

**Priority: P0** | **Owner:** TBD

This is the single biggest optimization opportunity.

### The Problem
Muon NS runs 5-step Newton-Schulz on each 2D weight matrix independently. Per rank, that's ~8 matrices × 15 GEMMs = 120 kernel launches on SMALL matrices (512×512 or smaller). These are **latency-bound** — the GPU is barely utilized. Kernel launch overhead alone is ~5-10μs each = ~1ms total, and the actual compute per GEMM is <1μs at peak throughput.

### The Solution: Batch by Shape
Group all same-shaped weight matrices and run them as a single batched GEMM:

```python
# Instead of:
for W in [c_q_0, c_q_1, ..., c_q_10, proj_0, proj_1, ..., proj_10]:  # 22 matrices
    X = newton_schulz(W.grad)  # 15 tiny GEMMs each = 330 kernel launches

# Do:
# Stack all (512,512) grads into one (22, 512, 512) tensor
batched_grads = torch.stack([W.grad for W in group_512x512])
batched_result = batched_newton_schulz(batched_grads)  # 15 batched GEMMs = 15 launches
```

With `torch.bmm`, the (22, 512, 512) batched GEMM actually utilizes the GPU properly.

### Shapes to Batch

| Group | Matrix Shape | Count (11 layers) | Batched Shape |
|-------|-------------|-------------------|---------------|
| A | (512, 512) | 22 (c_q + proj) | (22, 512, 512) |
| B | (256, 512) | 22 (c_k + c_v) | (22, 256, 512) |
| C | (512, 1536) | 22 (mlp.fc + mlp.proj) | (22, 512, 1536) |

With DDP (8 GPUs), each rank handles ~1/8 of these. So per rank: ~3 matrices per group.

### NOTE: torch.compile already compiles the NS function
`zeropower_via_newtonschulz5 = torch.compile(zeropower_via_newtonschulz5)` — the compiler already fuses elementwise ops within the loop. But it still launches separate GEMMs per matrix. Batching is orthogonal to and stacks with compile.

### Success Metric
120 kernel launches → ~15-20. Target: ~5ms saved per step.

---

## K2: Profiled GEMM Tuning

**Priority: P0** | **Owner:** TBD

### Approach: Profile First, Optimize Second

**Do NOT write custom GEMM kernels blindly.** torch.compile dispatches to cuBLAS, which is already excellent on H100 for our large shapes. The plan:

1. **Profile the compiled training step** with `torch.profiler` or Nsight Compute
2. Identify which specific GEMM shapes are below 80% of H100 peak TFLOPS
3. Only for those shapes: try `torch.cuda.tunable_op` (cuBLAS algorithm selector) first
4. If still slow: write CUTLASS 3.x kernels with Hopper TMA for those specific shapes
5. If Triton is attempted: benchmark against cuBLAS per-shape on H100 (Triton often loses for compute-bound GEMMs)

### Known Concern: Small Muon GEMMs
The NS GEMMs (512×512, 256×256) are too small for Tensor Core utilization. These are better solved by batching (K1), not by kernel tuning.

### Benchmark Harness
```bash
python bench/profile_step.py  # Full step profile with torch.profiler
python bench/bench_gemm.py    # Per-shape cuBLAS vs Triton comparison
```

---

## K3: Fused Cross-Entropy with Backward

**Priority: P1** | **Owner:** TBD

The cross-entropy computation materializes the full (98304, 1024) logit tensor after softcap. A fused kernel computes forward + backward in one pass per row.

**Critical: Must implement backward pass** (the original plan only had forward).
**Critical: Must register via `torch.library.custom_op`** for `torch.compile` compatibility.

```python
@torch.library.custom_op("pgolf::fused_ce_softcap", mutates_args=())
def fused_ce_softcap(logits: Tensor, targets: Tensor, softcap: float) -> Tensor:
    ...

@fused_ce_softcap.register_autograd
def fused_ce_softcap_backward(ctx, grad_output):
    ...
```

V=1024 fits entirely in registers (1024 × 4 bytes = 4KB). Forward: load row → softcap → online softmax → loss. Backward: load row → softcap → softmax → subtract one-hot → scale.

### Success Metric
Eliminate ~300MB intermediate tensor. Target: ~1-2ms saved + memory pressure reduction.

---

## K4: FP8 Forward Pass

**Priority: P1 (experimental)** | **Owner:** TBD

H100 does 1,979 TFLOPS in FP8 vs 990 in BF16. If the forward pass GEMMs can run in FP8 with BF16 backward, forward GEMM time roughly halves.

### Risk
- FP8 E4M3 has range ±448 — may not handle relu² outputs well (squares can be large)
- Per-tensor dynamic scaling (amax tracking) adds overhead
- Quality impact unknown for this specific architecture
- Late QAT already does Int6 fake-quant — interaction with FP8 training unclear

### Approach
1. Use NVIDIA Transformer Engine's FP8 recipe
2. Single training run comparison: FP8 forward + BF16 backward vs pure BF16
3. Measure BPB impact. Only proceed if delta < 0.002.

### Potential
Forward GEMMs: ~15ms → ~8ms. Biggest single opportunity if quality holds.

---

## K5: Muon Communication Overlap

**Priority: P2** | **Owner:** TBD

Muon does its own `dist.all_reduce(updates_flat, op=dist.ReduceOp.SUM)` separate from DDP's gradient sync. This is a synchronization point that could potentially overlap with other computation.

The Muon update flow:
1. Collect all 2D gradients
2. Flatten into one tensor
3. All-reduce across GPUs
4. Run Newton-Schulz per-matrix
5. Apply momentum + weight decay

Step 3 (all-reduce) could overlap with step 4 (NS computation) if pipelined by matrix group.

---

## K6: Profile-Driven Elementwise Fusion

**Priority: P2** | **Owner:** TBD

`torch.compile(fullgraph=True)` already fuses most elementwise chains via Inductor. This component only activates if profiling (K2) reveals that Inductor-generated kernels are suboptimal.

**Likely candidates for manual fusion (if needed):**
- XSA (normalize + dot product + subtract) — may not fuse well due to reduction ops
- BigramHash (integer hash + embedding lookup + projection) — mixed integer/float ops may confuse Inductor
- EMA update (FP32 multiply-add over all params) — runs outside the compiled graph

**Approach:** Profile first. If a specific fused op from Inductor is >2× slower than theoretical, write a Triton replacement registered via `torch.library.custom_op`.

---

## Profiling (Do This First)

Before implementing any kernel, profile the actual compiled training step:

```bash
# Full step profile
python bench/profile_step.py --script path/to/train_gpt.py --num_steps 10

# Output: per-kernel timing breakdown, memory allocation trace, GPU utilization
```

This tells us WHERE time actually goes with torch.compile active, instead of guessing.

---

## Correct Operation Sequence (Block.forward)

Verified from PR #315 code:

```
1. resid_mix: x = mix[0] * x + mix[1] * x0           ← FIRST (not after attention)
2. attn_norm: RMSNorm(x) * ln_scale_factor            ← LN Scale is a scalar multiply
3. Q,K,V projections: 3 GEMMs
4. Q,K RMSNorm
5. Partial RoPE (first rope_dims of head_dim)
6. Q gain scaling
7. Flash Attention 3
8. XSA (last 4 layers only): project out self-value
9. Output projection: 1 GEMM
10. Residual: x = x + attn_scale * attn_out
11. mlp_norm: RMSNorm(x) * ln_scale_factor
12. MLP up: 1 GEMM
13. relu²: relu(x).square()
14. MLP down: 1 GEMM
15. Residual: x = x + mlp_scale * mlp_out
```

SmearGate: applied ONCE at embedding level, not per-layer.
U-Net skip: weighted add happens between encoder/decoder phases.

---

## Dependencies

- PyTorch >= 2.4 (for torch.compile fullgraph + custom_op)
- Triton >= 3.0
- CUDA >= 12.4
- Flash Attention 3 (flash-attn package)
- CUTLASS 3.x (optional, for K2 upgrade path)
- NVIDIA Transformer Engine (optional, for K4 FP8)
