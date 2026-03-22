# Parameter Banking + Polar Express: Optimizer Results

**Status: IMPLEMENTED AND VERIFIED on H100 NVL (PyTorch 2.6, CUDA 12.6)**

## The Problem

PR #315's optimizer runs 66 individual compiled Newton-Schulz calls on tiny matrices ((512,512), (256,512), etc.) using <1% of H100 compute capacity. Each call is a separate kernel launch — the GPU spends more time on scheduling overhead than actual math.

## The Solution

1. **Parameter Banking** — store all same-shaped weights as contiguous 3D tensors (4 banks instead of 66 separate matrices)
2. **Polar Express** — replace fixed Newton-Schulz coefficients with per-iteration minimax-optimal polynomials (arXiv:2505.16932)
3. **Fused EMA** — parameter update + EMA in 2 ops (Inductor fuses if compiled)

## Benchmark Results (H100 NVL)

| Approach | Time | Speedup |
|----------|------|---------|
| PR #315: 66 individual compiled NS (1 GPU) | 19.70 ms | baseline |
| PR #315: 8 matrices/GPU (8× distributed) + all_reduce | ~4.2 ms | 4.7× |
| **Ours: 4 batched Polar Express (compiled, 1 GPU, all 66 matrices)** | **1.31 ms** | **15.0×** |

**Our single GPU doing all 66 matrices (1.31ms) is faster than PR #315's single GPU doing just its 8-matrix share (2.72ms).** Banking eliminates the need for distributed optimizer entirely.

### Per-Bank Breakdown

| Bank | Shape | Time |
|------|-------|------|
| `bank_qo` (Q + Out projections) | (22, 512, 512) | 0.348 ms |
| `bank_kv` (K + V projections) | (22, 256, 512) | 0.246 ms |
| `bank_mlp_up` (MLP up) | (11, 1536, 512) | 0.443 ms |
| `bank_mlp_down` (MLP down) | (11, 512, 1536) | 0.409 ms |
| **Total** | **66 matrices** | **1.31 ms** |

### Convergence Quality

| Method | Relative error (‖X·Xᵀ − I‖_F / ‖I‖_F) |
|--------|-------------------------------------------|
| Standard NS (a=3.4445, b=−4.7750, c=2.0315) | 0.32 |
| **Polar Express (minimax-optimal per-iteration)** | **0.21** |

35% tighter orthogonalization in BF16, same 5 iterations, same matmul structure.

## What `torch.compile` Does

Compiling `polar_express` with `fullgraph=True` gives a 1.58× speedup (2.09ms → 1.31ms). Inductor fuses the scalar multiplies between bmm calls into epilogues — no separate elementwise kernels.

## Bank Layout

```
bank_qo:       (22, 512, 512)    Q[0:11], Out[11:22]
bank_kv:       (22, 256, 512)    K[0:11], V[11:22]
bank_mlp_up:   (11, 1536, 512)   MLP up projections
bank_mlp_down: (11, 512, 1536)   MLP down projections
```

Forward: `F.linear(x, bank_qo[i])` for Q, `F.linear(x, bank_qo[11+i])` for Out, etc. Verified compatible with `torch.compile(fullgraph=True)`.

## Polar Express Coefficients

Per-iteration minimax-optimal (l=1e-3, u=1, T=5) with BF16 safety factor (÷1.01, ÷1.01³, ÷1.01⁵):

| Iter | a | b | c |
|------|---------|----------|----------|
| 1 | 8.12392 | −22.2277 | 15.6607 |
| 2 | 4.02665 | −2.7772 | 0.4932 |
| 3 | 3.87475 | −2.7406 | 0.4994 |
| 4 | 3.27328 | −2.3590 | 0.4633 |
| 5 | 2.28121 | −1.5943 | 0.3814 |

Same iteration structure as standard NS: `A = X @ X.mT; B = b*A + c*(A@A); X = a*X + B@X`

## Integration

```python
import pgolf_kernels

# Create banks (replaces 66 separate nn.Linear layers)
banks = pgolf_kernels.create_banks(n_layers=11, dim=512, n_kv_heads=4, n_heads=8)

# Create optimizer state
states = {name: pgolf_kernels.create_muon_state(b) for name, b in banks.items()}

# Training loop — 4 calls replace the entire Muon optimizer
for name, bank in banks.items():
    mom, ema = states[name]
    pgolf_kernels.banked_muon_step(bank, mom, ema, lr=current_lr)
```

## Test Suite

26/26 tests passing (`pytest tests/ -v`):
- `test_compile_compat.py` — torch.compile fullgraph gate (2 tests)
- `test_polar_express.py` — convergence, batched=unbatched, all shapes, beats-NS proof (9 tests)
- `test_parameter_bank.py` — shapes, forward correctness, gradient flow (7 tests)
- `test_banked_muon.py` — smoke, EMA, momentum, scale correction, stability (8 tests)

## What This Unlocks

**Parallel Muon** (arXiv:2511.07464) requires contiguous parameter banks to shard across ranks. With banking done, each GPU would process ~8 matrices as a *batched* operation (~0.2ms) + async all_gather, pushing the optimizer below 0.5ms.

## Files

| File | Lines | What |
|------|-------|------|
| `pgolf_kernels/polar_express.py` | 58 | Batched Polar Express function |
| `pgolf_kernels/parameter_bank.py` | 37 | `create_banks()` factory |
| `pgolf_kernels/fused_ema.py` | 16 | Fused step + EMA |
| `pgolf_kernels/banked_muon.py` | 56 | `banked_muon_step()` optimizer |
| `bench/bench_vs_pr315.py` | 88 | Benchmark script |
