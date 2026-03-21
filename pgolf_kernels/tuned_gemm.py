"""
K2: GEMM tuning for Parameter Golf shapes.

APPROACH: Profile first, optimize second.

torch.compile already dispatches to cuBLAS, which is excellent on H100
for our large forward/backward shapes. Custom kernels are only worth it
if profiling shows cuBLAS is below ~80% of H100 peak TFLOPS for a
specific shape.

Forward GEMM shapes (per GPU, B*T=98304, 11 layers):
  (98304, 512) x (512, 512)    — Q proj, output proj (22 fwd, 44 bwd)
  (98304, 512) x (512, 256)    — K proj, V proj (22 fwd, 44 bwd)
  (98304, 512) x (512, 1536)   — MLP up (11 fwd, 22 bwd) [HOTTEST]
  (98304, 1536) x (1536, 512)  — MLP down (11 fwd, 22 bwd) [HOTTEST]
  (98304, 512) x (512, 1024)   — LM head (1 fwd, 2 bwd)
  (98304, 128) x (128, 512)    — Bigram proj (1 fwd, 2 bwd)

Muon NS shapes are SMALL and latency-bound — solved by batching (K1),
not by kernel tuning.

Tuning options (in order of effort):
  1. torch.cuda.tunable_op — cuBLAS algorithm selector (zero code)
  2. CUTLASS 3.x with Hopper TMA — for specific hot shapes
  3. Triton — benchmark against cuBLAS per-shape (often loses for compute-bound)
"""

import torch
from torch import Tensor

# Shape registry: maps (M_range, K, N) to tuning status
# Populated by bench/bench_gemm.py profiling runs
TUNED_SHAPES: dict[tuple[int, int, int], str] = {}


def tuned_linear(input: Tensor, weight: Tensor) -> Tensor:
    """
    Drop-in replacement for F.linear that uses tuned GEMM if available.

    Falls back to torch.mm (which torch.compile routes to cuBLAS).
    Only replace with custom kernel if profiling proves cuBLAS is suboptimal.
    """
    # TODO: check TUNED_SHAPES registry, dispatch to custom kernel if tuned
    # For now: pass through to PyTorch (cuBLAS via compile)
    return torch.mm(input, weight.T) if input.dim() == 2 else torch.nn.functional.linear(input, weight)
