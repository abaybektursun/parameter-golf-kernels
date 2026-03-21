"""
P2 — Profile-Guided GEMM Tuning

DO NOT IMPLEMENT UNTIL profile_step.py has run on actual H100.

Only pursue for shapes where cuBLAS achieves < 650 TFLOPS (65% of H100 peak).
torch.compile with max-autotune already dispatches to cublasLt with
algorithm selection. Custom kernels only beat this for specific asymmetric
tall-skinny shapes.

Tuning options (in order of effort):
  1. torch.cuda.tunable_op — cuBLAS algorithm selector (zero code)
  2. CUTLASS 3.x with Hopper TMA + WGMMA Ping-Pong persistent kernels
  3. Triton TMA kernels (1.4-2.2x over cuBLAS for tall-skinny, per research)

Most likely candidate: (98304, 512) x (512, 1536) — the MLP up projection.
cuBLAS heuristics often select suboptimal split-K for this aspect ratio.

Owner: TBD
Est. savings: 3-5ms/step IF profiling shows need. Could be 0 if cuBLAS is fine.
"""
