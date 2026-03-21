"""
P0 — FP8 Forward Pass with Static Unit Scaling

THE SINGLE BIGGEST WIN: H100 does 1,979 TFLOPS in FP8 vs 990 in BF16.
Forward GEMMs nearly halve in time. ~12-15ms savings per step.

Approach: Static unit scaling (arXiv:2502.05967) — no dynamic per-tensor
amax tracking, no CPU synchronization overhead. Pre-divide inputs by a
static scale before casting to float8_e4m3fn, then use torch._scaled_mm
which handles inverse scaling inside the Tensor Core.

relu^2 safety: The squaring can produce large values that exceed FP8 E4M3
range (+-448). Solution: fuse relu^2 into a Triton kernel that processes
in higher precision within SRAM, then scales and writes back to FP8.

Forward: FP8 via torch._scaled_mm
Backward: stays BF16 for gradient precision
Orthogonal to Late QAT (QAT replaces FP8 scaling only in final 4% of steps)

Pattern from modded-nanogpt CastedLinearT:
    x_scaled = x / x_s
    x_fp8 = x_scaled.to(torch.float8_e4m3fn)
    out = torch._scaled_mm(x_fp8, w_fp8, scale_a=x_s, scale_b=w_s)

Owner: TBD
Est. savings: 12-15ms/step
"""
