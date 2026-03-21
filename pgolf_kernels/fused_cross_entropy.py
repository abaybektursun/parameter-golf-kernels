"""
K3: Fused cross-entropy with logit softcap — FORWARD AND BACKWARD.

Standard PyTorch path:
  1. Materialize full (98304, 1024) logit tensor after softcap
  2. F.cross_entropy internally: softmax + log + nll_loss
  3. Backward: recompute softmax, subtract one-hot, scale

Fused kernel path:
  1. Forward: load one row (1024 values), softcap in-register, online softmax, -log(p[target])
  2. Backward: load one row, softcap, softmax, subtract one-hot, chain rule through tanh

V=1024 fits in registers (1024 x 4 bytes = 4KB per row).
Saves ~300MB intermediate allocation.

CRITICAL: Must register via torch.library.custom_op for torch.compile compatibility.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _fused_ce_fwd_kernel(
    logits_ptr, targets_ptr, loss_ptr, max_logit_ptr,
    N, V,
    stride_n, stride_v,
    SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Forward: per-row softcapped cross-entropy."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V

    raw = tl.load(logits_ptr + row * stride_n + cols * stride_v, mask=mask, other=-float("inf"))

    # Softcap: SOFTCAP * tanh(raw / SOFTCAP)
    capped = SOFTCAP * tl.libdevice.tanh(raw / SOFTCAP)

    # Online softmax
    row_max = tl.max(capped, axis=0)
    shifted = capped - row_max
    exp_shifted = tl.exp(shifted)
    sum_exp = tl.sum(exp_shifted, axis=0)
    log_sum_exp = tl.log(sum_exp) + row_max

    # Target logit
    target = tl.load(targets_ptr + row)
    target_raw = tl.load(logits_ptr + row * stride_n + target * stride_v)
    target_capped = SOFTCAP * tl.libdevice.tanh(target_raw / SOFTCAP)

    loss = log_sum_exp - target_capped
    tl.store(loss_ptr + row, loss)
    tl.store(max_logit_ptr + row, row_max)  # save for backward


@triton.jit
def _fused_ce_bwd_kernel(
    logits_ptr, targets_ptr, grad_logits_ptr, max_logit_ptr,
    grad_output,
    N, V,
    stride_n, stride_v,
    SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Backward: d(loss)/d(logits) through softcap + softmax."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_V)
    mask = cols < V

    raw = tl.load(logits_ptr + row * stride_n + cols * stride_v, mask=mask, other=-float("inf"))

    # Softcap forward (recompute)
    tanh_val = tl.libdevice.tanh(raw / SOFTCAP)
    capped = SOFTCAP * tanh_val

    # Softmax (recompute using saved max)
    row_max = tl.load(max_logit_ptr + row)
    shifted = capped - row_max
    exp_shifted = tl.exp(shifted)
    sum_exp = tl.sum(exp_shifted, axis=0)
    softmax_out = exp_shifted / sum_exp  # p_i

    # Gradient of CE: softmax - one_hot
    target = tl.load(targets_ptr + row)
    grad_ce = softmax_out
    grad_ce = tl.where(cols == target, grad_ce - 1.0, grad_ce)

    # Chain rule through softcap: d(softcap)/d(raw) = 1 - tanh^2
    dtanh = 1.0 - tanh_val * tanh_val  # sech^2

    grad = grad_output * grad_ce * dtanh
    tl.store(grad_logits_ptr + row * stride_n + cols * stride_v, grad, mask=mask)


class FusedCrossEntropyWithSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: Tensor, targets: Tensor, softcap: float) -> Tensor:
        N, V = logits.shape
        loss = torch.empty(N, device=logits.device, dtype=torch.float32)
        max_logit = torch.empty(N, device=logits.device, dtype=torch.float32)
        BLOCK_V = triton.next_power_of_2(V)

        _fused_ce_fwd_kernel[(N,)](
            logits, targets, loss, max_logit,
            N, V,
            logits.stride(0), logits.stride(1),
            SOFTCAP=softcap,
            BLOCK_V=BLOCK_V,
        )
        ctx.save_for_backward(logits, targets, max_logit)
        ctx.softcap = softcap
        ctx.BLOCK_V = BLOCK_V
        return loss.mean()

    @staticmethod
    def backward(ctx, grad_output):
        logits, targets, max_logit = ctx.saved_tensors
        N, V = logits.shape
        grad_logits = torch.empty_like(logits)
        scale = grad_output.item() / N  # mean reduction

        _fused_ce_bwd_kernel[(N,)](
            logits, targets, grad_logits, max_logit,
            scale,
            N, V,
            logits.stride(0), logits.stride(1),
            SOFTCAP=ctx.softcap,
            BLOCK_V=ctx.BLOCK_V,
        )
        return grad_logits, None, None


def fused_cross_entropy_with_softcap(logits: Tensor, targets: Tensor, softcap: float = 30.0) -> Tensor:
    """
    Drop-in replacement for:
        logits = softcap * tanh(logits / softcap)
        loss = F.cross_entropy(logits.float(), targets)

    Forward + backward in fused Triton kernels.
    V=1024 fits in registers. No intermediate tensor materialized.
    """
    return FusedCrossEntropyWithSoftcap.apply(logits, targets, softcap)
