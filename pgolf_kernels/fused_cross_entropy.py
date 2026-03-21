"""
K4: Fused cross-entropy with logit softcap.

Standard PyTorch:
  1. Materialize full (98304, 1024) logit tensor
  2. Apply softcap: 30 * tanh(logits / 30)
  3. F.cross_entropy (internally: softmax + log + nll)

Fused kernel:
  1. Load one row of logits (1024 elements - fits in registers)
  2. Apply softcap in-register
  3. Online softmax (numerically stable, single pass)
  4. Compute -log(p[target]) directly
  5. Write scalar loss

Saves ~300MB intermediate allocation and 2 full tensor passes.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def fused_cross_entropy_fwd_kernel(
    logits_ptr, targets_ptr, loss_ptr,
    N, V,
    stride_logits_n, stride_logits_v,
    SOFTCAP: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """
    Forward: computes cross-entropy loss with logit softcap.

    Each program handles one sequence position (one row of logits).
    V=1024 fits entirely in one BLOCK_V tile.

    Steps:
      1. Load logits[n, :] (1024 values)
      2. Apply softcap: SOFTCAP * tanh(x / SOFTCAP)
      3. Online max for numerical stability
      4. Compute log-sum-exp
      5. loss[n] = log_sum_exp - logits[n, target[n]]

    TODO: Implement full kernel with backward pass.
    """
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_V)
    mask = col_offsets < V

    # Load logit row
    logits = tl.load(logits_ptr + row_idx * stride_logits_n + col_offsets * stride_logits_v, mask=mask, other=-float("inf"))

    # Softcap: SOFTCAP * tanh(logits / SOFTCAP)
    logits = SOFTCAP * tl.libdevice.tanh(logits / SOFTCAP)

    # Online softmax: max for stability
    row_max = tl.max(logits, axis=0)
    logits = logits - row_max
    exp_logits = tl.exp(logits)
    sum_exp = tl.sum(exp_logits, axis=0)
    log_sum_exp = tl.log(sum_exp) + row_max

    # Get target logit
    target = tl.load(targets_ptr + row_idx)
    target_logit = tl.load(logits_ptr + row_idx * stride_logits_n + target * stride_logits_v)
    target_logit = SOFTCAP * tl.libdevice.tanh(target_logit / SOFTCAP)

    # Loss = log_sum_exp - target_logit
    loss = log_sum_exp - target_logit
    tl.store(loss_ptr + row_idx, loss)


def fused_cross_entropy_with_softcap(logits: torch.Tensor, targets: torch.Tensor, softcap: float = 30.0) -> torch.Tensor:
    """
    Fused cross-entropy loss with logit softcap.

    Args:
        logits: (N, V) raw logits, V=1024
        targets: (N,) target indices
        softcap: logit capping value (default 30.0)

    Returns:
        Scalar mean loss
    """
    N, V = logits.shape
    loss = torch.empty(N, device=logits.device, dtype=torch.float32)

    # V=1024 fits in one block
    BLOCK_V = triton.next_power_of_2(V)

    fused_cross_entropy_fwd_kernel[(N,)](
        logits, targets, loss,
        N, V,
        logits.stride(0), logits.stride(1),
        SOFTCAP=softcap,
        BLOCK_V=BLOCK_V,
    )

    return loss.mean()
