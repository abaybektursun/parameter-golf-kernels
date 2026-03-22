"""Parameter Banking: contiguous 3D weight banks for batched optimizer.

Instead of N separate nn.Linear layers with independent weight tensors,
store all same-shaped weights as a single contiguous 3D parameter.
The optimizer receives pre-batched tensors — zero stack/unstack overhead.

Forward access: F.linear(x, bank[layer_idx])
"""
import torch
from torch import nn


def create_banks(
    n_layers: int,
    dim: int,
    n_kv_heads: int,
    n_heads: int,
    mlp_mult: int = 3,
) -> dict[str, nn.Parameter]:
    """Create contiguous parameter banks for a GQA transformer.

    Returns dict with 4 banks:
        'qo':       (2*n_layers, dim, dim)       — Q[0:n], Out[n:2n]
        'kv':       (2*n_layers, kv_dim, dim)     — K[0:n], V[n:2n]
        'mlp_up':   (n_layers, mlp_dim, dim)      — MLP up projections
        'mlp_down': (n_layers, dim, mlp_dim)       — MLP down projections

    The caller is responsible for initialization and registering as model parameters.
    """
    head_dim = dim // n_heads
    kv_dim = head_dim * n_kv_heads
    mlp_dim = dim * mlp_mult

    return {
        "qo": nn.Parameter(torch.empty(2 * n_layers, dim, dim)),
        "kv": nn.Parameter(torch.empty(2 * n_layers, kv_dim, dim)),
        "mlp_up": nn.Parameter(torch.empty(n_layers, mlp_dim, dim)),
        "mlp_down": nn.Parameter(torch.empty(n_layers, dim, mlp_dim)),
    }
