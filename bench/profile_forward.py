"""Profile: banked forward vs baseline forward on single GPU.
Isolate whether the forward pass itself is slower with banks."""
import time, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, "/root")

import torch
import torch.nn.functional as F

# Import both model versions
# Baseline
exec(open("/root/train_gpt.py").read().split("def main")[0])
BaselineGPT = GPT

# We'll test the forward pass cost by running compiled model.forward
device = "cuda"
args_dict = dict(
    vocab_size=1024, num_layers=11, model_dim=512, num_heads=8,
    num_kv_heads=4, mlp_mult=3, tie_embeddings=True,
    tied_embed_init_std=0.005, logit_softcap=30.0, rope_base=10000.0,
    qk_gain_init=1.5, bigram_vocab_size=2048, bigram_dim=128,
    xsa_last_n=4, rope_dims=16, ln_scale=True,
)

# Build baseline
baseline = BaselineGPT(**args_dict).to(device).bfloat16()
for m in baseline.modules():
    if hasattr(m, '_qat_enabled'):
        m.float()

# Time baseline forward+backward (uncompiled first, then compiled)
x = torch.randint(0, 1024, (48, 2048), device=device)
y = torch.randint(0, 1024, (48, 2048), device=device)

N = 20

# Uncompiled baseline
for _ in range(3):
    loss = baseline(x, y)
    loss.backward()
    baseline.zero_grad(set_to_none=True)
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(N):
    loss = baseline(x, y)
    loss.backward()
    baseline.zero_grad(set_to_none=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"Baseline (uncompiled): {(t1-t0)/N*1000:.2f} ms/step")

# Compiled baseline
compiled_baseline = torch.compile(baseline, dynamic=False, fullgraph=True)
for _ in range(5):
    loss = compiled_baseline(x, y)
    loss.backward()
    baseline.zero_grad(set_to_none=True)
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(N):
    loss = compiled_baseline(x, y)
    loss.backward()
    baseline.zero_grad(set_to_none=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"Baseline (compiled):   {(t1-t0)/N*1000:.2f} ms/step")

del baseline, compiled_baseline
torch.cuda.empty_cache()

# Now build banked version by importing from train_gpt_banked.py
# Reset module state
exec(open("/root/train_gpt_banked.py").read().split("def main")[0])
BankedGPT = GPT

banked = BankedGPT(**args_dict).to(device).bfloat16()
banked.qo_bank.data = banked.qo_bank.data.float()
banked.kv_bank.data = banked.kv_bank.data.float()
banked.mlp_up_bank.data = banked.mlp_up_bank.data.float()
banked.mlp_down_bank.data = banked.mlp_down_bank.data.float()
for m in banked.modules():
    if hasattr(m, '_qat_enabled'):
        m.float()

# Uncompiled banked
for _ in range(3):
    loss = banked(x, y)
    loss.backward()
    banked.zero_grad(set_to_none=True)
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(N):
    loss = banked(x, y)
    loss.backward()
    banked.zero_grad(set_to_none=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"Banked (uncompiled):   {(t1-t0)/N*1000:.2f} ms/step")

compiled_banked = torch.compile(banked, dynamic=False, fullgraph=True)
for _ in range(5):
    loss = compiled_banked(x, y)
    loss.backward()
    banked.zero_grad(set_to_none=True)
torch.cuda.synchronize()

t0 = time.perf_counter()
for _ in range(N):
    loss = compiled_banked(x, y)
    loss.backward()
    banked.zero_grad(set_to_none=True)
torch.cuda.synchronize()
t1 = time.perf_counter()
print(f"Banked (compiled):     {(t1-t0)/N*1000:.2f} ms/step")
