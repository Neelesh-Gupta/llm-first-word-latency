# %% Setup: pinned installs, imports, and every assumption in one place
%pip install -q "numpy==2.3.3" "matplotlib==3.10.8"
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# One H100 SXM. Peak speed is the dense FP16 figure: half of the 1,979 NVIDIA lists "with sparsity".
PEAK_FLOPS, BANDWIDTH, GPU_MEMORY = 989e12, 3.35e12, 80e9
EFFECTIVE_FLOPS = 500e12          # assumption: real code reaches about half of peak
BYTES_PER_NUMBER = 2              # FP16
PROMPT = 4_000                    # tokens in the prompt

# Llama-style shapes: parameters, hidden size d, layers L, attention heads, key/value heads
MODELS = {
    "8B": dict(P=8e9, d=4096, L=32, heads=32, kv_heads=8),
    "70B": dict(P=70e9, d=8192, L=80, heads=64, kv_heads=8),
    "405B": dict(P=405e9, d=16384, L=126, heads=128, kv_heads=8),
}
COL = {"prefill": "#2a78d6", "decode": "#eb6834", "neutral": "#52514e"}
print(f"numpy {np.__version__} | matplotlib {matplotlib.__version__}")
print(f"H100 SXM: {PEAK_FLOPS/1e12:.0f} TFLOP/s peak, {EFFECTIVE_FLOPS/1e12:.0f} assumed effective, {BANDWIDTH/1e12:.2f} TB/s")
print("Every result below is calculated from these numbers. Nothing is timed on a GPU.")

# %% Count the work in prefill and decode
def linear_flops(P: float, tokens: float) -> float:
    """One multiply and one add per weight, for every token."""
    return 2 * P * tokens

def prefill_attention_flops(N: float, d: int, L: int, skip_masked: bool = True) -> float:
    """QK^T and weights*V cost 2*N*N*d each; skipping the masked half halves the total."""
    return (2 if skip_masked else 4) * N * N * d * L

m = MODELS["70B"]
linear, attention = linear_flops(m["P"], PROMPT), prefill_attention_flops(PROMPT, m["d"], m["L"])
cross_skip, cross_full = m["P"] / (m["d"] * m["L"]), m["P"] / (2 * m["d"] * m["L"])
print(f"70B, {PROMPT:,}-token prompt")
print(f"  linear layers  {linear:.2e} FLOPs")
print(f"  attention      {attention:.2e} FLOPs = {100*attention/linear:.1f}% of the linear layers, {100*attention/(linear+attention):.1f}% of the total")
print(f"  decode step    {linear_flops(m['P'], 1):.2e} FLOPs, so prefill does {linear/linear_flops(m['P'], 1):,.0f}x the work")
print(f"  attention catches up at {cross_skip:,.0f} tokens, or {cross_full:,.0f} if the masked half is computed too")

# %% Draw the roofline and place both phases on it
def roofline(intensity):
    return np.minimum(BANDWIDTH * np.asarray(intensity, dtype=float), PEAK_FLOPS)

ridge, effective_ridge = PEAK_FLOPS / BANDWIDTH, EFFECTIVE_FLOPS / BANDWIDTH
decode_ai = linear_flops(m["P"], 1) / (BYTES_PER_NUMBER * m["P"])
prefill_ai = linear_flops(m["P"], PROMPT) / (BYTES_PER_NUMBER * m["P"])
print(f"ridge point: {ridge:.0f} FLOP/byte at peak speed, {effective_ridge:.0f} at the assumed effective speed")
print(f"decode : {decode_ai:.0f} FLOP/byte -> at most {roofline(decode_ai)/1e12:.2f} TFLOP/s = {100*roofline(decode_ai)/PEAK_FLOPS:.2f}% of peak")
print(f"prefill: {prefill_ai:,.0f} FLOP/byte -> capped at {roofline(prefill_ai)/1e12:.0f} TFLOP/s")

x = np.logspace(-1, 4, 400)
fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
ax.loglog(x, roofline(x) / 1e12, color=COL["neutral"], lw=2)
ax.axvline(ridge, color=COL["neutral"], lw=1, ls="--")
ax.text(ridge * 1.15, 0.6, f"ridge: {ridge:.0f} FLOP/byte", color=COL["neutral"], fontsize=9)
ax.scatter([decode_ai], [roofline(decode_ai) / 1e12], color=COL["decode"], s=70, zorder=3)
ax.text(decode_ai * 1.4, 2.0, "decode, one user", color=COL["decode"], fontsize=10)
ax.scatter([prefill_ai], [roofline(prefill_ai) / 1e12], color=COL["prefill"], s=70, zorder=3)
ax.text(prefill_ai, 400, f"prefill,\n{PROMPT:,} tokens", color=COL["prefill"], fontsize=10, ha="center", va="top")
ax.set(xlabel="math done per byte read (FLOP/byte)", ylabel="best possible speed (TFLOP/s)",
       title="Roofline of one H100 SXM", xlim=(0.1, 1e4), ylim=(0.2, 3e3))
ax.spines[["top", "right"]].set_visible(False)
ax.grid(color="#e8e7e3", lw=0.6)
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/roofline_prefill_vs_decode.png")
plt.show()

# %% Estimate the first-word wait and the time per token
GPUS = int(np.ceil(BYTES_PER_NUMBER * m["P"] / GPU_MEMORY))
flops, bandwidth = GPUS * EFFECTIVE_FLOPS, GPUS * BANDWIDTH
ttft = linear_flops(m["P"], PROMPT) / flops
tpot = BYTES_PER_NUMBER * m["P"] / bandwidth
per_prompt_token = ttft / PROMPT
print(f"70B in FP16 is {BYTES_PER_NUMBER*m['P']/1e9:.0f} GB, so it needs {GPUS} GPUs of {GPU_MEMORY/1e9:.0f} GB")
print(f"first-word wait (TTFT) {ttft:.2f} s | per prompt token {1e3*per_prompt_token:.2f} ms")
print(f"per answer token (TPOT) {1e3*tpot:.1f} ms = {1/tpot:.1f} tokens/s = about {0.75/tpot:.1f} words/s at 0.75 words per token")
print(f"one answer token costs {tpot/per_prompt_token:.0f}x one prompt token")
print(f"if only FLOPs mattered, 500 answer tokens would take {1e3*500*per_prompt_token:.0f} ms; here they take {500*tpot:.1f} s")

# %% Does the 150x depend on the model, or on the speed we assumed?
print("model   GPUs   TTFT       TPOT      ratio")
for name, c in MODELS.items():
    g = int(np.ceil(BYTES_PER_NUMBER * c["P"] / GPU_MEMORY))
    t1 = linear_flops(c["P"], PROMPT) / (g * EFFECTIVE_FLOPS)
    t2 = BYTES_PER_NUMBER * c["P"] / (g * BANDWIDTH)
    print(f"{name:5s}  {g:4d}   {t1:6.3f} s   {1e3*t2:5.1f} ms   {t2/(t1/PROMPT):.0f}x")
print("\nshare of peak speed reached   ratio")
for share in (0.3, 0.5, 0.7, 1.0):
    print(f"{100*share:26.0f}%   {share*PEAK_FLOPS/BANDWIDTH:.0f}x")

# %% Add back what the simple estimate leaves out: the KV cache and batching
def kv_bytes(c: dict, context: int, kv_heads: int) -> float:
    """Bytes of cached keys and values that one user's next token has to read."""
    return 2 * c["L"] * kv_heads * (c["d"] / c["heads"]) * context * BYTES_PER_NUMBER

def step(c: dict, context: int, users: int, kv_heads: int) -> tuple[float, float]:
    """FLOPs and bytes of one decode step: weights are shared by all users, the KV cache is not."""
    work = users * (linear_flops(c["P"], 1) + 4 * context * c["d"] * c["L"])
    return work, BYTES_PER_NUMBER * c["P"] + users * kv_bytes(c, context, kv_heads)

for label, kv in (("8 shared key/value heads (Llama-style)", m["kv_heads"]), ("64 key/value heads (no sharing)", m["heads"])):
    cache = kv_bytes(m, PROMPT, kv)
    work, data = step(m, PROMPT, 1, kv)
    print(f"{label}: cache {cache/1e9:.1f} GB = {100*cache/(BYTES_PER_NUMBER*m['P']):.1f}% of the weights, "
          f"step {1e3*data/bandwidth:.1f} ms, {work/data:.2f} FLOP/byte")

print(f"\nbatching, {PROMPT:,} tokens of context each, 8 shared key/value heads")
free, cache = GPUS * GPU_MEMORY - BYTES_PER_NUMBER * m["P"], kv_bytes(m, PROMPT, m["kv_heads"])
print(f"memory left after the weights: {free/1e9:.0f} GB, room for {int(free // cache)} users")
print("users   FLOP/byte   ms per step   tokens/s in total   cache GB   fits")
for users in (1, 8, 64, 256):
    work, data = step(m, PROMPT, users, m["kv_heads"])
    seconds = max(data / bandwidth, work / flops)
    print(f"{users:5d}   {work/data:9.1f}   {1e3*seconds:11.1f}   {users/seconds:17,.0f}   {users*cache/1e9:8.1f}   {'yes' if users * cache <= free else 'no'}")

# %% Hidden reasoning tokens
for thinking in (0, 500, 1_500, 5_000):
    print(f"{thinking:5,d} hidden tokens -> first visible word after {ttft + thinking*tpot:6.2f} s ({thinking*tpot:.1f} s of it hidden)")
