"""The Qwen3.5 MTP layer in plain PyTorch (fp32, CPU), as a check of `ferrix mtp-probe` (test tooling only).

usage: mtp_reference.py <model_dir> <dump_dir>   (the dump of `ferrix mtp-probe --dump`)

The main model's hidden states come from the dump; everything the `mtp.*` tensors do is computed here from the safetensors files.
It must give the guesses Ferrix gave. It also counts the hits of other ways to wire the layer: the right one is clearly better.
"""
import glob, json, os, sys
import numpy as np
import torch
from safetensors import safe_open

model, dump = sys.argv[1:3]
cfg = json.load(open(f"{model}/config.json"))["text_config"]
heads, kv_heads, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
hd, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
rot = int(d * cfg["rope_parameters"].get("partial_rotary_factor", 1.0))
theta = cfg["rope_parameters"]["rope_theta"]

W = {}
for f in glob.glob(f"{model}/*.safetensors"):
    with safe_open(f, framework="pt") as st:
        for k in st.keys():
            if k.startswith("mtp.") or k.endswith("language_model.embed_tokens.weight"):
                W["embed" if k.endswith("embed_tokens.weight") else k[4:]] = st.get_tensor(k).float()


def rn(x, name):  # Qwen3.5 RMSNorm: the weight is stored around zero
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + W[name + ".weight"])


def lin(x, name):
    return x @ W[name + ".weight"].T


def rope(x, pos):  # x [cells, heads, d]; rotates the first `rot` dims
    half = rot // 2
    ang = pos.float()[:, None] / theta ** (torch.arange(half).float() * 2 / rot)
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x[..., :half], x[..., half:rot]
    return torch.cat([a * c - b * s, b * c + a * s, x[..., rot:]], -1)


def layer(x, pos, past=None):
    """x [n, hd] at positions pos. past: (k, v) of the cells 0..m-1; then row i sees the cells 0..pos[i]-1 and itself. Without past, cells 0..n-1."""
    n = x.shape[0]
    y = rn(x, "layers.0.input_layernorm")
    qg = lin(y, "layers.0.self_attn.q_proj").view(n, heads, 2 * d)
    q = rope(rn(qg[..., :d], "layers.0.self_attn.q_norm"), pos)
    k = rope(rn(lin(y, "layers.0.self_attn.k_proj").view(n, kv_heads, d), "layers.0.self_attn.k_norm"), pos)
    v = lin(y, "layers.0.self_attn.v_proj").view(n, kv_heads, d)
    group = heads // kv_heads
    q = q.transpose(0, 1) / d ** 0.5  # [heads, n, d]
    cells = k if past is None else past[0]
    values = v if past is None else past[1]
    K, V = (t.transpose(0, 1).repeat_interleave(group, 0) for t in (cells, values))  # [heads, m, d]
    s = q @ K.transpose(1, 2)
    m = s.shape[2]
    if past is None:
        s = s.masked_fill(torch.ones(n, m).triu(1).bool(), float("-inf"))
        out = s.softmax(-1) @ V
    else:
        s = s.masked_fill(torch.arange(m)[None, :] >= pos[:, None], float("-inf"))
        ko, vo = (t.transpose(0, 1).repeat_interleave(group, 0) for t in (k, v))
        own = (q * ko).sum(-1, keepdim=True)
        p = torch.cat([s, own], -1).softmax(-1)
        out = p[..., :m] @ V + p[..., m:] * vo
    out = out.transpose(0, 1) * torch.sigmoid(qg[..., d:])
    h = x + lin(out.reshape(n, heads * d), "layers.0.self_attn.o_proj")
    z = rn(h, "layers.0.post_attention_layernorm")
    mlp = torch.nn.functional.silu(lin(z, "layers.0.mlp.gate_proj")) * lin(z, "layers.0.mlp.up_proj")
    return rn(h + lin(mlp, "layers.0.mlp.down_proj"), "norm"), (k, v)


def join(tok, h, order="embedding first", norms=True):
    e = W["embed"][tok]
    if norms:
        e, h = rn(e, "pre_fc_norm_embedding"), rn(h, "pre_fc_norm_hidden")
    return lin(torch.cat([e, h] if order == "embedding first" else [h, e], -1), "fc")


def logits(x):
    return x @ W["embed"].T


torch.set_grad_enabled(False)
total = agree1 = agree2 = 0
worst = 0.0
wirings = {
    "embedding first, hidden after the final norm (used)": {},
    "hidden first": {"order": "hidden first"},
    "hidden before the final norm": {"raw": True},
    "no norms before fc": {"norms": False},
}
hits = {w: 0 for w in wirings}
scored = 0
for path in sorted(glob.glob(f"{dump}/*.json")):
    j = json.load(open(path))
    ids, guesses = torch.tensor(j["ids"]), j["guesses"]
    if not guesses:
        continue
    rows = len(ids) - 1  # positions with a hidden state and a next token
    state = {r: torch.from_numpy(np.fromfile(path[:-5] + f".{e}", dtype="<f4")).view(-1, hd)[:rows] for r, e in ((False, "hid"), (True, "raw"))}
    pos = torch.tensor([g[0] for g in guesses])
    g1 = torch.tensor([g[1] for g in guesses])
    g2 = torch.tensor([g[2] for g in guesses])
    target = ids[pos + 2]
    for name, w in wirings.items():
        x = join(ids[1 : rows + 1], state[w.get("raw", False)], w.get("order", "embedding first"), w.get("norms", True))
        out, kv = layer(x, torch.arange(rows))
        l = logits(out[pos])
        top = l.argmax(-1)
        hits[name] += int((top == target).sum())
        if not w:
            same = top == g1
            agree1 += int(same.sum())
            worst = max(worst, float((l.max(-1).values - l.gather(1, g1[:, None])[:, 0]).max()))
            # the second step: the layer's own output at pos and Ferrix's first guess, in cell pos + 1
            out2, _ = layer(join(g1, out[pos]), pos + 1, past=kv)
            agree2 += int((logits(out2).argmax(-1) == g2).sum())
    total += len(guesses)
    print(f"mtp reference {os.path.basename(path)[:-5]}: {len(guesses)} guesses checked")

for name, h in hits.items():
    print(f"FEATURE mtp wiring '{name}': guess1 {h}/{total} {100 * h / max(total, 1):.1f}%")
print(f"FEATURE mtp reference agrees with Ferrix: guess1 {agree1}/{total}, guess2 {agree2}/{total}, "
      f"largest logit gap between torch's pick and Ferrix's guess1 {worst:.3f}")
# fp32 here, fp16 in Ferrix: a near tie may differ
sys.exit(0 if total and agree1 >= 0.98 * total and agree2 >= 0.97 * total else 1)
