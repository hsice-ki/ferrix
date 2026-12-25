"""Dump HF reference activations for a prompt (test harness, python allowed here only).

usage: dump_reference.py <model_dir> <out_dir> ("<prompt>" | --ids-file <ids.json>)
Writes, for dtype in {fp32, bf16}: hidden_<L>.bin (f32, [T,hidden], L=0 embeddings .. L=n_layers final-normed),
logits_last.bin (f32, [vocab]) and greedy.json (next 32 greedy tokens). ids.json holds the prompt ids.
--ids-file takes the token ids directly (long references, #87). Logits are computed for the last position only
(logits_to_keep=1): the full logits of an 8192-token prompt do not fit next to the fp32 model on a 12 GB card.
logits_forced.bin (f32, [N,vocab], N <= 32) holds the logits from the last prompt token on, teacher-forced with fp32's greedy
tokens (the same sequence for both dtypes), for verify's KL test.
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out_dir, src = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(model_dir)
ids = json.load(open(sys.argv[4])) if src == "--ids-file" else tok(src, add_special_tokens=False)["input_ids"]
os.makedirs(out_dir, exist_ok=True)
json.dump(ids, open(f"{out_dir}/ids.json", "w"))
# FERRIX_REF_FP32_DEVICE=cpu and FERRIX_REF_BF16_DEVICE=cpu run a reference on the CPU: on a 12 GB card Qwen3.5 4B does not fit in fp32, nor in bf16 at
# 8,192 tokens.
DEV = {n: os.environ.get(f"FERRIX_REF_{n.upper()}_DEVICE", "cuda") for n in ("fp32", "bf16")}

for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    dev = DEV[name]
    x = torch.tensor([ids], device=dev)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dt).to(dev).eval()
    d = f"{out_dir}/{name}"; os.makedirs(d, exist_ok=True)
    with torch.no_grad():
        o = m(x, output_hidden_states=True, logits_to_keep=1)
        for i, h in enumerate(o.hidden_states):
            h[0].float().cpu().numpy().astype("<f4").tofile(f"{d}/hidden_{i}.bin")
        o.logits[0, -1].float().cpu().numpy().astype("<f4").tofile(f"{d}/logits_last.bin")
        g = m.generate(x, max_new_tokens=32, do_sample=False)[0, len(ids):].tolist()
    json.dump(g, open(f"{d}/greedy.json", "w"))
    if name == "fp32": forced = ids + g[:31]
    with torch.no_grad():
        f = m(torch.tensor([forced], device=dev), logits_to_keep=len(forced) - len(ids) + 1).logits[0]
        f.float().cpu().numpy().astype("<f4").tofile(f"{d}/logits_forced.bin")
    print(name, "layers+1 hidden states:", len(o.hidden_states), "greedy:", tok.decode(g)[:80].replace("\n", " "))
    del m
    if dev == "cuda": torch.cuda.empty_cache()
