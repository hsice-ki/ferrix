"""Dump HF reference activations for a prompt (test harness, python allowed here only).

usage: dump_reference.py <model_dir> <out_dir> "<prompt>" [--ids 1,2,3]
Writes, for dtype in {fp32, bf16}: hidden_<L>.bin (f32, [T,hidden], L=0 embeddings .. L=n_layers final-normed),
logits_last.bin (f32, [vocab]) and greedy.json (next 32 greedy tokens). ids.json holds the prompt ids.
"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, out_dir, prompt = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(model_dir)
ids = tok(prompt, add_special_tokens=False)["input_ids"]
os.makedirs(out_dir, exist_ok=True)
json.dump(ids, open(f"{out_dir}/ids.json", "w"))
x = torch.tensor([ids]).cuda()

for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dt).cuda().eval()
    d = f"{out_dir}/{name}"; os.makedirs(d, exist_ok=True)
    with torch.no_grad():
        o = m(x, output_hidden_states=True)
        for i, h in enumerate(o.hidden_states):
            h[0].float().cpu().numpy().astype("<f4").tofile(f"{d}/hidden_{i}.bin")
        o.logits[0, -1].float().cpu().numpy().astype("<f4").tofile(f"{d}/logits_last.bin")
        g = m.generate(x, max_new_tokens=32, do_sample=False)[0, len(ids):].tolist()
    json.dump(g, open(f"{d}/greedy.json", "w"))
    print(name, "layers+1 hidden states:", len(o.hidden_states), "greedy:", tok.decode(g)[:80].replace("\n", " "))
    del m; torch.cuda.empty_cache()
