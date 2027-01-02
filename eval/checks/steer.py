"""`--control-vector` against a forward hook in Hugging Face fp32 (on the CPU); see steer.sh."""
import os, struct, subprocess
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

F, M, OUT = os.environ["F"], os.environ["M08"], os.environ["OUT_DIR"]
PROMPT, N = "My favourite thing about the weekend is", 24


def gguf(path, directions):
    """A control vector file: `directions` is {layer: fp32 tensor}."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(directions), 1) + text("general.architecture") + struct.pack("<I", 8) + text("controlvector")
    table, data = b"", b""
    for layer, v in directions.items():
        table += text(f"direction.{layer}") + struct.pack("<IQIQ", 1, v.numel(), 0, len(data))
        raw = v.float().numpy().astype("<f4").tobytes()
        data += raw + b"\0" * (-len(raw) % 32)
    head += table
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


def run(*extra, ok=True):
    r = subprocess.run([F, "generate", M, "--prompt", PROMPT, "-n", str(N), *extra], capture_output=True, text=True, timeout=900)
    assert (r.returncode == 0) == ok, (extra, r.stdout[-400:], r.stderr[-800:])
    return r.stdout.split("\n---")[0] if ok else r.stderr


tk = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).eval()
layers = next(m for n, m in model.named_modules() if n.endswith("layers") and len(m) == model.config.get_text_config().num_hidden_layers)
hidden = model.config.get_text_config().hidden_size
vector = torch.randn(hidden, generator=torch.Generator().manual_seed(7))
ids = torch.tensor([tk.encode(PROMPT, add_special_tokens=False)])


def hugging_face(layer, scale):
    def add(_, __, out):
        if isinstance(out, tuple):
            return (out[0] + scale * vector, *out[1:])
        return out + scale * vector
    hook = layers[layer].register_forward_hook(add) if layer is not None else None
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=N, do_sample=False)[0, ids.shape[1]:]
    if hook:
        hook.remove()
    return tk.decode(out, skip_special_tokens=True)


file = os.path.join(OUT, "steer.gguf")
plain = run()
gguf(file, {l: torch.zeros(hidden) for l in range(1, len(layers))})
assert run("--control-vector", file) == plain, "a vector of zeros changed the reply"
# one layer only, so that a wrong offset shows; the scale is doubled until the reply changes in Hugging Face
layer, scale = len(layers) // 2, 0.5
while scale < 64 and hugging_face(layer, scale) == hugging_face(None, 0):
    scale *= 2
want = hugging_face(layer, scale)
assert want != hugging_face(None, 0) and want != hugging_face(layer + 1, scale), ("this vector tells nothing", scale, want)
gguf(file, {layer: vector})
got = run("--control-vector", f"{file}:{scale}")
assert got.strip() == want.strip() and got != plain, (scale, want, got, plain)
# and from one token at a time the same: FERRIX_GRAPH=off runs decode without the captured graph
os.environ["FERRIX_GRAPH"] = "off"
assert run("--control-vector", f"{file}:{scale}") == got, "the decode graph steers otherwise"
del os.environ["FERRIX_GRAPH"]
gguf(file, {len(layers) + 1: vector})
assert "direction." in run("--control-vector", file, ok=False)
os.remove(file)
print(f"FEATURE generate --control-vector: zeros change nothing; direction.{layer} at scale {scale} gives the {N} tokens of Hugging Face fp32 with the same hook, with and without the graph")
