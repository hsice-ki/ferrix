"""`generate --embeds` against the same prompt as text; see embeds.sh."""
import os, subprocess
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

F, M, OUT = os.environ["F"], os.environ["M08"], os.environ["OUT_DIR"]


def run(*args, ok=True):
    r = subprocess.run([F, *args], capture_output=True, text=True, timeout=900)
    assert (r.returncode == 0) == ok, (args, r.stdout[-400:], r.stderr[-800:])
    return r


table = None
for name in sorted(os.listdir(M)):
    if name.endswith(".safetensors"):
        with safe_open(os.path.join(M, name), "pt") as f:
            if "model.language_model.embed_tokens.weight" in f.keys():
                table = f.get_tensor("model.language_model.embed_tokens.weight")
assert table is not None, "no embedding table"

tk = AutoTokenizer.from_pretrained(M)
# 65 tokens at --chunk 64 would end in a call of one token, which --embeds must avoid
ids = tk.encode(" ".join(["The capital of France is Paris, and the capital of Italy is Rome."] * 8))[:65]
assert len(ids) == 65
prompt = tk.decode(ids)
assert tk.encode(prompt) == ids
file = os.path.join(OUT, "embeds.safetensors")


def reply(*how):
    return run("generate", M, *how, "-n", "24").stdout.split("\n---")[0]


save_file({"rows": table[ids].float().contiguous()}, file)
for chunk in ([], ["--chunk", "64"]):
    want, got = reply("--prompt", prompt, *chunk), reply("--embeds", file, *chunk)
    assert got == want and want.strip(), (chunk, want, got)
save_file({"rows": table[ids].float()[:, :-1].contiguous()}, file)
assert "shape" in run("generate", M, "--embeds", file, ok=False).stderr
bad = table[ids].float().contiguous()
bad[3, 5] = float("nan")
save_file({"rows": bad}, file)
assert "not a number" in run("generate", M, "--embeds", file, ok=False).stderr
os.remove(file)
print("FEATURE generate --embeds: 65 rows of the table give the reply of their text, in one call and in calls of 64; wrong shapes and NaN are refused")
