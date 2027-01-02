"""`--quantize q8_0` on a bf16 folder against the model's Q8_0 file; see quantize.sh.
The matrices are the same bytes, but the file holds -exp(A_log), so the logits differ in the last bits. The replies to these prompts do not."""
import os, subprocess

F, M, HF = os.environ["F"], os.environ["M08"], os.environ.get("HF_DIR", "")
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Water boils at a temperature of"]


def run(*args, ok=True):
    r = subprocess.run([F, *args], capture_output=True, text=True, timeout=900)
    assert (r.returncode == 0) == ok, (args, r.stdout[-400:], r.stderr[-800:])
    return r


def replies(model, *how):
    return [run("generate", model, "--prompt", p, "-n", "64", *how).stdout.split("\n---")[0] for p in PROMPTS]


if os.path.isdir(M):
    assert all(r.strip() for r in replies(M, "--quantize", "q8_0"))
    assert "expected q8_0" in run("generate", M, "--prompt", "a", "--quantize", "q4", ok=False).stderr
    print("FEATURE --quantize q8_0: a bf16 folder answers")
else:
    assert os.path.isdir(HF), HF
    want, got = replies(M), replies(HF, "--quantize", "q8_0")
    assert got == want, (want, got)
    assert "a GGUF file has its type already" in run("generate", M, "--prompt", "a", "--quantize", "q8_0", ok=False).stderr
    print("FEATURE --quantize q8_0: the bf16 folder gives the replies of the Q8_0 file, 3 prompts of 64 tokens")
