"""`--quantize q8_0` on a bf16 folder against the model's Q8_0 file; see quantize.sh.
The matrices are the same bytes, but the file holds -exp(A_log), so the logits differ in the last bits. The replies to these prompts do not."""
import json, os, socket, subprocess, time, urllib.request

F, M, HF = os.environ["F"], os.environ["M08"], os.environ.get("HF_DIR", "")
PROMPTS = ["The capital of France is", "def fibonacci(n):", "Water boils at a temperature of"]


def run(*args, ok=True):
    r = subprocess.run([F, *args], capture_output=True, text=True, timeout=900)
    assert (r.returncode == 0) == ok, (args, r.stdout[-400:], r.stderr[-800:])
    return r


def replies(model, *how):
    return [run("generate", model, "--prompt", p, "-n", "64", *how).stdout.split("\n---")[0] for p in PROMPTS]


def served(model):
    """One chat reply of `serve --quantize q8_0`, which takes its flags by a list of its own. With 9 slots two cards each hold a copy, loaded by its own function."""
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    log = os.path.join(os.environ["OUT_DIR"], "quantize-serve.log")
    server = subprocess.Popen([F, "serve", model, "--port", str(port), "--ctx", "4096", "--slots", "9", "--quantize", "q8_0"], stderr=open(log, "w"))
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(3000):
            assert server.poll() is None, open(log).read()[-1500:]
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=5))["status"] == "ok":
                    break
            except OSError:
                time.sleep(0.2)
        body = {"messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}], "max_tokens": 8, "temperature": 0, "enable_thinking": False}
        request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        said = json.load(urllib.request.urlopen(request, timeout=120))["choices"][0]["message"]["content"]
    finally:
        server.kill()
        server.wait()
    text = open(log).read()
    assert "rounded to Q8_0" in text
    if "a copy of the model on each card" in text:
        print("FEATURE --quantize q8_0: serve with a copy on each card")
    return said


if os.path.isdir(M):
    assert all(r.strip() for r in replies(M, "--quantize", "q8_0"))
    assert "Paris" in served(M)
    assert "expected q8_0" in run("generate", M, "--prompt", "a", "--quantize", "q4", ok=False).stderr
    print("FEATURE --quantize q8_0: a bf16 folder answers, in generate and in serve")
else:
    assert os.path.isdir(HF), HF
    want, got = replies(M), replies(HF, "--quantize", "q8_0")
    assert got == want, (want, got)
    assert "a GGUF file has its type already" in run("generate", M, "--prompt", "a", "--quantize", "q8_0", ok=False).stderr
    print("FEATURE --quantize q8_0: the bf16 folder gives the replies of the Q8_0 file, 3 prompts of 64 tokens")
