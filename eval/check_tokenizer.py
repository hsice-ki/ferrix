"""Compare ferrix tokenizer ids to llama.cpp (llama-server /tokenize on the GGUF). Python allowed in eval/ only."""
import json, subprocess, sys, time, urllib.request, os
model_hf, gguf, server = sys.argv[1:4]
cases = ["Hello, world!", "  leading and trailing  ", "line1\nline2\n\n\ttabbed", "你好，世界", "日本語のテキスト", "emoji 😀🚀 test",
         "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "x = foo(1, 2) // comment", "naïve café résumé", "1234567890 3.14159 1e-5",
         "def f(x):\n    return x**2\n", "https://example.com/a?b=c&d=e", "", " ", " nbsp", "a" * 300, "The quick brown fox " * 40]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
p = subprocess.Popen([server, "-m", gguf, "-ngl", "0", "--port", "18099", "--no-webui"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try: urllib.request.urlopen("http://127.0.0.1:18099/health"); break
        except Exception: time.sleep(1)
    bad = 0
    for c in cases:
        req = urllib.request.Request("http://127.0.0.1:18099/tokenize", json.dumps({"content": c, "add_special": False, "parse_special": True}).encode(), {"Content-Type": "application/json"})
        ref = json.load(urllib.request.urlopen(req))["tokens"]
        out = subprocess.run(["scripts/run.sh", "tokenize", model_hf, c], capture_output=True, text=True, check=True).stdout
        first, _, rest = out.partition("\n")
        mine = [int(x) for x in first.split()]
        rt = rest[:-1]
        ok = mine == ref and rt == c
        bad += not ok
        print("ok  " if ok else "FAIL", repr(c[:40]), "" if ok else f"\n  ref={ref[:20]}\n  got={mine[:20]} rt_ok={rt == c}")
    print(f"{len(cases)} cases, {bad} failures"); sys.exit(bad != 0)
finally:
    p.kill()
