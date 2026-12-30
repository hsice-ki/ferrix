"""More requests at once than one step takes, on two cards (run by copies.sh): `serve --slots 16` puts a copy of the model on each card. Every request must get the
reply that one card gives, and all together must get more tokens per second than there. Needs F (ferrix binary), M08, OUT_DIR and two cards in FERRIX_GPU."""
import http.client, json, os, re, subprocess, sys, threading, time

F, M, OUT = os.environ["F"], os.environ["M08"], os.environ["OUT_DIR"]
CARDS = os.environ.get("FERRIX_GPU", "")
CLIENTS = 16


def ask(port, k):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    messages = [{"role": "user", "content": f"Write a long story about a ship with {k + 2} sails."}]
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "max_tokens": 256, "temperature": 0, "enable_thinking": False}), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    return d["choices"][0]["message"]["content"], d["usage"]["completion_tokens"]


def run(cards):
    """The replies on these cards, tokens per second of all, and what the server said."""
    path = os.path.join(OUT, f"copies-{len(cards)}.log")
    with open(path, "w") as f:
        server = subprocess.Popen([F, "serve", M, "--port", "0", "--ctx", "2048", "--slots", str(CLIENTS)], stderr=f, env={**os.environ, "FERRIX_GPU": ",".join(cards)})
    try:
        while not (found := re.search(r"serving \S+ on http://127\.0\.0\.1:(\d+)", open(path, encoding="utf-8", errors="replace").read())):
            if server.poll() is not None:
                sys.exit("FEATURE FAIL copies: the server stopped while loading\n" + open(path).read()[-2000:])
            time.sleep(0.25)
        port, best = int(found.group(1)), 0
        for _ in range(3):
            got = [None] * CLIENTS
            threads = [threading.Thread(target=lambda k=k: got.__setitem__(k, ask(port, k))) for k in range(CLIENTS)]
            t = time.perf_counter()
            [x.start() for x in threads]
            [x.join() for x in threads]
            best = max(best, sum(n for _, n in got) / (time.perf_counter() - t))
    finally:
        server.kill()
        server.wait()
    return [text for text, _ in got], best, open(path, encoding="utf-8", errors="replace").read()


cards = CARDS.split(",")
if len(cards) != 2:
    print("FEATURE copies: one card, nothing to test")
    sys.exit()
one, alone, _ = run(cards[:1])
two, speed, said = run(cards)
differ = sum(a != b for a, b in zip(one, two))
print(f"FEATURE copies: {CLIENTS} clients at once: {alone:.0f} tok/s on one card, {speed:.0f} on two; {differ} replies differ")
if "a copy of the model on each card" not in said:
    sys.exit("FEATURE FAIL copies: there is no copy on each card\n" + said[-2000:])
if differ or speed < 1.2 * alone:
    sys.exit("FEATURE FAIL copies")
