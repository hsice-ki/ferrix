"""Many clients at once on `serve --slots 8`, from outside. Each reply must be the one the same request gets alone, whatever joins, leaves or is being
read next to it. The clients that are being answered must keep most of their speed while a long prompt is read, and clients with the same system prompt
must not each wait for it to be read. Needs F, M08 and OUT_DIR. One model load, about a minute."""
import http.client, json, os, random, re, subprocess, sys, threading, time

F, M, OUT = os.environ["F"], os.environ["M08"], os.environ["OUT_DIR"]
SLOTS, CLIENTS, ROUNDS = 8, 32, 3
EXPERTS = "35b" in M.lower()  # experts that run on the CPU: a layer of a long prefill call takes tens of milliseconds
# beside a long prompt: the share of its speed that an answer keeps, and seconds without a token; how many times as long as alone the prompt takes; and
# how long a client waits for a token, in seconds
LEAST_SPEED, LONGEST_PAUSE, MOST_TIMES, PATIENCE = (0.55, 0.5, 5, 600) if EXPERTS else (0.6, 0.35, 8, 120)
log_path = os.path.join(OUT, "storm.log")
server = None


def fail(what, *more):
    print("FEATURE FAIL storm:", what, *more, sep="\n", flush=True)
    if server:
        server.kill()
    print(open(log_path).read()[-3000:], flush=True)
    os._exit(1)


def log():
    with open(log_path) as f:
        return f.read()


def post(port, body, leave_after=None, times=None, sent=None, enough=None):
    """The reply of a chat or completion request as (text, finish), read as a stream; with leave_after the client closes after that many pieces (0: at
    once, before the answer starts) and gets None. The same once `enough` is set. `times` collects when each piece came."""
    path = "/v1/chat/completions" if "messages" in body else "/v1/completions"
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=PATIENCE)
    c.request("POST", path, json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
    if sent:
        sent.set()
    if leave_after == 0:
        time.sleep(0.15)
        c.sock.close()
        return None
    r = c.getresponse()
    if r.status != 200:
        fail("status", r.status, r.read(500), body)
    text, finish, pieces = "", None, 0
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if "error" in event:
            fail("an error in a stream", event)
        choice = event["choices"][0]
        piece = choice.get("text") or choice.get("delta", {}).get("content") or ""
        finish = choice["finish_reason"] or finish
        if piece:
            text, pieces = text + piece, pieces + 1
            if times is not None:
                times.append(time.perf_counter())
            if pieces == leave_after or enough and enough.is_set():
                r.close()
                c.close()
                return None
    c.close()
    if finish is None:
        fail("a stream ended without a finish reason", body, text)
    return text, finish


def story(n, seed):
    """About n tokens of text that no other seed has."""
    r, out = random.Random(seed), []
    while len(out) * 14 < n:  # a sentence is about 14 tokens
        out.append(f"Room {r.randrange(900)} holds {r.choice(['maps', 'coins', 'letters', 'stones'])} from {r.randrange(1000, 1900)}.")
    return " ".join(out)


def requests():
    """Twelve requests: short and long prompts, chat and completion, greedy and sampled, two that share a long start, one with a stop string."""
    shared = story(1500, 7)
    greedy = {"temperature": 0}
    drawn = lambda seed: {"temperature": 0.8, "top_p": 0.95, "seed": seed}
    ask = lambda text, **more: {"messages": [{"role": "user", "content": text}], "enable_thinking": False, **more}
    return [
        {"prompt": "The capital of France is", "max_tokens": 24, **greedy},
        {"prompt": "def fibonacci(n):", "max_tokens": 64, **drawn(1)},
        ask("Name three colors.", max_tokens=40, **greedy),
        ask("Write two sentences about rain.", max_tokens=80, **drawn(2)),
        {"prompt": shared + " The first room", "max_tokens": 32, **greedy},
        {"prompt": shared + " The last room", "max_tokens": 48, **drawn(3)},
        {"prompt": story(3000, 8), "max_tokens": 40, **drawn(4)},
        {"prompt": story(300, 9), "max_tokens": 96, **greedy},
        {"prompt": "1, 2, 3, 4,", "max_tokens": 90, "stop": " 20", **greedy},
        ask("Say hello in German.", max_tokens=16, **drawn(5)),
        {"prompt": story(5000, 10), "max_tokens": 20, **greedy},
        {"prompt": "Once upon a time,", "max_tokens": 120, "temperature": 1.1, "min_p": 0.05, "seed": 6},
    ]


def together(calls):
    out = [None] * len(calls)

    def one(i):
        try:
            out[i] = calls[i]()
        except Exception as e:  # noqa: BLE001 - any error of a client is a failure of the check
            fail("a client raised", repr(e))

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(calls))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return out


def main():
    global server
    # the bf16 2B on 8 GB has no room for 8 slots of 32,768 tokens
    for ctx, long in ((8192, 7000),) if EXPERTS else ((32768, 30000), (16384, 14000)):
        with open(log_path, "w") as f:
            server = subprocess.Popen([F, "serve", M, "--port", "0", "--slots", str(SLOTS), "--ctx", str(ctx)], stderr=f)
        found = None
        for _ in range(1200):
            found = re.search(r"serving \S+ on http://127\.0\.0\.1:(\d+)", log())
            if found or server.poll() is not None:
                break
            time.sleep(0.25)
        if found or "does not fit" not in log():
            break
    if not found:
        fail("the server did not start")
    port = int(found.group(1))

    # ---- 32 clients, each three requests in its own order, one in five leaving at some point ----
    reqs = requests()
    alone = [post(port, r) for r in reqs]
    t0 = time.perf_counter()

    def client(k):
        r = random.Random(k)
        kept = left = 0
        for _ in range(ROUNDS):
            i = r.randrange(len(reqs))
            time.sleep(r.random() * 0.3)
            leave = r.choice([0, 1, 5, 11]) if r.random() < 0.2 else None
            got = post(port, reqs[i], leave)
            if got is None:
                left += 1
            elif got != alone[i]:
                fail(f"client {k}: request {i} got something else in the storm than alone", f"got : {got!r}", f"want: {alone[i]!r}")
            else:
                kept += 1
        return kept, left

    counts = together([lambda k=k: client(k) for k in range(CLIENTS)])
    took = time.perf_counter() - t0
    kept, left = sum(c[0] for c in counts), sum(c[1] for c in counts)
    if not left:
        fail("no client left early: the check does not test it")
    print(f"FEATURE storm: {CLIENTS} clients on {SLOTS} slots, {kept} replies equal to alone, {left} clients left early, {took:.1f} s")

    # ---- three answers keep their speed while a long prompt is read, and a short request does not wait for its end ----
    lone = []
    t = time.perf_counter()
    post(port, {"prompt": story(long, 14), "max_tokens": 1, "temperature": 0}, times=lone)
    lone = (lone[0] if lone else time.perf_counter()) - t
    sent, enough, times = threading.Event(), threading.Event(), [[] for _ in range(3)]
    tell = {"max_tokens": 4000, "temperature": 0.9, "seed": 11}
    first = {}

    def long_reader():
        while min(len(t) for t in times) < 80:
            time.sleep(0.01)
        first["sent"] = time.perf_counter()
        got = []
        post(port, {"prompt": story(long, 12), "max_tokens": 1, "temperature": 0}, times=got, sent=sent)
        first["long"] = got[0] if got else time.perf_counter()
        enough.set()

    def short_one():
        sent.wait(60)
        time.sleep(0.1)
        t, got = time.perf_counter(), []
        if post(port, reqs[0], times=got) != alone[0]:
            fail("the short request beside a long prompt differs")
        first["short"], first["short at"] = (got[0] - t) * 1e3, got[0]

    talk = [lambda i=i: post(port, {"prompt": f"Chapter {i}. The old sailor", **tell}, times=times[i], enough=enough) for i in range(3)]
    together([*talk, long_reader, short_one])
    start, end = first["sent"], min(first["long"], *(t[-1] for t in times))  # an answer may end first
    before = [[x for x in t if x < start] for t in times]
    beside = [[x for x in t if start <= x <= end] for t in times]
    speed = lambda t: (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 0.0
    kept = [speed(b) / speed(a) for a, b in zip(before, beside)]
    pause = max(b - a for t in beside for a, b in zip([start, *t], [*t, end]))
    said = (f"a prompt of about {long} tokens is read in {first['long'] - start:.2f} s beside three answers ({lone:.2f} s alone), which keep"
            f" {min(kept):.0%} of their speed or more ({speed(beside[0]):.0f} tokens per second each), longest pause {pause * 1e3:.0f} ms;"
            f" a short request beside it has its first token after {first['short']:.0f} ms")
    if min(kept) < LEAST_SPEED or pause > LONGEST_PAUSE or end - start < 0.5 * lone or end - start > MOST_TIMES * lone or first["short at"] > first["long"]:
        fail("a long prompt holds up the others", said, f"kept {kept}, tokens beside it {list(map(len, beside))}")
    print(f"FEATURE storm: {said}")

    # ---- eight clients with the same long system prompt: one reading serves them all ----
    rules = story(long // 4, 15)
    ask = lambda k: {"messages": [{"role": "system", "content": rules}, {"role": "user", "content": f"What is in room {k * 7}?"}], "max_tokens": 8,
                     "temperature": 0, "enable_thinking": False}
    t = time.perf_counter()
    came = [[] for _ in range(SLOTS)]
    together([lambda k=k: post(port, ask(k), times=came[k]) for k in range(SLOTS)])
    firsts = sorted(x[0] - t for x in came)
    done = [(int(a), int(b)) for a, b in re.findall(r"(\d+) prompt tokens, (\d+) reused", log())[-SLOTS:]]
    said = f"{SLOTS} clients at once with the same system prompt: of {done[0][0]} prompt tokens each, {sorted(b for _, b in done)} were not read; first tokens after {firsts[0] * 1e3:.0f} to {firsts[-1] * 1e3:.0f} ms"
    copies = 2 if "a copy of the model on each card" in log() else 1  # each reads it once
    if sorted(a - b for a, b in done)[-1 - copies] > 200:
        fail("a shared system prompt is read more than once", said)
    print(f"FEATURE storm: {said}")

    # ---- a client that leaves while its prompt is read frees the slot at once ----
    gone = r"(\d+) generated, client left, (\d+) ms"
    before = len(re.findall(gone, log()))
    post(port, {"prompt": story(long, 13), "max_tokens": 50, "temperature": 0}, leave_after=0)
    for _ in range(100):
        ended = re.findall(gone, log())
        if len(ended) > before:
            break
        time.sleep(0.05)
    else:
        fail("the server did not notice that a client left while its prompt was read")
    if ended[-1][0] != "0":
        fail("a client that left while its prompt was read still got tokens", ended[-1])
    if post(port, reqs[4]) != alone[4]:
        fail("the reply after a client left differs")
    if server.poll() is not None:
        fail("the server is gone")
    server.kill()
    server.wait()
    print(f"FEATURE storm: a client that left while its prompt was read was dropped after {ended[-1][1]} ms with no token generated")


if __name__ == "__main__":
    main()
