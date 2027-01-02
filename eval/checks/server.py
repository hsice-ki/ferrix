"""serve end to end (run by server.sh): a client that uses only the standard library against one server process.
Needs F (ferrix binary), M08, OUT_DIR. transformers is used only to write a prompt of exactly 128 tokens for the speed comparison."""
import hashlib, http.client, json, os, re, signal, socket, statistics, subprocess, sys, threading, time

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "server")
os.makedirs(OUT, exist_ok=True)
server = None


def fail(what, got=None, want=None):
    print(f"FEATURE FAIL {what}")
    if got is not None:
        print(f"got : {got!r}\nwant: {want!r}")
    if server:
        server.kill()
        with open(os.path.join(OUT, "serve.log"), encoding="utf-8", errors="replace") as f:
            print(f.read()[-3000:])
    sys.exit(1)


def check(ok, what, got=None, want=None):
    if not ok:
        fail(what, got, want)


def digest(value):
    return hashlib.md5(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


# ---- the reference: `generate`, before the server starts ----
def generate(*args):
    r = subprocess.run([F, "generate", M, *args], capture_output=True, text=True, encoding="utf-8", timeout=300)
    check(r.returncode == 0, f"generate {args}", r.stderr[-1000:], "exit 0")
    return r.stdout, r.stderr


def raw(out):
    # generate prints the token that ended the text; which ids end one is the model's own list
    return out.rsplit("\n---\nprompt ", 1)[0].removesuffix("<|endoftext|>").removesuffix("<|im_end|>")


POEM, CAPITAL, ASK = "Write a short poem about the sea.", "The capital of France is", "What is 7 times 8? Reply with the number only."
NAMES = "Name three animals."
SAMPLED = {"temperature": 0.9, "top_k": 40, "top_p": 0.95, "seed": 7}
poem = raw(generate("--prompt", POEM, "-n", "40", "--temperature", "0.9", "--top-k", "40", "--top-p", "0.95", "--seed", "7")[0])
capital = raw(generate("--prompt", CAPITAL, "-n", "32")[0])


def chat_reference(*args):
    """(thinking, answer) of one `generate --chat` turn."""
    out, err = generate("--chat", *args)
    thought = err.split("thinking:\n", 1)[1].rsplit("\nprompt ", 1)[0].removesuffix("\n") if "thinking:\n" in err else ""
    return thought, out.removesuffix("\n")


# greedy with thinking, so that a reply has both parts; seeded without, so that the seed shows in an answer
thinking_ref = chat_reference("--think", "--prompt", ASK, "-n", "1024")
check(all(thinking_ref), "generate --chat --think did not give both parts", thinking_ref, "thinking and an answer")
seeded_ref = chat_reference("--no-think", "--prompt", NAMES, "-n", "40", "--temperature", "0.9", "--seed", "11")
check(seeded_ref[1], "generate --chat --no-think gave no answer", seeded_ref, "an answer")

# agents that share a long system prompt and differ after it
SYSTEM = "You are a careful assistant. " + " ".join(f"Rule {i}: when a request mentions topic {i}, answer in at most {i % 7 + 3} words." for i in range(1, 121))
AGENTS = ["Name three colors.", "What is the capital of Italy?", "Say hello in German."]
agent_answers = [generate("--chat", "--no-think", "--system", SYSTEM, "--prompt", q, "-n", "24")[0].removesuffix("\n") for q in AGENTS]

# ---- the server ----
def start(name, *flags):
    """A server process; `server`, `log_path`, NAME and PORT are those of the newest one. False: its --slots do not fit on this card."""
    global server, log_path, NAME, PORT
    log_path = os.path.join(OUT, name)
    with open(log_path, "w") as log_file:
        server = subprocess.Popen([F, "serve", M, "--port", "0", "--ctx", "4096", *flags], stderr=log_file)
    for _ in range(1200):
        found = re.search(r"serving (\S+) on http://127\.0\.0\.1:(\d+)", log())
        if found:
            break
        if server.poll() is not None and "--slots" in flags and "does not fit" in log():
            return False
        check(server.poll() is None, "the server stopped while loading")
        time.sleep(0.25)
    check(found, "the server did not start in 300 s")
    NAME, PORT = found.group(1), int(found.group(2))
    return True


def log():
    with open(log_path, encoding="utf-8", errors="replace") as f:
        return f.read()


start("serve.log")


def connect():
    return http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)


def send(path, body, method="POST"):
    c = connect()
    c.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json"})
    return c


def post(path, body, status=200):
    r = send(path, body).getresponse()
    data = json.loads(r.read())
    check(r.status == status, f"POST {path} {body}: status {r.status}", data, status)
    return data


def events(response):
    """The data of each server-sent event, as it arrives."""
    while True:
        line = response.readline()
        if not line:
            return
        if line.startswith(b"data: "):
            yield line[6:].decode().rstrip("\n")


def stream(path, body):
    """All chunks of a streamed reply, and the time each arrived."""
    r = send(path, {**body, "stream": True}).getresponse()
    check(r.status == 200, f"stream {body}: status {r.status}", r.read() if r.status != 200 else None, 200)
    chunks, times, done = [], [], False
    for data in events(r):
        if data == "[DONE]":
            done = True
            break
        chunks.append(json.loads(data))
        times.append(time.perf_counter())
    check(done, "a stream ended without [DONE]", chunks[-1:], "[DONE]")
    return chunks, times


def joined(chunks, key):
    """The text of a stream: `text` of a completion, `content` or `reasoning_content` of a chat."""
    out = []
    for c in chunks:
        for choice in c["choices"]:
            out.append(choice.get("text") if key == "text" else choice["delta"].get(key))
    return "".join(x for x in out if x)


def complete(prompt, **more):
    d = post("/v1/completions", {"prompt": prompt, **more})
    return d["choices"][0]["text"], d["choices"][0]["finish_reason"], d["usage"]


def chat(text, **more):
    d = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], **more})
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content", ""), m["content"]), d["choices"][0]["finish_reason"], d["usage"]


# ---- the same text as generate, with and without stream ----
r = send("/v1/models", None, "GET").getresponse()
models = json.loads(r.read())
check(r.status == 200 and models["data"][0]["id"] == NAME == os.path.basename(M.rstrip("/")), "/v1/models", models, M)

text, _, _ = complete(POEM, max_tokens=40, model=NAME, **SAMPLED)
check(text == poem, "completion with a seed differs from generate", text, poem)
chunks, _ = stream("/v1/completions", {"prompt": POEM, "max_tokens": 40, **SAMPLED})
check(joined(chunks, "text") == poem, "streamed completion differs from generate", joined(chunks, "text"), poem)
text, _, _ = complete(CAPITAL, max_tokens=32, temperature=0)
check(text == capital, "greedy completion differs from generate", text, capital)

ask = {"enable_thinking": True, "max_tokens": 1024, "temperature": 0}
reply, finish, usage = chat(ASK, **ask)
check(reply == thinking_ref, "chat differs from generate --chat", reply, thinking_ref)
seeded = chat(NAMES, enable_thinking=False, max_tokens=40, temperature=0.9, seed=11)[0]
check(seeded == seeded_ref, "seeded chat differs from generate --chat", seeded, seeded_ref)
chunks, _ = stream("/v1/chat/completions", {"messages": [{"role": "user", "content": ASK}], **ask, "stream_options": {"include_usage": True}})
check((joined(chunks, "reasoning_content"), joined(chunks, "content")) == reply, "streamed chat differs", chunks[-3:], reply)
check(chunks[0]["choices"][0]["delta"] == {"role": "assistant"}, "first chunk", chunks[0], "the role")
cached = [u.pop("prompt_tokens_details")["cached_tokens"] for u in (usage, chunks[-1]["usage"])]
check(chunks[-1]["choices"] == [] and chunks[-1]["usage"] == usage and cached[0] <= cached[1] < usage["prompt_tokens"], "usage chunk", (chunks[-1], cached), usage)
check(all(c["usage"] is None for c in chunks[:-1]) and chunks[-2]["choices"][0]["finish_reason"] == finish, "chunks before the usage", chunks[-2], finish)
print(f"FEATURE server: /v1/models, completions (seeded and greedy) and chat (reasoning_content of {len(reply[0])} chars apart from content {reply[1]!r}; seeded answer of {len(seeded[1])} chars) equal to generate, streamed too; include_usage in its own last chunk")
print(f"HASH server-text {digest([poem, capital, thinking_ref, seeded_ref])}")


# ---- /unload gives the card back; the next request loads the model again and gets the same ----
def card_mib():
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    r = subprocess.run(["nvidia-smi", "-i", card, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(r.stdout) if card and r.returncode == 0 else None


before = [complete(CAPITAL, max_tokens=32, temperature=0)[0], complete(POEM, max_tokens=24, **SAMPLED)[0]]
loaded = card_mib()
post("/unload", {})
for _ in range(200):
    if "model unloaded" in log():
        break
    time.sleep(0.1)
check("model unloaded" in log(), "the server did not unload", log()[-600:])
unloaded = card_mib()
check(loaded is None or loaded - unloaded > 300, "unloading freed too little of the card (MiB before, after)", [loaded, unloaded], "more than 300 less")
check([complete(CAPITAL, max_tokens=32, temperature=0)[0], complete(POEM, max_tokens=24, **SAMPLED)[0]] == before and "loaded again" in log(), "replies after a reload differ", log()[-600:])
print(f"FEATURE server /unload: the card held {loaded} MiB loaded and {unloaded} MiB unloaded; the same replies after the reload")

# ---- --restart: a server that is killed comes back with the same replies, and leaves with its parent ----
def children(of):
    found = []
    for d in os.listdir("/proc"):
        try:
            with open(f"/proc/{d}/stat") as f:
                if int(f.read().rsplit(")", 1)[1].split()[1]) == of:
                    found.append(int(d))
        except (OSError, ValueError, IndexError):
            pass
    return found


def until(ok, what):
    for _ in range(1200):
        if ok():
            return
        time.sleep(0.25)
    check(False, what, log()[-600:])


server.kill()
server.wait()
start("serve-restart.log", "--restart")
first = complete(CAPITAL, max_tokens=32, temperature=0)[0]
[child] = children(server.pid)
os.kill(child, signal.SIGKILL)
until(lambda: len(re.findall("serving \\S+ on", log())) == 2, "--restart did not bring the server back")
PORT = int(re.findall(r"on http://127\.0\.0\.1:(\d+)", log())[-1])
check(complete(CAPITAL, max_tokens=32, temperature=0)[0] == first == capital and "the server died" in log(), "--restart: another reply after the restart")
[child] = children(server.pid)
server.kill()
server.wait()
until(lambda: not os.path.exists(f"/proc/{child}") or open(f"/proc/{child}/stat").read().rsplit(")", 1)[1].split()[0] == "Z", "the server outlived its parent")
time.sleep(1)
print("FEATURE server --restart: a killed server came back with the same reply, and stopped with its parent")
start("serve.log")

# ---- /v1/decisions: the odds of fixed answers, the same for a question alone and beside others ----
facts = "The report was written on a Tuesday. The box is red and holds three keys."
asked = [{"type": "choice", "question": "What colour is the box?", "choices": ["blue", "red", "green"]}, {"type": "predicate", "question": "Does the box hold keys?"}]
both = post("/v1/decisions", {"evidence": facts, "questions": asked})["answers"]
alone_each = [post("/v1/decisions", {"evidence": facts, "questions": [q]})["answers"][0] for q in asked]
check(both == alone_each, "/v1/decisions: a question got other odds beside another one", both, alone_each)
check(both[0]["best"] == 1 and abs(sum(both[0]["probabilities"]) - 1) < 1e-12 and both[1]["yes"] > 0.5 and all(0 < a["label_mass"] <= 1 for a in both), "/v1/decisions: odds", both, "red, yes")
post("/v1/decisions", {"evidence": facts, "questions": [{"type": "choice", "question": "q", "choices": ["one"]}]}, status=400)
print(f"FEATURE server /v1/decisions: red {both[0]['probabilities'][1]:.4f} (label mass {both[0]['label_mass']:.4f}), yes {both[1]['yes']:.4f}; the same alone and together")
print(f"HASH server-decisions {digest(both)}")

# ---- --request-log and replay: the same tokens again, and a changed log is noticed ----
requests_log = os.path.join(OUT, "requests.jsonl")
if os.path.exists(requests_log):
    os.remove(requests_log)
server.kill()
server.wait()
start("serve-record.log", "--request-log", requests_log)
complete(CAPITAL, max_tokens=24, temperature=0)
complete(POEM, max_tokens=24, n=2, temperature=1.1)  # no seed: the log has the one the server drew
chat(ASK, **{"max_tokens": 48, **ask})
server.kill()
server.wait()
r = subprocess.run([F, "replay", M, requests_log], capture_output=True, text=True, timeout=900)
check(r.returncode == 0 and r.stdout.count("the same") == 4, "replay of the request log", r.stdout[-800:] + r.stderr[-800:], "4 replies the same")
with open(requests_log) as f:
    lines = [json.loads(x) for x in f]
next(x for x in lines if "end" in x)["ids"][0] += 1
with open(requests_log, "w") as f:
    f.write("".join(json.dumps(x) + "\n" for x in lines))
r = subprocess.run([F, "replay", M, requests_log, "--id", "1"], capture_output=True, text=True, timeout=900)
check(r.returncode != 0 and "DIFFERS from token 0" in r.stdout, "replay did not notice a changed token", r.stdout[-800:] + r.stderr[-800:], "DIFFERS")
print("FEATURE server --request-log: replay gives the same tokens for 4 replies, sampled without a seed too, and notices a changed one")
start("serve.log")

# ---- eight clients at once get what each gets alone ----
jobs = []
for i, (p, extra) in enumerate([(POEM, SAMPLED), (CAPITAL, {"temperature": 0}), ("def fibonacci(n):", {"temperature": 1.2, "top_p": 0.9, "seed": 3}),
                                 ("Once upon a time,", {"temperature": 0.8, "min_p": 0.05, "seed": 4})]):
    jobs.append(lambda p=p, extra=extra, n=40 + i: complete(p, max_tokens=n, **extra))  # n bound now: `i` is reused below
for q, extra in [("Name three colors.", {"temperature": 0}), ("Say hello in German.", {"temperature": 0.7, "seed": 5}),
                 ("What is the capital of Italy?", {"temperature": 1.0, "top_k": 20, "seed": 6}), (ASK, ask)]:
    jobs.append(lambda q=q, extra=extra: chat(q, **{"max_tokens": 48, **extra}))
alone = [job() for job in jobs]


def at_once(calls):
    """What each call returns when all run at the same time."""
    out, errors = [None] * len(calls), []

    def client(i):
        try:
            out[i] = calls[i]()
        except BaseException as e:  # SystemExit from fail() in a thread too
            errors.append(repr(e))

    threads = [threading.Thread(target=client, args=(i,)) for i in range(len(calls))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check(not errors, "a concurrent client failed", errors, [])
    return out


together = at_once(jobs)
for i, (a, b) in enumerate(zip(alone, together)):
    check(a == b, f"client {i} got something else among 8 than alone", b, a)
print("FEATURE server: 8 clients at once each got exactly the reply they get alone")
print(f"HASH server-eight {digest(together)}")

# ---- agents that share a long start: the same text, and only the first ones read all of it ----
first_token = []
for turn in range(3):
    for q, want in zip(AGENTS, agent_answers):
        t0 = time.perf_counter()
        chunks, times = stream("/v1/chat/completions", {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}], "enable_thinking": False,
                                                        "max_tokens": 24, "temperature": 0, "stream_options": {"include_usage": True}})
        check(joined(chunks, "content") == want, f"agent {q!r} in round {turn}", joined(chunks, "content"), want)
        first_token.append((next(t for c, t in zip(chunks, times) if c["choices"] and c["choices"][0]["delta"].get("content")) - t0) * 1e3)
        shared = chunks[-1]["usage"]["prompt_tokens"]
check(statistics.median(first_token[3:]) < first_token[0] / 2, "a shared start was read again", first_token, "less than half the time of the first")
print(f"FEATURE server: 3 agents with the same system prompt ({shared} prompt tokens) get the text of generate; first token {first_token[0]:.0f} ms, once the start is held {statistics.median(first_token[3:]):.0f} ms")
print(f"HASH server-agents {digest(agent_answers)}")

# ---- stop strings ----
COUNT = "Count slowly: one, two, three,"
greedy = {"max_tokens": 40, "temperature": 0}
full, _, used = complete(COUNT, **greedy)
pieces = [c["choices"][0]["text"] for c in stream("/v1/completions", {"prompt": COUNT, **greedy})[0]]
check("".join(pieces) == full, "streamed pieces", pieces, full)
# a stop string that no single piece holds, so it is split over tokens
stop = next((full[i:i + 7] for i in range(len(full) // 3, len(full) - 7) if full.find(full[i:i + 7]) == i and not any(full[i:i + 7] in p for p in pieces)), None)
check(stop, "no stop string to try", full, "a piece of the text over two tokens")
want = full[:full.find(stop)]
for stops in (stop, ["\u0001never", stop]):
    text, finish, u = complete(COUNT, stop=stops, **greedy)
    check((text, finish) == (want, "stop") and u["completion_tokens"] < used["completion_tokens"], f"stop {stops!r}", (text, finish, u), (want, "stop"))
chunks, _ = stream("/v1/completions", {"prompt": COUNT, "stop": [stop], **greedy})
check(joined(chunks, "text") == want and chunks[-1]["choices"][0]["finish_reason"] == "stop", f"streamed stop {stop!r}", joined(chunks, "text"), want)
text, finish, _ = complete(COUNT, stop=["\u0001never", full[-3:] + "\u0001"], **greedy)
check((text, finish) == (full, "length"), "a stop string that never completes", (text, finish), (full, "length"))
# without thinking: the 4B thinks by default, and 60 tokens would all be reasoning
(_, listed), _, _ = chat("Name the days of the week.", max_tokens=60, temperature=0, enable_thinking=False)
mark = listed[len(listed) // 2:][:6]
(_, cut), finish, _ = chat("Name the days of the week.", max_tokens=60, temperature=0, enable_thinking=False, stop=mark)
check((cut, finish) == (listed[:listed.find(mark)], "stop"), f"chat stop {mark!r}", cut, listed[:listed.find(mark)])
print(f"FEATURE server: stop strings cut the text, split over tokens too ({stop!r}), in completions, chat and streams; one that never completes changes nothing")
print(f"HASH server-stop {digest([want, cut])}")

# ---- a client that leaves ----
LONG = {"prompt": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,", "max_tokens": 3000, "temperature": 0}


def left_lines():
    return [int(n) for n in re.findall(r"(\d+) generated, client left", log())]


def wait_for(what, ok):
    for _ in range(400):
        if ok():
            return
        time.sleep(0.05)
    fail(what)


def start_long(streaming):
    c = send("/v1/completions", {**LONG, "stream": streaming})
    if streaming:
        r = c.getresponse()
        e = events(r)
        for _ in range(3):
            next(e)
        return lambda: (r.close(), c.close())
    time.sleep(0.5)
    return c.close


stopped_after = []
for round_, streaming in enumerate((True, False), 1):
    seen = len(left_lines())
    leave = start_long(streaming)
    # one that queues behind it and leaves too, and one that stays
    impatient = send("/v1/completions", LONG)
    stayed = []
    t = threading.Thread(target=lambda: stayed.append(complete(CAPITAL, max_tokens=32, temperature=0)[0]))
    t.start()
    time.sleep(0.3)
    impatient.close()
    t0 = time.perf_counter()
    leave()
    t.join(60)
    check(stayed == [capital], "the client behind one that left", stayed, capital)
    wait_for("the engine did not log the client that left", lambda: len(left_lines()) > seen)
    stopped_after.append(left_lines()[seen])
    check(left_lines()[seen] < 3000 and time.perf_counter() - t0 < 10, "the request did not stop when its client left", (left_lines()[seen:], time.perf_counter() - t0), "a few hundred tokens")
    wait_for("the queued client that left was not dropped", lambda: log().count("the client left while it waited") + len(left_lines()) >= 2 * round_)
print(f"FEATURE server: a client that leaves stops its request (streamed after {stopped_after[0]} tokens, plain after {stopped_after[1]} of 3000) and the next one is unhurt")

# ---- a full queue answers 503 ----
leave = start_long(True)
waiting = [send("/v1/completions", {"prompt": CAPITAL, "max_tokens": 1, "temperature": 0}) for _ in range(32)]
time.sleep(1.0)
refused = post("/v1/completions", {"prompt": CAPITAL, "max_tokens": 1}, status=503)
check("waiting" in refused["error"]["message"], "503 message", refused, "the queue is full")
leave()
statuses = [c.getresponse().status for c in waiting]
check(statuses == [200] * 32, "queued requests", statuses, "32 x 200")
print(f"FEATURE server: 32 requests wait, one more gets 503 ({refused['error']['message']!r}); the 32 are then served")


# ---- bad requests ----
def exchange(payload, shut=False):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=40)
    try:
        s.sendall(payload)
        if shut:
            s.shutdown(socket.SHUT_WR)
        data = b""
        while chunk := s.recv(65536):
            data += chunk
    finally:
        s.close()
    return int(data.split()[1]) if data.startswith(b"HTTP/1.1 ") else None, data.partition(b"\r\n\r\n")[2]


def request(path, body, method="POST"):
    return f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body


C, CH = "/v1/completions", "/v1/chat/completions"
idle = socket.create_connection(("127.0.0.1", PORT))  # a client that never finishes its headers must not hold up the others
idle.sendall(b"POST /v1/compl")
bad = [
    (b"GET /v1/models HTTP/1.1\r\nHost: evil.example\r\n\r\n", 403, None),
    (b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\nContent-Length: 2\r\n\r\n{}", 403, None),
    (b"garbage\r\n\r\n", 400, None), (b"POST /v1/completions HTTP/1.1\r\n\r\n", 411, None),
    (b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n", 411, None),
    (b"POST /v1/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n", 400, None),
    (b"POST /v1/completions HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n" + b"x" * 100000, 413, None),
    (b"GET /v1/models HTTP/1.1\r\nX: " + b"y" * 20000 + b"\r\n\r\n", 431, None),
    (b"\xff\xfe\x00\r\n\r\n", 400, None), (request(C, b'{"prompt": "\xff\xfe"}'), 400, None), (request(C, b"{not json"), 400, None),
    (request(C, b"[" * 200000), 400, None), (request("/v1/nothing", b"{}"), 404, None), (request(C, b"", "GET"), 405, None),
]
for body, path, field in [
    ({"prompt": "a", "logit_bias": {"x": 1}}, C, "logit_bias"), ({"prompt": "a", "temperature": -1}, C, "temperature"), ({"prompt": "a", "top_p": 2}, C, "top_p"),
    ({"prompt": "a", "best_of": 2}, C, "best_of"), ({"prompt": "a", "max_tokens": 100000}, C, "max_tokens"), ({"prompt": "word " * 5000}, C, "prompt"),
    ({"prompt": "a", "stream_options": {"include_usage": True}}, C, "stream_options"), ({"prompt": "a", "model": "gpt-9"}, C, "model"),
    ({"messages": [{"role": "user", "content": "a"}], "tools": []}, CH, "tools"), *([] if "qwen4" in M.lower() else [({"messages": [{"role": "system", "content": "a"}]}, CH, "messages")]),  # the template of Qwen4 takes it
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, CH, "messages"),
]:
    bad.append((request(path, json.dumps(body).encode()), 400, field))
for payload, status, field in bad:
    got, body = exchange(payload)
    check(got == status, f"bad request {payload[:120]!r}", (got, body[:300]), status)
    if field:
        check(json.loads(body)["error"]["param"] == field, f"the error does not name {field}", body, field)
got, body = exchange(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 50\r\n\r\nshort", shut=True)
check(got == 400, "a body shorter than its length", (got, body), 400)
check(complete(CAPITAL, max_tokens=32, temperature=0)[0] == capital and server.poll() is None, "the server after bad requests")
idle.close()
print(f"FEATURE server: {len(bad) + 1} bad requests refused with the right status and field, an idle half request held nobody up, the server still answers")

# ---- speed: through the server against bench, 128 prompt tokens and 128 generated ----
from transformers import AutoTokenizer

# a GGUF file has no tokenizer folder: HF_DIR, the unquantized model's, gives the same ids and, for tool calls with object arguments, the same prompts
TOK = os.environ.get("HF_DIR", M)
tok = AutoTokenizer.from_pretrained(TOK)
ids = tok("The quick brown fox jumps over the lazy dog while the engine measures throughput. " * 64, add_special_tokens=False).input_ids[:128]
first, rate = [], []
for _ in range(4):
    t0 = time.perf_counter()
    chunks, times = stream("/v1/completions", {"prompt": tok.decode(ids), "max_tokens": 128, "temperature": 0, "stream_options": {"include_usage": True}})
    u = chunks[-1]["usage"]
    check(u["prompt_tokens"] == 128, "prompt length", u, 128)
    texts = [t for c, t in zip(chunks, times) if c["choices"] and c["choices"][0]["text"]]
    first.append((texts[0] - t0) * 1e3)
    rate.append((u["completion_tokens"] - 1) / (texts[-1] - texts[0]))
check(server.poll() is None, "the server stopped")
server.kill()
server.wait()
r = subprocess.run([F, "bench", M, "--label", "server-check", "--prompt-tokens", "128", "-n", "128", "--reps", "3"], capture_output=True, text=True, timeout=300, cwd=OUT)
prefill = re.search(r"prefill 128 tok: ([\d.]+) ms mean", r.stdout)
decode = re.search(r"decode: ([\d.]+) ms/tok", r.stdout)
check(r.returncode == 0 and prefill and decode, "bench", r.stdout[-1000:] + r.stderr[-1000:], "prefill and decode lines")
# the first round warms up, as in bench
print(f"FEATURE server speed (128 in, {u['completion_tokens']} out): first token {statistics.median(first[1:]):.1f} ms (bench prefill {prefill.group(1)} ms), "
      f"{statistics.median(rate[1:]):.1f} tok/s through the server (bench {1000 / float(decode.group(1)):.1f} tok/s)")

# ---- with --slots the clients share decode steps, and each still gets exactly the reply it gets alone ----
# 8 slots of 4,096 tokens and their saved states do not fit next to the weights of the bf16 4B on 12 GB and of the Q8_0 4B on 8 GB
SLOTS = next((n for n in (8, 4) if start("serve-slots.log", "--slots", str(n))), 0)
check(SLOTS, "neither 8 nor 4 slots fit")
for n in (SLOTS // 2, SLOTS):
    for i, (a, b) in enumerate(zip(alone, at_once(jobs[:n]))):
        check(a == b, f"--slots {SLOTS}: client {i} got something else among {n} than alone", b, a)
# one that stops at a stop string, and one whose client leaves in the middle, next to three that stay
leave = start_long(True)
got = at_once([lambda: complete(COUNT, stop=stop, **greedy)[:2], *jobs[:3]])
leave()
check(got == [(want, "stop"), *alone[:3]], f"--slots {SLOTS}: replies next to a long request", got, [(want, "stop"), *alone[:3]])
wait_for("--slots: the engine did not log the client that left", lambda: len(left_lines()) == 1)
check(left_lines()[0] < 3000 and complete(CAPITAL, max_tokens=32, temperature=0)[0] == capital and server.poll() is None, f"--slots {SLOTS}: the server after a client left", left_lines(), "under 3000")
server.kill()
server.wait()
print(f"FEATURE server --slots {SLOTS}: {SLOTS // 2} and {SLOTS} clients at once each got exactly the reply they get alone; a stop string and a client that left ({left_lines()[0]} tokens) changed no other reply")
