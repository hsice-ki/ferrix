"""Chats that outlive the server (run by chats.sh). Needs F (ferrix binary), M08, OUT_DIR."""
import http.client, json, os, re, shutil, subprocess, sys, time

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "chats")
KEPT = os.path.join(OUT, "kept")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
server = None


def check(ok, what, got=None):
    if ok:
        return
    print(f"FEATURE FAIL chats: {what}: {got!r}")
    if server:
        server.kill()
        print(open(log, encoding="utf-8", errors="replace").read()[-3000:])
    sys.exit(1)


def start(name, *flags):
    global server, log, port
    log = os.path.join(OUT, name)
    with open(log, "w") as f:
        server = subprocess.Popen([F, "serve", M, "--port", "0", "--ctx", "4096", *flags], stderr=f)
    for _ in range(1200):
        found = re.search(r"serving \S+ on http://127\.0\.0\.1:(\d+)", open(log, encoding="utf-8", errors="replace").read())
        if found:
            port = int(found.group(1))
            return
        check(server.poll() is None, "the server stopped while loading")
        time.sleep(0.25)
    check(False, "the server did not start")


def stop():
    # no time to say goodbye: a crash must not cost the chats either
    server.kill()
    server.wait()


def ask(messages):
    """The answer, and the tokens of the prompt that were not read again."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "max_tokens": 24, "temperature": 0, "enable_thinking": False}), {"Content-Type": "application/json"})
    r = c.getresponse()
    d = json.loads(r.read())
    check(r.status == 200, "status", d)
    again = re.findall(r"(\d+) reused", open(log, encoding="utf-8", errors="replace").read())
    return d["choices"][0]["message"]["content"], int(again[-1]) if again else 0


RULES = " ".join(f"Rule {i}: when a request mentions topic {i}, answer in at most {i % 7 + 3} words." for i in range(1, 101))
first = [{"role": "system", "content": RULES}, {"role": "user", "content": "Name three colors."}]
start("without.log")
one = ask(first)[0]
second = [*first, {"role": "assistant", "content": one}, {"role": "user", "content": "And three animals?"}]
stop()
start("alone.log")
two = ask(second)[0]
stop()

start("with.log", "--chats", KEPT)
check(ask(first)[0] == one, "another first answer with --chats")
for _ in range(240):
    files = [f for f in os.listdir(KEPT) if f.endswith(".chat")]
    if files:
        break
    time.sleep(0.25)
check(len(files) == 1, "no file for the chat", os.listdir(KEPT))
stop()
path = os.path.join(KEPT, files[0])
size = os.path.getsize(path)

start("again.log", "--chats", KEPT)
got, reused = ask(second)
check(got == two, "another second answer after a restart", (got, two))
check(reused > 1000, "the chat was read again after a restart", reused)
stop()

with open(path if os.path.exists(path) else os.path.join(KEPT, next(f for f in os.listdir(KEPT) if f.endswith(".chat"))), "r+b") as f:
    damaged = f.name
    f.seek(os.path.getsize(damaged) // 2)
    b = f.read(1)
    f.seek(-1, 1)
    f.write(bytes([b[0] ^ 16]))
start("damaged.log", "--chats", KEPT)
got, wrong = ask(second)
check(got == two, "another second answer from a damaged file", (got, two))
said = open(log, encoding="utf-8", errors="replace").read()
check("came back from RAM with other bytes" in said or "is not what the card sent there" in said, "nobody noticed the damaged file", said[-1500:])
stop()
print(f"FEATURE chats: after a restart {reused} tokens of the second turn came from a file of {size >> 20} MiB, same answer; a damaged file is noticed")
