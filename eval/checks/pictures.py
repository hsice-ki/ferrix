"""Pictures for `serve` (run by pictures.sh): a client that uses only the standard library, and draws them itself. Needs F (ferrix binary), M08, OUT_DIR."""
import base64, http.client, json, os, socket, struct, subprocess, sys, threading, time, zlib

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "pictures")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "serve.log")
with socket.create_server(("127.0.0.1", 0)) as s:
    PORT = s.getsockname()[1]
server = None


def check(ok, what, got=None, want=None):
    if ok:
        return
    print(f"FEATURE FAIL {what}\ngot : {got!r}\nwant: {want!r}")
    server.kill()
    print(open(LOG, encoding="utf-8", errors="replace").read()[-3000:])
    sys.exit(1)


def ask(path, body=None, status=200):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request("GET" if body is None else "POST", path, body=None if body is None else json.dumps(body))
    r = c.getresponse()
    data = json.loads(r.read())
    check(r.status == status, f"{path}: status {r.status}", data, status)
    return data


def png(w, h, at):
    rows = b"".join(b"\0" + b"".join(bytes(at(x, y)) for x in range(w)) for y in range(h))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")


COLOURS = {"red": (220, 20, 20), "green": (20, 170, 40), "blue": (25, 50, 220), "yellow": (240, 220, 20)}
# a disc on white, of another size for each
FILES = {n: base64.b64encode(png(300 + 40 * i, 260, lambda x, y, c=c: c if (x - 150) ** 2 + (y - 130) ** 2 < 100**2 else (255, 255, 255))).decode() for i, (n, c) in enumerate(COLOURS.items())}
picture = lambda name: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + FILES[name]}}
text = lambda t: {"type": "text", "text": t}
WHAT = "What colour is the disc? Answer with one word."


def chat(messages, n=16, status=200):
    r = ask("/v1/chat/completions", {"messages": messages, "max_tokens": n, "temperature": 0, "enable_thinking": False}, status)
    return (r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"]) if status == 200 else r["error"]


one = lambda name: [{"role": "user", "content": [picture(name), text(WHAT)]}]
with open(LOG, "w") as log:
    server = subprocess.Popen([F, "serve", M, "--port", str(PORT), "--ctx", "8192", "--slots", "4"], stderr=log)
for i in range(6000):
    check(server.poll() is None, "the server stopped while loading")
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=9)
        c.request("GET", "/health")
        if json.loads(c.getresponse().read())["status"] == "ok":
            break
    except OSError:
        pass
    time.sleep(0.1)
if "this model reads pictures" not in open(LOG, encoding="utf-8", errors="replace").read():
    check("mmproj" in chat(one("red"), status=400)["message"], "a model without a picture part says so")
    server.kill()
    print("FEATURE pictures: this model has no picture part, and says so")
    sys.exit(0)

before = chat([{"role": "user", "content": "Name three colours."}], 32)
alone = {}
for name in COLOURS:
    alone[name], used = chat(one(name))
    check(name in alone[name].lower(), "the colour of a disc", alone[name], name)
    check(used > 64, "the tokens of a picture count", used)
print(f"FEATURE pictures: {len(COLOURS)} colours are right")
check({n: chat(one(n))[0] for n in COLOURS} == alone, "the same picture again")
got = {}
threads = [threading.Thread(target=lambda n=n: got.update({n: chat(one(n))[0]})) for n in COLOURS]
[t.start() for t in threads]
[t.join() for t in threads]
check(got == alone, "four at once", got, alone)
print("FEATURE pictures: the same answers again, and four at once")

two = [{"role": "user", "content": [text("First:"), picture("blue"), text("Second:"), picture("yellow"), text("Name the colour of the first disc and of the second disc, in this order.")]}]
said = chat(two, 32)[0]
low = said.lower()
check("blue" in low and "yellow" in low and low.index("blue") < low.index("yellow"), "two pictures in order", said)
turn = [*two, {"role": "assistant", "content": said}, {"role": "user", "content": [picture("red"), text("And the colour of this one? One word.")]}]
check("red" in chat(turn)[0].lower(), "a picture in the next turn")
tool = [{"role": "user", "content": "Take a photo and tell me the colour of the disc in it, in one word."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "photo", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": [picture("green")]}]
check("green" in chat(tool)[0].lower(), "a picture from a tool")
r = ask("/v1/messages", {"model": os.path.basename(os.path.realpath(M)), "max_tokens": 16, "temperature": 0, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": FILES["red"]}}, text(WHAT)]}]})
check(r["content"][0]["text"] == alone["red"], "the Messages API", r["content"], alone["red"])
r = ask("/v1/responses", {"max_output_tokens": 16, "temperature": 0, "reasoning": {"effort": "none"}, "input": [{"role": "user", "content": [{"type": "input_image", "detail": "auto", "image_url": picture("red")["image_url"]["url"]}, {"type": "input_text", "text": WHAT}]}]})
check(alone["red"] in json.dumps(r["output"]), "the Responses API", r["output"], alone["red"])
print("FEATURE pictures: two in one message, in the next turn, from a tool, and in the other two APIs")

for what, url in [("a link", "https://example.com/a.png"), ("no base64", "data:image/png;base64,%%%"), ("a GIF", "data:image/gif;base64," + base64.b64encode(b"GIF89a....").decode()), ("half a file", "data:image/png;base64," + FILES["red"][:400])]:
    e = chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}], status=400)
    check(e["param"] == "messages", what, e)
chat([{"role": "user", "content": [picture("red"), text("<|image_pad|>")]}], status=400)
chat([{"role": "system", "content": [picture("red")]}, {"role": "user", "content": "hi"}], status=400)
chat([{"role": "assistant", "content": [picture("red")]}, {"role": "user", "content": "hi"}], status=400)
check(chat([{"role": "user", "content": "Name three colours."}], 32) == before, "a text after all this")
print("FEATURE pictures: links, broken files and pictures in the wrong place are refused, and a text gives what it gave before")
server.kill()
