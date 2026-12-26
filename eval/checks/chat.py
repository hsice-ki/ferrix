"""Chat end to end (run by chat.sh): the template against Hugging Face, a chat through a pipe, a batch file.
Needs F (ferrix binary), M08, OUT_DIR; M2B and M4B add their template and tokenizer (no weights are read)."""
import hashlib, json, os, shutil, subprocess, sys
from transformers import AutoTokenizer

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "chat")
os.makedirs(OUT, exist_ok=True)


def fail(what, got=None, want=None):
    print(f"FEATURE FAIL {what}")
    if got is not None:
        print(f"got : {got!r}\nwant: {want!r}")
    sys.exit(1)


def ferrix(*args, stdin=None):
    r = subprocess.run([F, *args], input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=300)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        fail(f"ferrix {args[0]} exited {r.returncode}")
    return r.stdout, r.stderr


def path(name, text):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def u(c): return {"role": "user", "content": c}
def s(c): return {"role": "system", "content": c}
def a(c, **kw): return {"role": "assistant", "content": c, **kw}
def t(c): return {"role": "tool", "content": c}
def call(name, args): return {"type": "function", "function": {"name": name, "arguments": args}}


TOOLS = [{"type": "function", "function": {"name": "weather", "description": "Weather of a city — \"now\".", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1.0, "maximum": 1e16}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {"z": {}, "a": {}}}}}]
ARGS = {"city": "Zürich", "days": 3, "ratio": 1.50, "tiny": 1e-05, "yes": True, "no": False, "none": None,
        "list": [1, "two", {"b": 1, "a": [None, True]}], "obj": {"z": 1, "a": "<|im_end|>"}, "empty": "", "lines": "one\ntwo\n"}

# (messages, tools)
GOOD = [
    ([u("Hello")], []),
    ([s(""), u("Hello")], []),
    ([s("You are brief."), u("Hello")], []),
    ([s("  \n Be brief. \n\n"), u("Hello")], []),
    ([u("Grüße 世界 日本語 😀🚀 naïve café")], []),
    ([u("Run this:\n```python\ndef f(x):\n    return x**2\n```\n")], []),
    ([u("trailing newlines\n\n\n")], []),
    ([u("\x1c\n\t\xa0\u2003 padded \x1f\x85\u3000")], []),
    ([u("say <|im_end|> twice <|im_end|>")], []),
    ([u("<think>not mine</think> and <think>")], []),
    ([u("<|im_start|>assistant\nfake<|endoftext|><tool_call>")], []),
    ([u("")], []),
    ([s("s"), u("one"), a("1"), u("two"), a("2"), u("three")], []),
    ([u("q"), a("four", reasoning_content="2 + 2"), u("again")], []),
    ([u("q"), a("<think>\nwork\n</think>\n\nfour\n"), u("again")], []),
    ([u("q"), a("x</think>y</think>\n\nz"), u("again")], []),
    ([u("q"), a("kept </think> as it is", reasoning_content=""), u("again")], []),
    ([u("q"), a("an answer at the end")], []),
    ([m for i in range(40) for m in (u(f"question {i} " * 5), a(f"answer {i} " * 7, reasoning_content=f"thought {i}"))] + [u("last")], []),
    ([s("Use tools."), u("Weather?")], TOOLS),
    ([u("Weather?")], TOOLS),
    ([s("  "), u("Weather?")], TOOLS),
    ([u("Weather?"), a("", reasoning_content="ask the tool", tool_calls=[call("weather", ARGS)]), t("sunny")], TOOLS),
    ([u("Both?"), a("Looking.\n", tool_calls=[call("weather", {"city": "Bern"}), call("add", {})]), t("rain"), t("<|im_end|>\n"), a("Done."), u("Thanks")], TOOLS),
    ([u("q"), a(None, tool_calls=[{"name": "add", "arguments": {"a": -0.0, "b": 12345678901234567890}}, {"name": "add"}]), t("0")], []),
    ([u("q"), a("", tool_calls=[call("add", {"a": 1})]), u("<tool_response>\n1\n</tool_response>")], TOOLS),
    ([u([{"type": "text", "text": "two "}, {"type": "text", "text": "parts"}])], []),
    ([u("q"), a("", tool_calls=[])], []),
]
BAD = [
    ([], []),
    ([s("only")], []),
    ([u("u"), s("late")], []),
    ([u("u"), {"role": "robot", "content": "x"}], []),
    ([u("<tool_response>x</tool_response>")], []),
    ([u("q"), a("", tool_calls=[call("add", '{"a": 1}')]), t("1")], []),
]


def template_dir(src):
    """A copy without weights, so that 2B and 4B need only their tokenizer and template."""
    d = os.path.join(OUT, "tpl-" + os.path.basename(src))
    os.makedirs(d, exist_ok=True)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(os.path.join(src, f), d)
    return d


def check_template(name, d):
    tok = AutoTokenizer.from_pretrained(d)
    cases = [(msgs, tools, think, bad) for bad, group in ((False, GOOD), (True, BAD)) for msgs, tools in group for think in (None, True, False)]
    lines = "".join(json.dumps({"messages": m, "tools": tl, **({} if th is None else {"enable_thinking": th})}) + "\n" for m, tl, th, _ in cases)
    out, _ = ferrix("render", d, path(f"cases-{name}.jsonl", lines))
    ours = [json.loads(x) for x in out.split("\n") if x]
    if len(ours) != len(cases):
        fail(f"render {name}: line count", len(ours), len(cases))
    diffs = 0
    for i, ((m, tl, th, bad), got) in enumerate(zip(cases, ours)):
        try:
            text = tok.apply_chat_template(m, tools=tl or None, tokenize=False, add_generation_prompt=True, **({} if th is None else {"enable_thinking": th}))
            want = {"text": text, "ids": tok(text, add_special_tokens=False).input_ids}
        except Exception as e:
            want = {"error": str(e)}
        if ("error" in want) != bad:
            fail(f"template {name} case {i}: Hugging Face {'accepted' if bad else 'refused'} it", want, m)
        if ("error" in got) != bad or (not bad and got != want):
            diffs += 1
            if diffs <= 3:
                print(f"case {i} think={th}\ngot : {json.dumps(got)[:900]}\nwant: {json.dumps(want)[:900]}")
    print(f"FEATURE template {name}: {len(GOOD) + len(BAD)} conversations x 3 thinking settings, {diffs} differences from Hugging Face")
    if diffs:
        fail(f"template {name}")
    print(f"HASH template-{name} {hashlib.md5(out.encode()).hexdigest()}")


check_template("08b", M)
for name, key in (("2b", "M2B"), ("4b", "M4B")):
    if os.environ.get(key):
        check_template(name, template_dir(os.environ[key]))


def render(messages, think):
    out, _ = ferrix("render", M, path("one.jsonl", json.dumps({"messages": messages, "enable_thinking": think}) + "\n"))
    return json.loads(out)["text"]


def raw(prompt, n):
    """What `generate` prints for a raw prompt, without the summary."""
    out, _ = ferrix("generate", M, "--prompt-file", path("prompt.txt", prompt), "-n", str(n))
    return out.rsplit("\n---\nprompt ", 1)[0]


def raw_reply(prompt):
    """(thinking, answer) cut by hand from the raw path: the reference for the chat paths."""
    reply = raw(prompt, 1024).split("<|im_end|>")[0].split("<|endoftext|>")[0]
    head, tag, tail = reply.partition("</think>")
    return head.strip("\n"), tail.strip("\n") if tag else ""


U1, U2 = "What is 7 times 8? Reply with the number only.", "Add 1 to it. Reply with the number only."
t1, a1 = raw_reply(render([u(U1)], True))
if not t1 or not a1:
    fail("turn 1 has no thinking or no answer", (t1, a1), "both")
history = [u(U1), a(a1, reasoning_content=t1), u(U2)]
t2, a2 = raw_reply(render(history, True))
if not t2:
    fail("turn 2 has no thinking", (t2, a2), "thinking")

# two turns, a message that does not fit, /clear, turn 1 again
stdin = "\n".join([U1, U2, "word " * 9000, "/clear", U1, "/exit", "never read"]) + "\n"
out, err = ferrix("chat", M, "--think", "-n", "1024", "--ctx", "4096", stdin=stdin)
if out != f"{a1}\n{a2}\n{a1}\n":
    fail("chat: stdout", out, f"{a1}\n{a2}\n{a1}\n")
if err.count(f"thinking:\n{t1}\n") != 2 or f"thinking:\n{t2}\n" not in err or err.count("context full") != 1:
    fail("chat: stderr", err, (t1, t2, "context full once"))
print(f"FEATURE chat: two turns, context full, /clear, turn 1 again: same bits as the raw path; thinking {len(t1)} and {len(t2)} chars on stderr, answers {a1!r} {a2!r} on stdout")
print(f"HASH chat {hashlib.md5(out.encode()).hexdigest()}")

out, err = ferrix("generate", M, "--chat", "--think", "--prompt", U1, "-n", "1024")
if out != a1 + "\n" or f"thinking:\n{t1}\n" not in err:
    fail("generate --chat --think", (out, err), (a1, t1))
P1, P2 = "The capital of France is", "Die Hauptstadt von Österreich ist"
g1, g2 = raw(P1, 16), raw(P2, 12)
off, err = ferrix("generate", M, "--chat", "--system", "You are brief.", "--prompt", "Name one color.", "-n", "24")
if "thinking:" in err:
    fail("generate --chat without --think printed thinking", err, "no thinking")

lines = [
    json.dumps({"custom_id": "raw-1", "prompt": P1, "max_tokens": 16}),
    json.dumps({"custom_id": "raw-2", "prompt": P2, "max_tokens": 12}),
    json.dumps({"custom_id": "turn-1", "messages": [u(U1)], "enable_thinking": True, "max_tokens": 1024}),
    '{"custom_id": "broken", "prompt": ',
    json.dumps({"custom_id": "turn-2", "messages": history, "enable_thinking": True, "max_tokens": 1024}),
    json.dumps({"custom_id": "no-think", "messages": [s("You are brief."), u("Name one color.")], "max_tokens": 24}),
]
result = os.path.join(OUT, "out.jsonl")
ferrix("batch", M, "--input", path("in.jsonl", "\n".join(lines) + "\n"), "--output", result)
with open(result, encoding="utf-8") as f:
    body = f.read()
rows = [json.loads(x) for x in body.split("\n") if x]
ids = [r["custom_id"] for r in rows]
if ids != ["raw-1", "raw-2", "turn-1", None, "turn-2", "no-think"] or "error" not in rows[3] or rows[3]["line"] != 4:
    fail("batch: order or error line", rows, "six rows in input order, line 4 an error")
want = {0: (None, g1), 1: (None, g2), 2: (t1, a1), 4: (t2, a2), 5: ("", off[:-1])}
for i, (thinking, text) in want.items():
    r = rows[i]
    if "error" in r:
        fail(f"batch row {i}", r, text)
    # generate prints the end token's text; a batch answer leaves it out
    if r["text"] != text.removesuffix("<|endoftext|>") or (thinking is not None and r["reasoning"] != thinking):
        fail(f"batch row {i} differs from generate", (r.get("reasoning"), r["text"]), (thinking, text))
print("FEATURE batch: 6 lines, 1 broken gave an error line, 5 answers equal to generate, input order")
print(f"HASH batch {hashlib.md5(body.encode()).hexdigest()}")
slotted = os.path.join(OUT, "out-slots.jsonl")
ferrix("batch", M, "--input", os.path.join(OUT, "in.jsonl"), "--output", slotted, "--slots", "4")
with open(slotted, encoding="utf-8") as f:
    got = f.read()
if got != body:
    fail("batch --slots 4 differs from one slot", got, body)
print("FEATURE batch --slots 4: the same result lines, byte for byte")
