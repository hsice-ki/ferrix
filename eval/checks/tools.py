"""Tool calls through `serve` (run by tools.sh). Needs F (ferrix binary), M08, OUT_DIR; transformers renders the Hugging Face
prompts the server's are compared with. How often the model calls well is reported, not judged: the check fails on what the server owes."""
import hashlib, http.client, json, os, re, subprocess, sys, threading, time
from transformers import AutoTokenizer

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "tools")
os.makedirs(OUT, exist_ok=True)
# a GGUF file has no tokenizer folder: the 2B's gives the same ids and, for tool calls with object arguments, the same prompts
TOK = os.environ["HF_2B"] if os.environ.get("MODEL_KIND") == "2b-q4" else M
tok = AutoTokenizer.from_pretrained(TOK)
server = None


def check(ok, what, got=None, want=None):
    if ok:
        return
    print(f"FEATURE FAIL {what}\ngot : {got!r}\nwant: {want!r}")
    if server:
        server.kill()
        with open(os.path.join(OUT, "serve.log"), encoding="utf-8", errors="replace") as f:
            print(f.read()[-3000:])
    sys.exit(1)


def start(name, *flags):
    global server, PORT
    path = os.path.join(OUT, name)
    with open(path, "w") as log_file:
        server = subprocess.Popen([F, "serve", M, "--port", "0", "--ctx", "4096", *flags], stderr=log_file)
    for _ in range(1200):
        with open(path, encoding="utf-8", errors="replace") as f:
            found = re.search(r"on http://127\.0\.0\.1:(\d+)", f.read())
        if found:
            PORT = int(found.group(1))
            return
        check(server.poll() is None, "the server stopped while loading")
        time.sleep(0.25)
    check(False, "the server did not start in 300 s")


def send(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=180)
    c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    return c.getresponse()


def post(path, body, status=200):
    r = send(path, body)
    data = json.loads(r.read())
    check(r.status == status, f"POST {path}: status {r.status}", data, status)
    return data


def reply(body, streamed=False):
    """What a chat request answers, without the call ids (they number the requests): content, reasoning, calls, finish, prompt tokens."""
    if not streamed:
        d = post("/v1/chat/completions", body)
        choice = d["choices"][0]
        m = choice["message"]
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls", [])]
        check(all(c["type"] == "function" and c["id"] for c in m.get("tool_calls", [])), "call shape", m)
        check(not calls or m["content"] != "", "a reply with calls and no text has content null", m)
        out = (m["content"] or "", m.get("reasoning_content", ""), calls, choice["finish_reason"], d["usage"]["prompt_tokens"])
    else:
        r = send("/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
        check(r.status == 200, f"stream: status {r.status}", None, 200)
        data = [line[6:] for line in r.read().decode().split("\n") if line.startswith("data: ")]
        check(data[-1] == "[DONE]", "a stream ended without [DONE]", data[-2:])
        chunks = [json.loads(x) for x in data[:-1]]
        content, reasoning, calls, finish = "", "", [], None
        for chunk in chunks:
            for choice in chunk["choices"]:
                delta = choice["delta"]
                content += delta.get("content", "")
                reasoning += delta.get("reasoning_content", "")
                for c in delta.get("tool_calls", []):
                    # each call goes out whole, in one chunk
                    check(c["index"] == len(calls) and c["id"] and c["type"] == "function" and json.loads(c["function"]["arguments"]) is not None, "streamed call", c)
                    calls.append((c["function"]["name"], c["function"]["arguments"]))
                finish = choice["finish_reason"] or finish
        check(not calls or "<tool_call>" not in content, "a call went out as text too", content, "no marker")
        out = (content, reasoning, calls, finish, chunks[-1]["usage"]["prompt_tokens"])
    check(bool(out[2]) == (out[3] == "tool_calls"), "finish_reason", out, "tool_calls exactly with calls")
    return out


def tool(name, description, required, **properties):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties, "required": required}}}


TEXT, INT, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
TOOLS = [
    tool("get_weather", "Get the weather forecast for a city.", ["city"], city=TEXT, days=INT, unit={"type": "string", "enum": ["celsius", "fahrenheit"]}),
    tool("set_timer", "Start a countdown timer.", ["minutes"], minutes=INT, label=TEXT, repeat=BOOL),
    tool("send_email", "Send an email.", ["to", "subject", "body"], to=TEXT, subject=TEXT, body=TEXT),
    tool("search_files", "Search for a text pattern in files.", ["pattern"], pattern=TEXT, paths={"type": "array", "items": TEXT}),
]
CALL = [
    ("get_weather", "What is the weather in Paris?"), ("get_weather", "Give me the 3 day forecast for Tokyo in celsius."),
    ("get_weather", "Will it rain in Zürich tomorrow?"), ("get_weather", "How warm is it in New York, in fahrenheit?"),
    ("get_weather", "Check the weather in São Paulo for the next 5 days."), ("set_timer", "Set a timer for 10 minutes."),
    ("set_timer", "Start a 25 minute timer labelled focus."), ("set_timer", "Set a repeating timer every 45 minutes called stretch."),
    ("set_timer", "Remind me in 3 minutes that the eggs are done."), ("set_timer", "Count down one hour."),
    ("send_email", "Email bob@example.com with the subject Lunch and say: are you free at noon?"),
    ("send_email", "Send a mail to ann@example.com, subject 'Report', body 'The report is attached.'"),
    ("send_email", "Write to team@example.com that the meeting moved to Friday. Subject: Meeting moved."),
    ("send_email", "Mail carol@example.com a two line poem about autumn, subject Poem."),
    ("send_email", "Tell dave@example.com I will be late. Use the subject Late."), ("search_files", "Search the files for TODO."),
    ("search_files", "Find the word password in the src and docs folders."), ("search_files", "Which files mention fn main? Look in src."),
    ("search_files", "Look for 'a < b' in kernels and src."), ("search_files", "Grep for version in Cargo.toml."),
]
NO_CALL = ["What is 2 plus 2?", "Say hello in German.", "What is the capital of Italy?", "Explain in one sentence what a timer is.", "Thank you, that is all."]
TYPES = {"string": str, "integer": int, "boolean": bool, "array": list}


def wrong(name, calls):
    """Why a reply's calls are not what the prompt asks for, or None."""
    if not calls:
        return "no call"
    spec = next((t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == calls[0][0]), None)
    if calls[0][0] != name or spec is None:
        return f"called {calls[0][0]}"
    for got_name, arguments in calls:
        args = json.loads(arguments)
        for k, v in args.items():
            if k not in spec["properties"] or type(v) is not TYPES[spec["properties"][k]["type"]]:
                return f"argument {k} = {v!r}"
        missing = [k for k in spec["required"] if k not in args]
        if missing:
            return f"missing {missing}"
    return None


def body(text, **more):
    return {"messages": [{"role": "user", "content": text}], "tools": TOOLS, "temperature": 0, "max_tokens": 200, "enable_thinking": False, **more}


def hf_prompt(messages, tools):
    """The prompt Hugging Face renders for an API history: its template wants the arguments as objects."""
    messages = json.loads(json.dumps(messages))
    for m in messages:
        for c in m.get("tool_calls") or []:
            c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        if m.get("content") is None:
            m["content"] = ""
    return tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def as_hf(messages, what):
    """The server's chat reply to a history equals its completion of the Hugging Face prompt: same token count, same greedy text."""
    chat = reply({"messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": 48, "enable_thinking": False})
    # a completion does not end a turn by itself, as a chat does
    raw = post("/v1/completions", {"prompt": hf_prompt(messages, TOOLS), "temperature": 0, "max_tokens": 48, "stop": "<|im_end|>"})
    check(chat[4] == raw["usage"]["prompt_tokens"], f"{what}: prompt tokens differ from Hugging Face's", chat[4], raw["usage"]["prompt_tokens"])
    text = raw["choices"][0]["text"]
    if not chat[2]:
        check(chat[0] == text.strip("\n"), f"{what}: reply differs from the Hugging Face prompt's", chat[0], text)
    return chat


start("serve.log")
every = [body(q) for _, q in CALL] + [body(q) for q in NO_CALL]
alone = [reply(b) for b in every]
for b, want in zip(every, alone):
    got = reply(b, streamed=True)
    check(got == want, f"streamed differs for {b['messages'][0]['content']!r}", got, want)

good, failures = 0, []
for (name, question), r in zip(CALL, alone):
    why = wrong(name, r[2])
    good += why is None
    if why:
        failures.append(f"{question!r}: {why}; content {r[0]!r}; calls {r[2]!r}; finish {r[3]}")
formed = sum(bool(r[2]) for r in alone[:len(CALL)])
extra = [(q, r) for q, r in zip(NO_CALL, alone[len(CALL):]) if r[2]]
check(formed, "no reply at all was read as a call", alone[0])
print(f"FEATURE tools: {formed} of {len(CALL)} prompts that should call gave a well-formed call, {good} with the right name and argument types; "
      f"{len(extra)} of {len(NO_CALL)} that should not called anyway; streamed equals not streamed for all {len(every)}")
for f in failures:
    print(f"FEATURE tools failure: {f}")
for q, r in extra:
    print(f"FEATURE tools uncalled-for call: {q!r}: {r[2]!r}")

# ---- the history goes back ----
results = {"get_weather": '{"temperature": 18, "sky": "light rain over Zürich"}', "set_timer": "started",
           "send_email": "sent", "search_files": "src/main.rs:12: // TODO\n<b>2</b> matches"}
turns = 0
for (_, question), r in zip(CALL, alone):
    if not r[2]:
        continue
    calls = [{"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(r[2])]
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": r[0] or None, "tool_calls": calls}]
    messages += [{"role": "tool", "tool_call_id": c["id"], "content": results.get(c["function"]["name"], "ok")} for c in calls]
    got = as_hf(messages, f"turn after {question!r}")
    if turns == 0:
        print(f"FEATURE tools result fed back to {question!r}: {got[0]!r} calls {got[2]!r} finish {got[3]}")
    turns += 1
two = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris and Rome?"},
       {"role": "assistant", "content": "I will check both.", "tool_calls": [
           {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": 2}'}},
           {"id": "b", "type": "function", "function": {"name": "set_timer", "arguments": '{"repeat": false, "minutes": 1, "label": "x\\ny"}'}}]},
       {"role": "tool", "tool_call_id": "a", "content": "sunny"}, {"role": "tool", "tool_call_id": "b", "content": "ok"},
       {"role": "assistant", "content": "Paris is sunny."}, {"role": "user", "content": "And Rome?"}]
as_hf(two, "two calls and a later question")
print(f"FEATURE tools: {turns + 1} histories with calls and results give the prompt token count of Hugging Face's rendering, and the same greedy reply")

# ---- thinking: calls are read after the split ----
for name, question in (CALL[0], CALL[5]):
    b = body(question, enable_thinking=True, max_tokens=700)
    r = reply(b)
    check(reply(b, streamed=True) == r, f"streamed differs with thinking: {question!r}", None, r)
    print(f"FEATURE tools thinking: {question!r}: {len(r[1])} chars of reasoning, calls {r[2]!r}, content {r[0][:120]!r}, finish {r[3]}")

# ---- tool_choice ----
for q in (CALL[0][1], CALL[5][1], NO_CALL[0]):
    plain = body(q)
    del plain["tools"]
    a, b = reply(body(q, tool_choice="none")), reply(plain)
    check(a == b and not a[2], f"tool_choice none differs from no tools: {q!r}", a, b)
for choice in ("required", {"type": "function", "function": {"name": "set_timer"}}):
    e = post("/v1/chat/completions", body("hi", tool_choice=choice), status=400)["error"]
    check(e["param"] == "tool_choice" and "cannot force a call" in e["message"], f"tool_choice {choice}", e)
print("FEATURE tools: tool_choice none answers as without tools; required and a named function are 400s that say why")

# ---- the official client, when this Python has it ----
try:
    import openai
except ImportError:
    print("FEATURE tools: openai client NOT RUN (not installed)")
else:
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="none", timeout=180)
    name = post("/v1/chat/completions", body("hi", max_tokens=1))["model"]
    ask = dict(model=name, messages=[{"role": "user", "content": CALL[0][1]}], tools=TOOLS, temperature=0, max_tokens=200, extra_body={"enable_thinking": False})
    message = client.chat.completions.create(**ask).choices[0].message
    calls = [(c.function.name, c.function.arguments) for c in message.tool_calls or []]
    check(calls == alone[0][2], "openai client, not streamed", calls, alone[0][2])
    pieces = [c for chunk in client.chat.completions.create(**ask, stream=True) for x in chunk.choices for c in (x.delta.tool_calls or [])]
    check([(c.function.name, c.function.arguments) for c in pieces] == alone[0][2], "openai client, streamed", pieces, alone[0][2])
    if message.tool_calls:
        ask["messages"] += [message.model_dump(), {"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": "18 degrees"}]
        print(f"FEATURE tools: openai {openai.__version__} client: call, stream and second turn served: {client.chat.completions.create(**ask).choices[0].message.content!r}")
server.kill()
server.wait()

# ---- several requests in one decode step ----
start("serve-slots.log", "--slots", "4")
got = [None] * len(every)


def client_thread(i):
    got[i] = reply(every[i], streamed=i % 2 == 1)


threads = [threading.Thread(target=client_thread, args=(i,)) for i in range(len(every))]
for t in threads:
    t.start()
for t in threads:
    t.join()
for b, a, g in zip(every, alone, got):
    check(a == g, f"--slots 4 differs for {b['messages'][0]['content']!r}", g, a)
server.kill()
server.wait()
print(f"FEATURE tools --slots 4: all {len(every)} requests at once, half streamed, got what --slots 1 answers alone")
print(f"HASH tools {hashlib.md5(json.dumps(alone, ensure_ascii=False).encode()).hexdigest()}")
