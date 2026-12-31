"""What `serve` offers beyond plain text (run by api.sh): a client that uses only the standard library.
Needs F (ferrix binary), M08, OUT_DIR. How good the replies are is not judged: the check fails on what the server owes."""
import http.client, json, math, os, re, subprocess, sys, threading, time

F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "api")
os.makedirs(OUT, exist_ok=True)
KEYS = ["first-key", "second-key"]
server = None


def check(ok, what, got=None, want=None):
    if ok:
        return
    print(f"FEATURE FAIL {what}\ngot : {got!r}\nwant: {want!r}")
    if server:
        server.kill()
        print(open(LOG, encoding="utf-8", errors="replace").read()[-3000:])
    sys.exit(1)


def send(path, body=None, headers={"Authorization": f"Bearer {KEYS[0]}"}, method=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    c.request(method or ("GET" if body is None else "POST"), path, body=None if body is None else json.dumps(body), headers=headers)
    return c.getresponse()


def ask(path, body=None, status=200, **more):
    r = send(path, body, **more)
    data = json.loads(r.read())
    check(r.status == status, f"{path} {str(body)[:300]}: status {r.status}", data, status)
    return data


def start(name, *flags, env={}):
    """False: the slots do not fit on this card."""
    global server, PORT, LOG
    LOG = os.path.join(OUT, name)
    with open(LOG, "w") as log:
        server = subprocess.Popen([F, "serve", M, "--port", str(PORT), "--ctx", "4096", *flags], stderr=log, env={**os.environ, "FERRIX_API_KEY": ", ".join(KEYS), **env})
    states = set()
    for _ in range(3000):
        text = open(LOG, encoding="utf-8", errors="replace").read()
        if server.poll() is not None and "does not fit" in text:
            return False
        check(server.poll() is None, "the server stopped while loading")
        try:
            r = send("/health", headers={})
            states.add((r.status, json.loads(r.read())["status"]))
            if (200, "ok") in states:
                check(states <= {(503, "loading"), (200, "ok")}, "/health while loading", states)
                return True
        except OSError:
            pass
        time.sleep(0.1)
    check(False, "the server did not start in 300 s")


def stop():
    server.kill()
    server.wait()


def free_port():
    import socket
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


PORT = free_port()
SLOTS = next((n for n in (8, 4) if start("serve.log", "--slots", str(n))), 0)
check(SLOTS, "neither 8 nor 4 slots fit")

# ---- keys ----
for headers, status in [({}, 401), ({"Authorization": "Bearer first"}, 401), ({"Authorization": "Basic first-key"}, 401), ({"Authorization": "Bearer second-key"}, 200), ({"x-api-key": "first-key"}, 200)]:
    for path in ("/v1/models", "/metrics"):
        r = send(path, headers=headers)
        r.read()
        check(r.status == status, f"{path} with {headers}", r.status, status)
check("second-key" not in open(LOG).read(), "a key is in the log")
print("FEATURE api: without one of the keys 401, with one 200, /health needs none")


def user(text):
    return [{"role": "user", "content": text}]


def chat(body, streamed=False):
    """The choices of a chat: content, reasoning, calls, finish, log probabilities."""
    if not streamed:
        d = ask("/v1/chat/completions", body)
        out = []
        for i, c in enumerate(d["choices"]):
            check(c["index"] == i, "index of a choice", c)
            m = c["message"]
            out.append((m["content"] or "", m.get("reasoning_content", ""), [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in m.get("tool_calls", [])], c["finish_reason"], (c.get("logprobs") or {}).get("content")))
        return out, d["usage"]
    r = send("/v1/chat/completions", {**body, "stream": True, "stream_options": {"include_usage": True}})
    data = [line[6:] for line in r.read().decode().split("\n") if line.startswith("data: ")]
    check(r.status == 200 and data[-1] == "[DONE]", "a stream", data[-2:])
    got = [["", "", [], None, []] for _ in range(body.get("n", 1))]
    for chunk in map(json.loads, data[:-1]):
        usage = chunk["usage"]
        for c in chunk["choices"]:
            g, d = got[c["index"]], c["delta"]
            g[0] += d.get("content", "")
            g[1] += d.get("reasoning_content", "")
            g[2] += [(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in d.get("tool_calls", [])]
            g[3] = c["finish_reason"] or g[3]
            g[4] += (c.get("logprobs") or {}).get("content", [])
    return [(*g[:4], g[4] or None) for g in got], usage


# ---- replies in a given form ----
# with an end for every part: at a high temperature a string without one can go on for ever
CITY = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 40}, "people": {"type": "integer", "minimum": 0, "maximum": 100000000}, "climate": {"enum": ["cold", "mild", "hot"]}, "sights": {"type": "array", "items": {"$ref": "#/$defs/sight"}, "minItems": 1, "maxItems": 3}},
        "required": ["name", "people", "climate", "sights"], "additionalProperties": False, "$defs": {"sight": {"type": "object", "properties": {"title": {"type": "string", "maxLength": 40}}, "required": ["title"], "additionalProperties": False}}}


def is_city(c):
    return list(c) == ["name", "people", "climate", "sights"] and type(c["people"]) is int and c["climate"] in ("cold", "mild", "hot") and 1 <= len(c["sights"]) <= 3 and all(list(s) == ["title"] for s in c["sights"])


in_schema = {"response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": CITY, "strict": True}}, "max_tokens": 600}
TOOLS = [{"type": "function", "function": {"name": "weather", "description": "The weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "maxLength": 40}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "unit": {"type": "string", "enum": ["C", "F"]}}, "required": ["city", "days"]}}},
         {"type": "function", "function": {"name": "stop_all", "parameters": {"type": "object", "properties": {}}}}]


def is_call(c):
    name, a = c
    return a == {} if name == "stop_all" else name == "weather" and type(a["city"]) is str and type(a["days"]) is int and a.get("unit", "C") in ("C", "F") and set(a) <= {"city", "days", "unit"}


NO = {"enable_thinking": False}
asked = {
    "a schema": ({"messages": user("Describe Oslo."), **in_schema, **NO, "temperature": 0}, lambda r: is_city(json.loads(r[0]))),
    "a schema, sampled hot": ({"messages": user("Tell me anything."), **in_schema, **NO, "temperature": 1.8, "seed": 5}, lambda r: is_city(json.loads(r[0]))),
    "a schema after thinking": ({"messages": user("Describe Cairo."), **in_schema, "enable_thinking": True, "thinking_token_budget": 40, "temperature": 0}, lambda r: is_city(json.loads(r[0])) and r[1]),
    "any object": ({"messages": user("Give me a JSON object with three fruits and their colors."), "response_format": {"type": "json_object"}, **NO, "max_tokens": 600, "temperature": 0}, lambda r: type(json.loads(r[0])) is dict),
    "a call that must come": ({"messages": user("Hello there!"), "tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": False, **NO, "max_tokens": 300, "temperature": 0}, lambda r: len(r[2]) == 1 and is_call(r[2][0]) and r[3] == "tool_calls"),
    "a call of one function": ({"messages": user("Write a poem."), "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "weather"}}, "parallel_tool_calls": False, **NO, "max_tokens": 300, "temperature": 1.5, "seed": 3},
                               lambda r: len(r[2]) == 1 and r[2][0][0] == "weather" and is_call(r[2][0])),
    "penalties": ({"messages": user("Say the word yes ten times."), **NO, "max_tokens": 60, "temperature": 0, "presence_penalty": 1.5, "frequency_penalty": 0.7}, lambda r: r[0]),
    "log probabilities": ({"messages": user("Name three animals."), **NO, "max_tokens": 40, "temperature": 0, "logprobs": True, "top_logprobs": 5}, lambda r: r[4]),
}
plain = [{"messages": user(q), **NO, "max_tokens": 60, "temperature": t, "seed": 9} for q, t in [("Write a short poem about the sea.", 0), ("What is the capital of Italy?", 0.8)]]
alone = {}
for name, (body, good) in asked.items():
    (one,), _ = chat(body)
    check(one[3] != "length" or name in ("penalties", "log probabilities"), f"{name}: cut off", one)
    check(good(one), name, one)
    (again,), _ = chat(body, streamed=True)
    check(again == one, f"{name}, streamed", again, one)
    alone[name] = one
plain_alone = [chat(b)[0] for b in plain]


def at_once(calls):
    out = [None] * len(calls)

    def run(i):
        out[i] = calls[i]()
    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(calls))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


# two and three at once run with guesses, eight without
names = list(asked)
for group in ([0, 4], [1, 6, 7], [2, 3, 5], range(len(names))):
    got = at_once([lambda n=names[i]: chat(asked[n][0])[0][0] for i in group] + [lambda b=b: chat(b)[0] for b in plain][:max(0, 4 - len(group))])
    want = [alone[names[i]] for i in group] + plain_alone[:max(0, 4 - len(group))]
    check(got == want, f"{[names[i] for i in group]} at once", got, want)
print(f"FEATURE api: {', '.join(names)}: in form, the same whole and streamed, and the same with others at once, whose replies stay the same too")

# ---- log probabilities ----
logs = alone["log probabilities"][4]
check("".join(l["token"] for l in logs) == alone["log probabilities"][0], "the tokens of the log probabilities", logs, alone["log probabilities"][0])
for l in logs:
    top = [t["logprob"] for t in l["top_logprobs"]]
    check(len(top) == 5 and top == sorted(top, reverse=True) and top[0] == l["logprob"] <= 0 and sum(map(math.exp, top)) <= 1.00001 and bytes(l["bytes"]).decode() == l["token"], "a log probability", l)
d = ask("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 6, "temperature": 0, "logprobs": 3})["choices"][0]
check("".join(d["logprobs"]["tokens"]) == d["text"] and [len(t) for t in d["logprobs"]["top_logprobs"]] == [3] * len(d["logprobs"]["tokens"]) and d["logprobs"]["text_offset"][:2] == [0, len(d["logprobs"]["tokens"][0])], "log probabilities of a completion", d)

# ---- one token banned, one wanted ----
one = {"prompt": "The capital of France is", "max_tokens": 1, "temperature": 0, "logprobs": 5}
first = ask("/v1/completions", one)["choices"][0]
second = list(first["logprobs"]["top_logprobs"][0])[1]
ids = [i for i in range(32, 130)]
for bias in (100, -100):
    d = ask("/v1/completions", {**one, "logit_bias": {str(i): bias for i in ids}})["choices"][0]
    # what the model itself thought does not change
    same = max(abs(a - b) for a, b in zip(d["logprobs"]["top_logprobs"][0].values(), first["logprobs"]["top_logprobs"][0].values()))
    check((d["text"] == first["text"]) == (bias < 0) and same < 1e-5, f"logit_bias {bias}", d, first)
print(f"FEATURE api: log probabilities belong to the text, are sorted and add up to less than one; logit_bias forces a token ({first['text']!r}, second {second!r})")

# ---- a budget for the thinking ----
free, _ = chat({"messages": user("What is 17 times 23?"), "enable_thinking": True, "max_tokens": 1500, "temperature": 0})
for budget in (0, 12):
    ((text, thought, _, finish, _),), usage = chat({"messages": user("What is 17 times 23?"), "enable_thinking": True, "thinking_token_budget": budget, "max_tokens": 1500, "temperature": 0})
    check(text and free[0][1].startswith(thought) and len(thought) < len(free[0][1]) and (thought == "") == (budget == 0), f"budget {budget}", (text, thought), free)
print(f"FEATURE api: thinking of {len(free[0][1])} characters ends after 12 tokens with a budget of 12, and an answer follows")

# ---- several replies to one request ----
three = {"messages": user("Invent a name for a boat."), **NO, "max_tokens": 30, "temperature": 1.2}
got, usage = chat({**three, "n": 3, "seed": 40})
singles = [chat({**three, "seed": 40 + i}) for i in range(3)]
check(got == [s[0][0] for s in singles] and usage["completion_tokens"] == sum(s[1]["completion_tokens"] for s in singles) and usage["prompt_tokens"] == singles[0][1]["prompt_tokens"], "n = 3", got, singles)
check(chat({**three, "n": 3, "seed": 40}, streamed=True) == (got, usage), "n = 3, streamed")
print(f"FEATURE api: n = 3 gives the replies of three seeds: {[g[0][:30] for g in got]}")


# ---- the Messages API ----
def named(path, body):
    r = send(path, {**body, "stream": True})
    text = r.read().decode()
    check(r.status == 200, f"stream {path}", text)
    out = [(e.split("\n")[0][7:], json.loads(e.split("\n")[1][6:])) for e in text.split("\n\n") if e]
    check(all(n == d["type"] for n, d in out), "names of events", out)
    return out


NAME = ask("/v1/models")["data"][0]["id"]
CLAUDE = {"model": NAME, "max_tokens": 400, "temperature": 0}
q = "What is the capital of Italy?"
want, usage = chat({"messages": user(q), **NO, "max_tokens": 400, "temperature": 0})
m = ask("/v1/messages", {**CLAUDE, "messages": user(q), "metadata": {"user_id": "x"}}, headers={"x-api-key": KEYS[1], "anthropic-version": "2023-06-01"})
check((m["type"], m["role"], m["content"], m["stop_reason"], m["usage"]["input_tokens"] + m["usage"]["cache_read_input_tokens"], m["usage"]["output_tokens"]) == ("message", "assistant", [{"type": "text", "text": want[0][0]}], "end_turn", usage["prompt_tokens"], usage["completion_tokens"]), "/v1/messages", m, want)
check(ask("/v1/messages/count_tokens", {"model": NAME, "messages": user(q)}) == {"input_tokens": usage["prompt_tokens"]}, "count_tokens")
tools = [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in TOOLS]
call = {**CLAUDE, "messages": user("Weather in Rome for 3 days?"), "tools": tools, "tool_choice": {"type": "tool", "name": "weather", "disable_parallel_tool_use": True}}
m = ask("/v1/messages", call)
use = m["content"][-1]
check(m["stop_reason"] == "tool_use" and use["type"] == "tool_use" and is_call((use["name"], use["input"])), "a tool_use block", m)
back = ask("/v1/messages", {**CLAUDE, "messages": [*call["messages"], {"role": "assistant", "content": m["content"]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": "Sunny, 25 C"}]}], "tools": tools})
check(back["content"] and back["stop_reason"] in ("end_turn", "tool_use"), "after a tool_result", back)
for body in ({**CLAUDE, "messages": user("What is 7 times 8?"), "thinking": {"type": "enabled", "budget_tokens": 30}}, call):
    whole = ask("/v1/messages", body)
    es = named("/v1/messages", body)
    blocks = []
    for name, d in es:
        if name == "content_block_start":
            blocks.append(dict(d["content_block"]))
            check(d["index"] == len(blocks) - 1, "index of a block", d)
        elif name == "content_block_delta":
            for k, v in d["delta"].items():
                if k == "partial_json":
                    blocks[-1]["input"] = json.loads(v)
                elif k != "type":
                    blocks[-1][k] += v
    strip = lambda b: {k: v for k, v in b.items() if k != "id"}
    check(list(map(strip, blocks)) == list(map(strip, whole["content"])), "streamed blocks", blocks, whole["content"])
    end = es[-2][1]
    check(es[0][0] == "message_start" and es[-1][0] == "message_stop" and end["delta"]["stop_reason"] == whole["stop_reason"] and end["usage"]["output_tokens"] == whole["usage"]["output_tokens"], "the ends of a stream", es[-2:], whole)
m = ask("/v1/messages", {**CLAUDE, "messages": user("Count from one to ten in words."), "stop_sequences": ["five"]})
check((m["stop_reason"], m["stop_sequence"]) == ("stop_sequence", "five") or "five" not in m["content"][0]["text"], "stop_sequence", m)
for body, status, kind in [({**CLAUDE}, 400, "invalid_request_error"), ({"model": NAME, "messages": user("a")}, 400, "invalid_request_error")]:
    e = ask("/v1/messages", body, status=status)
    check(e["type"] == "error" and e["error"]["type"] == kind, "the shape of an error", e)
check(ask("/v1/messages", {}, status=401, headers={})["error"]["type"] == "authentication_error", "401 of /v1/messages")
print("FEATURE api: /v1/messages gives the text of a chat, tool_use and thinking blocks, streamed too; count_tokens agrees with the usage")

# ---- the Responses API ----
RESPONSE = {"model": NAME, "max_output_tokens": 400, "temperature": 0, "store": False}
r = ask("/v1/responses", {**RESPONSE, "input": q, "reasoning": {"effort": "none"}})
check((r["status"], r["output"][0]["content"][0]["text"], r["usage"]["input_tokens"], r["usage"]["output_tokens"]) == ("completed", want[0][0], usage["prompt_tokens"], usage["completion_tokens"]), "/v1/responses", r, want)
flat = [{"type": "function", **t["function"]} for t in TOOLS]
bodies = [{**RESPONSE, "input": "Weather in Rome for 3 days?", "tools": flat, "tool_choice": {"type": "function", "name": "weather"}, "parallel_tool_calls": False, "reasoning": {"effort": "none"}},
          {**RESPONSE, "input": "Describe Oslo.", "text": {"format": {"type": "json_schema", "name": "city", "schema": CITY}}, "reasoning": {"effort": "none"}, "max_output_tokens": 600},
          {**RESPONSE, "input": "What is 7 times 8?", "reasoning": {"effort": "high"}, "max_output_tokens": 20}]
for body, good in zip(bodies, [lambda r: is_call((r["output"][-1]["name"], json.loads(r["output"][-1]["arguments"]))) and r["status"] == "completed", lambda r: is_city(json.loads(r["output"][-1]["content"][0]["text"])),
                               lambda r: r["status"] == "incomplete" and r["incomplete_details"] == {"reason": "max_output_tokens"} and r["output"][0]["type"] == "reasoning"]):
    whole = ask("/v1/responses", body)
    check(good(whole), "a response", whole)
    es = named("/v1/responses", body)
    check([d["sequence_number"] for _, d in es] == list(range(len(es))), "sequence numbers")
    last = es[-1][1]["response"]
    plain_ids = lambda o: re.sub(r"(resp|rs|msg|fc|call)_\d+", r"\1", json.dumps(o))
    for u in (last["usage"], whole["usage"]):
        del u["input_tokens_details"]  # the second one finds more of its prompt
    check(plain_ids(last["output"]) == plain_ids(whole["output"]) and last["usage"] == whole["usage"], "a streamed response", last["output"], whole["output"])
    text = "".join(d["delta"] for n, d in es if n == "response.output_text.delta")
    check(text == "".join(p["text"] for o in whole["output"] if o["type"] == "message" for p in o["content"]), "text of a streamed response", text)
r = ask("/v1/responses", {**RESPONSE, "input": [{"role": "user", "content": "Weather in Rome for 3 days?"}, {"type": "function_call", "call_id": "c", "name": "weather", "arguments": "{\"city\": \"Rome\", \"days\": 3}"}, {"type": "function_call_output", "call_id": "c", "output": "Sunny"}], "tools": flat, "reasoning": {"effort": "none"}})
check(r["output"], "after a function_call_output", r)
print("FEATURE api: /v1/responses gives the text of a chat, calls, JSON and reasoning, whole and streamed")

# ---- what coding agents send by themselves, and how much of a prompt was read before ----
for more in ({"store": False, "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": True}}, {"store": True, "reasoning_effort": "none"}):
    check(chat({"messages": user(q), **more, "max_tokens": 400, "temperature": 0})[0] == want, f"{more} does not give the answer without thinking")
RULES = "You help in a workshop. " + " ".join(f"Rule {i}: put tool number {i} back into drawer {i * 7 % 40}." for i in range(1, 41))
turns = [{"role": "user", "content": "Where does tool 3 go?"}, {"role": "assistant", "content": "Into drawer 21."}, {"role": "user", "content": "And tool 5?"}]
for path, body in [("/v1/chat/completions", lambda t: {"messages": [{"role": "system", "content": RULES + " A"}, *t], **NO, "max_tokens": 8}),
                   ("/v1/messages", lambda t: {**CLAUDE, "system": RULES + " B", "messages": t, "max_tokens": 8}),
                   ("/v1/responses", lambda t: {**RESPONSE, "instructions": RULES + " C", "input": t, "reasoning": {"effort": "none"}, "max_output_tokens": 8})]:
    for t in (turns[:1], turns):
        d = ask(path, body(t))
        u = d["usage"]
        told = {"/v1/chat/completions": lambda: (u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"]), "/v1/messages": lambda: (u["input_tokens"] + u["cache_read_input_tokens"], u["cache_read_input_tokens"]),
                "/v1/responses": lambda: (u["input_tokens"], u["input_tokens_details"]["cached_tokens"])}[path]()
        said = re.search(rf"request {re.split('[-_]', d['id'])[-1]}: (\d+) prompt tokens, (\d+) reused", open(LOG).read())
        check(told == tuple(map(int, said.groups())), f"{path}: tokens read before", told, said[0])
    check(told[1] > 500, f"{path}: the second turn of a chat reads its beginning again", told)
print("FEATURE api: the settings that coding agents send by themselves; all three APIs say how much of a prompt was read before")

# ---- requests that cannot be served ----
for path, body, field in [("/v1/chat/completions", {"messages": user("a"), "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "nonsense"}}}}, "response_format"),
                          ("/v1/chat/completions", {"messages": user("a"), "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "other"}}}, "tool_choice"),
                          ("/v1/chat/completions", {"messages": user("a"), "thinking_token_budget": 5, **NO}, "thinking_token_budget"), ("/v1/completions", {"prompt": "a", "logit_bias": {"999999999": 1}}, "logit_bias"),
                          ("/v1/completions", {"prompt": "a", "n": 33}, "n"), ("/v1/chat/completions", {"messages": user("a"), "chat_template_kwargs": {"other": 1}}, "chat_template_kwargs"), ("/v1/responses", {"input": "a", "previous_response_id": "resp_1"}, "previous_response_id")]:
    e = ask(path, body, status=400)
    check(e["error"]["param"] == field, f"{body}: the field of the error", e, field)

# ---- what the server tells of itself ----
def metrics():
    r = send("/metrics")
    text = r.read().decode()
    check(r.status == 200 and r.getheader("Content-Type").startswith("text/plain"), "/metrics", text)
    return {k: float(v) for k, v in (line.rsplit(" ", 1) for line in text.splitlines() if not line.startswith("#"))}


before = metrics()
used = [chat(b)[1] for b in plain]
after = metrics()
moved = {k: after[k] - before[k] for k in after}
check(moved["ferrix_prompt_tokens_total"] == sum(u["prompt_tokens"] for u in used) and moved["ferrix_generated_tokens_total"] == sum(u["completion_tokens"] for u in used) and moved["ferrix_first_token_seconds_count"] == 2
      and sum(v for k, v in moved.items() if k.startswith("ferrix_requests_total")) == 2 and after["ferrix_slots"] == SLOTS and after['ferrix_requests_total{end="error"}'] == 0, "/metrics after two requests", moved, used)
print(f"FEATURE api: /metrics counts what the replies say; {after['ferrix_guesses_right_total']:.0f} of {after['ferrix_guesses_total']:.0f} guesses were right")
stop()

# ---- priorities and the queue ----
start("serve-one.log", "--queue", "3")
order = []


def later(name, priority):
    ask("/v1/completions", {"prompt": "Hello", "max_tokens": 4, "temperature": 0, "priority": priority})
    order.append(name)


busy = threading.Thread(target=lambda: ask("/v1/completions", {"prompt": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,", "max_tokens": 400, "temperature": 0}))
busy.start()
time.sleep(0.3)
waiting = []
for name, priority in [("last", 5), ("second", 0), ("first", -1)]:
    waiting.append(threading.Thread(target=later, args=(name, priority)))
    waiting[-1].start()
    time.sleep(0.1)
r = send("/v1/completions", {"prompt": "Hello", "max_tokens": 1})
check(r.status == 503 and r.getheader("Retry-After") and "waiting" in json.loads(r.read())["error"]["message"], "one more than the queue holds", r.status, 503)
check(ask("/v1/completions", {"prompt": "Hello", "n": 4}, status=400)["error"]["param"] == "n", "more replies than the queue holds")
for t in [busy, *waiting]:
    t.join()
check(order == ["first", "second", "last"], "the order of priorities", order)
stop()
print("FEATURE api: the lowest priority goes first, and a request that the queue has no place for gets 503 with Retry-After")

# ---- the same without guesses ----
start("serve-plain.log", env={"FERRIX_DRAFT": "0"})
for name, (body, _) in asked.items():
    (one,), _ = chat(body)
    if name != "log probabilities" and SLOTS and "Q4" not in M:
        check(one == alone[name], f"{name} without guesses", one, alone[name])
stop()
print("FEATURE api: the same replies without guesses")
