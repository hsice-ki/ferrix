"""Reuse of the read prompt, end to end (run by chat_cache.sh): a five-turn chat after a system prompt of over 8,192 tokens, and a batch of the
same requests out of order. The reference for each turn is `generate` on the rendered history, which reads the whole prompt from a zero state,
as every chat turn did before. Needs F (ferrix binary), M08, OUT_DIR."""
import hashlib, json, os, re, subprocess, sys, time
from transformers import AutoTokenizer

START = time.monotonic()
F, M, OUT = os.environ["F"], os.environ["M08"], os.path.join(os.environ["OUT_DIR"], "chat_cache")
os.makedirs(OUT, exist_ok=True)
N = 24
STATS = re.compile(r"prompt (\d+) tok(?:, (\d+) reused)? \| prefill ([\d.]+) ms")


def fail(what, got=None, want=None):
    print(f"FEATURE FAIL chat-cache: {what}")
    if got is not None:
        print(f"got : {got!r}\nwant: {want!r}")
    sys.exit(1)


def ferrix(*args, stdin=None):
    r = subprocess.run([F, *args], input=stdin, capture_output=True, text=True, encoding="utf-8", timeout=600)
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
def a(c): return {"role": "assistant", "content": c, "reasoning_content": ""}


# a GGUF file has no tokenizer folder: HF_DIR, the unquantized model's, gives the same ids and, for tool calls with object arguments, the same prompts
TOK = os.environ.get("HF_DIR", M)
tok = AutoTokenizer.from_pretrained(TOK)
if not tok("a").input_ids:
    fail(f"the tokenizer of {TOK} gives no ids")  # a folder without its files; the loop below would never end
facts = []
while len(tok("".join(facts)).input_ids) < 8192:
    facts += [f"Box {i} in the store room holds {i * 37 % 101} glass marbles. " for i in range(len(facts), len(facts) + 50)]
SYSTEM = ("You are the clerk of a store room. Answer in one short sentence. " + "".join(facts)).strip()
SYS = {"role": "system", "content": SYSTEM}
QUESTIONS = ["How many marbles are in box 7?", "And in box 8?", "Which of the two holds more?", "What is in box 100?", "Name the room."]


def reference(messages):
    """(answer, prompt tokens, prefill ms) of one turn read in full."""
    # Hugging Face's own template (chat.py holds ferrix's to it), so that only generate loads the model here
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    out, _ = ferrix("generate", M, "--prompt-file", path("prompt.txt", prompt), "-n", str(N))
    text, stats = out.rsplit("\n---\n", 1)
    m = STATS.match(stats)
    return text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip("\n"), int(m[1]), float(m[3])


histories, answers, full = [], [], []
messages = [SYS]
for q in QUESTIONS:
    messages = messages + [u(q)]
    answer, tokens, ms = reference(messages)
    histories.append(messages)
    answers.append(answer)
    full.append((tokens, ms))
    messages = messages + [a(answer)]

out, err = ferrix("chat", M, "--system", SYSTEM, "--no-think", "-n", str(N), stdin="".join(q + "\n" for q in QUESTIONS) + "/exit\n")
want = "".join(x + "\n" for x in answers)
if out != want:
    fail("five turns differ from reading each in full", out, want)
turns = [(int(m[1]), int(m[2] or 0), float(m[3])) for m in STATS.finditer(err)]
if len(turns) != len(QUESTIONS) or [t[0] for t in turns] != [f[0] for f in full]:
    fail("chat: prompt tokens per turn", turns, full)
for k, ((tokens, reused, ms), (_, old)) in enumerate(zip(turns, full), 1):
    print(f"FEATURE chat-cache turn {k}: {tokens} tokens, {reused} reused, first token after {ms:.1f} ms; reading in full {old:.1f} ms")
    if k > 1 and (tokens < 8192 or reused < tokens - 256):
        fail(f"turn {k} reused {reused} of {tokens} tokens", reused, "all but the last turn")
print(f"HASH chat-cache {hashlib.md5(out.encode()).hexdigest()}")

# the same turns out of order, with another agent's question first and last: every start is shared, every end differs
other = [SYS, u("Which box holds the fewest marbles?")]
jobs = [("other-first", other)] + [(f"turn-{k + 1}", histories[k]) for k in (0, 2, 1, 4, 3)] + [("other-last", other)]
lines = "".join(json.dumps({"custom_id": i, "messages": m, "enable_thinking": False, "max_tokens": N}) + "\n" for i, m in jobs)
result = os.path.join(OUT, "out.jsonl")
_, err = ferrix("batch", M, "--input", path("in.jsonl", lines), "--output", result)
with open(result, encoding="utf-8") as f:
    body = f.read()
rows = {r["custom_id"]: r for r in map(json.loads, body.splitlines())}
for k, answer in enumerate(answers, 1):
    if rows[f"turn-{k}"].get("text") != answer:
        fail(f"batch turn {k}", rows[f"turn-{k}"], answer)
if rows["other-first"].get("text") is None or rows["other-first"]["text"] != rows["other-last"].get("text"):
    fail("batch: one request, two answers", rows["other-last"], rows["other-first"])
reused = [int(x) for x in re.findall(r"(\d+) of \d+ prompt tokens reused", err)]
# the first reads everything and the second finds where the shared start ends; the five after them resume there
if len(reused) < 5 or min(reused) < 8000:
    fail("batch: the shared start was not reused", reused, "at least five requests over 8000 tokens")
print(f"FEATURE chat-cache batch: {len(jobs)} requests, {len(reused)} resumed ({min(reused)} to {max(reused)} tokens reused), answers equal to the chat's")
print(f"HASH chat-cache-batch {hashlib.md5(body.encode()).hexdigest()}")
# with slots each request resumes from a slot's own prefix, and no result line may differ
result = os.path.join(OUT, "out-slots.jsonl")
# the default context of a slot is 8,192 tokens for a model with experts, and these prompts are a little longer
ferrix("batch", M, "--input", os.path.join(OUT, "in.jsonl"), "--output", result, "--slots", "4", "--ctx", "9216")
with open(result, encoding="utf-8") as f:
    slotted = f.read()
if slotted != body:
    fail("batch --slots 4 differs from one slot", slotted, body)
print(f"FEATURE chat-cache batch --slots 4: {len(jobs)} result lines equal to one slot, byte for byte")
print(f"FEATURE chat-cache chat and batch took {time.monotonic() - START:.0f} s")
