# Using Ferrix

1. [Install](#install)
2. [Commands](#commands)
3. [The server](#the-server)
4. [Several requests at once](#several-requests-at-once)
5. [Pictures](#pictures)
6. [Models with experts](#models-with-experts)
7. [Two cards](#two-cards)
8. [Options and variables](#options-and-variables)
9. [Problems](#problems)

## Install

- Linux x86_64 and an NVIDIA card with a recent driver. Building needs neither the card nor the driver.
- The CUDA toolkit 12.x or 13.x; we use 12.9. CUDA 13 cannot build for GTX 10 and Volta cards, so those need 12.x. If the toolkit is not in `/usr/local/cuda`, set `CUDA_PATH`.
- `g++` 12, 13 or 14 for `nvcc`. A newer system compiler may stay installed beside it.
- Rust from [rustup.rs](https://rustup.rs).

```
cargo build --release
```

The program is `target/release/ferrix`. The examples below call it `ferrix`.

A model is either a Hugging Face folder (`config.json`, `tokenizer.json`, `model*.safetensors`) or a `.gguf` file, which needs nothing beside it. For a GGUF file in several parts give the first one. The [README](../README.md#what-runs) lists the models and formats; others are refused by name.

## Commands

| Command | What it does |
|---|---|
| `ferrix chat M` | a conversation in the terminal; `/clear` forgets it, `/exit` ends |
| `ferrix generate M --prompt "..."` | continues a text; `--prompt-file F` for long ones |
| `ferrix generate M --chat --prompt "..."` | answers one question; with `--image F`, about a picture |
| `ferrix batch M --input in.jsonl --output out.jsonl` | answers a file of requests |
| `ferrix serve M` | the server |
| `ferrix render M cases.jsonl` | shows the prompt and tokens that chat requests turn into |
| `ferrix tokenize M "..."`, `ferrix info M` | the tokens of a text; the tensors of a model |
| `ferrix replay M F` | runs the requests of a `--request-log` file again and says where a reply differs; `--id N` for one |
| `ferrix bench M --label x` | measures speed, see [TESTING.md](TESTING.md#measure-speed) |
| `ferrix` | shows the card that it would use |

Answers go to stdout, thinking and speed to stderr. Whether a model thinks first is up to its template (the 0.8B and 2B do not, the 4B does); `--think` and `--no-think` decide it for you. `--system "..."` sets a system prompt.

`generate` writes 64 tokens unless `-n` says otherwise. `chat` goes on until the answer ends. The most likely token is taken at every step. `--temperature 0.7` samples instead, with `--top-k`, `--top-p` and `--min-p` as filters and `--seed` to repeat an answer; without `--seed` the one in use is printed.

A line of a `batch` file, of which only `prompt` or `messages` is required:

```json
{"custom_id": "a", "messages": [{"role": "user", "content": "Why is the sky blue?"}], "max_tokens": 200, "enable_thinking": false}
```

Results come in the same order. A line that fails gives an error line, and the others go on.

As in Hugging Face, a marker such as `<|im_end|>` inside a message becomes the special token. Clean text from strangers first if that matters to you.

## The server

```
ferrix serve M --port 8000 --slots 8
```

It listens on `http://127.0.0.1:8000`; `--host` lets other machines connect. Replies come whole or streamed.

| Path | What it is |
|---|---|
| `/v1/chat/completions`, `/v1/completions` | the usual API of OpenAI |
| `/v1/responses` | the newer API of OpenAI. The server keeps nothing: send the items so far in `input` |
| `/v1/messages`, `/v1/messages/count_tokens` | the API of Anthropic |
| `/v1/decisions` | how likely each answer to a question about a text is, without writing any (see below) |
| `/v1/models` | the name of the model, which is the name of its folder or file |
| `/` | a chat page for the browser. It asks for the key if the server wants one, and keeps the chat in the tab only |
| `/unload` | `POST` with an empty body: the model leaves the card, and the next request loads it again. Refused while requests run |
| `/health` | 200 when requests are served; 503 while the model loads, or when the engine hangs or fails again and again |
| `/metrics` | counts and times in the format of Prometheus |

**What a request can ask for.** A field that Ferrix cannot honor is refused with a message.

| Field | What it does |
|---|---|
| `max_tokens`, `stop`, `stream`, `stream_options` | as in the API of OpenAI |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | sampling. Without `temperature` the server samples at 1.0, as the API of OpenAI does |
| `n` | up to 32 replies to one prompt, which is read once. With a `seed`, reply number i has the seed plus i |
| `response_format` | `json_object`, or `json_schema` with a schema: the answer is JSON that fits. Keys come in the order of the schema |
| `tools`, `tool_choice`, `parallel_tool_calls` | a well-formed call comes back as `tool_calls`, with arguments of the types in the tool's schema. With `auto` the model decides, and a malformed call stays text. With `required` or a named function a well-formed call must come |
| `enable_thinking`, `thinking_token_budget` | with or without thinking; after so many tokens of it the answer begins. `chat_template_kwargs` with `enable_thinking`, and `reasoning_effort` (`none` and `minimal`: without), do the same |
| `logprobs`, `top_logprobs` | how likely the model found each token and up to 20 others, before any other setting |
| `presence_penalty`, `frequency_penalty`, `logit_bias` | as in the API of OpenAI |
| `priority` | a whole number. Of the requests that wait, the lowest goes first; without it, 0 |

- **Decisions.** `{"evidence": "...", "questions": [{"type": "choice", "question": "...", "choices": ["a", "b"]}, {"type": "predicate", "question": "..."}]}`. A `choice` (2 to 26) answers `probabilities` in the order of the choices and `best`, a `predicate` answers `yes`, a number from 0 to 1. `label_mass` is the share of everything the model could say next that is one of the answers: when it is small, the numbers mean little.
- **A form that must be kept** holds for the answer, not for the thinking in front of it. A reply that is cut off by `max_tokens` is not whole JSON, so give it room, and at a high temperature give strings a `maxLength`.
- **Who may use it.** Without `--host`, only this machine can reach the server. It refuses requests whose `Host` or `Origin` is another name, so that a web page cannot use it. If other people use the machine, set `FERRIX_API_KEY` to a key, or to several with commas between them. Then every path but `/health` and the page `/` wants one, as `Authorization: Bearer <key>` or `x-api-key: <key>`.
- **Other machines.** `FERRIX_API_KEY=<key> ferrix serve M --host 0.0.0.0` listens on every address and prints the one to type on another machine; `--host` also takes one address. It does not start without a key. This is plain HTTP: the key and the text travel unencrypted, so use a network you trust. For HTTPS, put a proxy with a certificate in front.
- **When it is busy.** Requests wait for a slot, 32 at most (`--queue N`). One more gets the status 503 and is asked to come again after a second, which the usual clients do by themselves.

Saved text is used by itself, and `usage` says how much of a prompt that was (`cached_tokens`). The next turn of a chat reads only the new text. When several requests begin with the same system prompt, one reads it and the others copy it. A chat that loses its slot to another one waits in RAM, in at most half of the RAM that is free.

With `--chats DIR` chats also survive a restart of the server. Ferrix writes them to files in that folder, once the server has had nothing to do for two seconds or when a chat loses its slot, and takes at most half of the space that is free there. The chat that nobody used for longest goes first. A chat of 8,000 tokens takes about 220 MB with Qwen3.5-35B-A3B. The files hold what people wrote, so only you can read them, and without the option nothing is written.

**A coding agent.** [pi](https://pi.dev) needs this in `~/.pi/agent/models.json`, with the name that `/v1/models` gives. Other agents that speak one of the three APIs need the same address and name.

```json
{"providers": {"ferrix": {"baseUrl": "http://127.0.0.1:8000/v1", "api": "openai-completions", "apiKey": "none", "models": [
  {"id": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "reasoning": true, "input": ["text", "image"], "contextWindow": 131072, "maxTokens": 32768,
   "samplingParams": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}]}}}
```

`contextWindow` may be as large as the context that the server names when it starts. For two agents at once start it with `--slots 2`.

## Several requests at once

`--slots N` lets `serve` and `batch` work on N requests in one step. The default is 1. All of them together get more tokens per second, each alone somewhat fewer: with the 2B in Q4_K_M on an RTX 3060, one request gets 206 and eight get 1,331 together ([table](BENCHMARKS.md#several-requests-at-once)).

- Each slot has its own context, and the free memory is divided between them. `--ctx N` sets the context of one slot. Settings that do not fit are refused.
- While the server reads a long prompt, the running answers keep about 70% of their speed. The prompt takes 3 to 4 times as long as on an idle server. `batch` reads prompts at full speed instead.
- Short prompts that wait are read together, up to eight.
- Every request gets the answer that it would get alone. One exception: a Q4_K_M file runs other kernels when there is more than one slot. They are 4 to 5% slower for a single request, and where two tokens are almost equally likely the text can differ from that with `--slots 1`.

## Pictures

The Qwen3.5 and Qwen4 models read PNG and JPEG files. A Hugging Face folder has all that is needed. A GGUF model needs its picture part next to it, a file `mmproj*.gguf` that the same page offers. A line at the start says that the model reads pictures.

```
ferrix generate M --chat --image receipt.jpg --prompt "What is the total?" -n 200
```

In a request to the server a picture is a part of a message from the user, or of what a tool gave back:

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}},
  {"type": "text", "text": "What is the total?"}]}]}
```

- The two other APIs take pictures in their own form: `image` blocks with a `base64` source, and `input_image` parts.
- The picture must be in the request. The server fetches nothing from the web.
- A picture takes one token of the context for each 32 x 32 pixels, so 300 for 640 x 480. One with more than 4,096 tokens is made smaller, and so is a larger one than the memory of the card allows; the line at the start says how many tokens fit.
- The next turn of a chat sends the picture again, as the APIs want it, but the server does not read it again.
- Pictures need a card with tensor cores (RTX 30 or later).
- With a 35B model the first picture takes 0.9 GiB of RAM that stays taken, if it is free. The next pictures are seen 0.15 to 0.2 seconds sooner for it.

## Models with experts

Qwen3.5-35B-A3B and Qwen4-35B-A3B have 256 small networks ("experts") in each of 40 layers, and a token uses 8 of them. The file is larger than the card, but the part in use at any moment is not. Ferrix keeps the experts in RAM and those that your text uses most also on the card. If a token picks one that is not on the card, the processor computes it.

```
ferrix chat Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf
ferrix chat Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

There is nothing to set. What to know:

- **Files.** Qwen3.5 in UD-Q4_K_XL. Qwen4 in UD-Q4_K_XL, in UD-IQ2_XXS, which is the fastest and the least exact, or in Q8_0, which is the slowest and the most exact.
- **RAM.** Qwen3.5 takes 19 GiB if that much is free, Qwen4 33 GiB (UD-IQ2_XXS 23, Q8_0 53). With less, the experts used least are read from the file while you wait, so keep it on an SSD. `--expert-ram 8` limits the experts to 8 GiB; the least is 3.5. The answer has the same bits.

  | RAM for experts (Qwen3.5, RTX 3060) | all | 12 GiB | 8 GiB | 4 GiB |
  |---|---|---|---|---|
  | First answer after a start, tokens per second | 78 | 69 | 54 | 35 |
  | Later, in a text that goes on | 87 | 85 | 83 | 61 |

- **Processor.** Any 64-bit PC gives the right answer; one with AVX2 gives the speed. All of our numbers are from 12 cores of a Xeon E5-2650 v4 from 2016.
- **It gets faster.** Ferrix remembers which experts your texts use (numbers only, in `~/.cache/ferrix/experts`) and loads those first at the next start.
- **Long texts** take memory from the experts and slow the answer down: on an RTX 3060, 79 tokens per second at the start, 60 behind 32,768 tokens and 20 behind 261,800. The memory comes back when the text is gone. The context is 262,144 tokens with 12 GB; with 8 GB it is 225,280 (Qwen3.5) and 172,032 (Qwen4).
- **Several requests** gain less than with other models, because eight texts need about 53 different experts per layer in every step: eight together get about three times the speed of one.
- **Faulty RAM.** The experts lie in RAM for days. Ferrix keeps checksums, goes through all of them every few minutes, reads a wrong part from the file again and writes a line to the log.

Only for Qwen4:

- Its table with 160 million rows for pairs and triples of tokens (10.7 GiB, in Q8_0 20.3) stays in RAM if it fits beside the experts, and in the file otherwise, which costs 4% of the speed.
- It needs a card with tensor cores for bf16 (RTX 30 or later).

## Guessed tokens

The files of many models have a small extra layer that guesses the next tokens. Ferrix checks the guesses in the same step, so the answer has the same bits as without them, and comes 1.2 to 2.1 times as fast: most with code, tool calls or a text that repeats something from the prompt, least with stories ([table](BENCHMARKS.md#guessed-tokens)). There is nothing to set. If a model guesses, a line at the start says so.

- **Files with the layer:** the Hugging Face folders of the Qwen3.5 models, Qwen4-35B-A3B, and GGUF files made with it, such as [unsloth/Qwen3.5-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-MTP-GGUF). Many GGUF files of Qwen3.5 were made without it.
- **Several requests:** up to four at once gain, the first most. With more, the step is full and runs without guesses.
- It takes a card with tensor cores for bf16 (RTX 30 or later).

## Two cards

With two cards Ferrix uses both if that is faster or if one has no room, and the answer has the same bits as with one. It picks the layout itself:

- Prompts: if each card has room for the whole model, they read parts of the text in turns. If not, the first layers run on one card and the others on the second.
- Answers: each card has a share of the rows of every matrix, by the speed of its memory.
- Models with experts: the second card holds more experts and computes them, for answers and for prompts.
- With more than eight slots, each card gets a copy of the model if there is room, and a share of the slots.

An RTX 3050 beside an RTX 3060 gives the 2B 21% and the 4B 27% more tokens per second in answers with guesses, and starts them 39 and 30% sooner after a prompt of 4,096 tokens. More in [BENCHMARKS.md](BENCHMARKS.md#two-cards).

The second card is used if both have tensor cores and it has at least a quarter of the first one's memory speed. `FERRIX_GPU=0` keeps Ferrix on one card, `FERRIX_GPU=0,1` names two. If a card stops answering, the request ends with an error after about 5 seconds.

## Options and variables

| Option | For | Meaning |
|---|---|---|
| `-n N` | `generate`, `chat`, `batch` | at most N new tokens |
| `--ctx N` | all | context in tokens; without it the model's full length, or what fits |
| `--slots N` | `serve`, `batch` | requests at once |
| `--idle-unload S` | `serve` | after S seconds without a request the model leaves the card, and the next request loads it again. Chats that wait in RAM are forgotten; with `--chats` they are in files |
| `--restart` | `serve` | start the server again when it dies, and when the card computes wrong after a failed request; it stops after 3 deaths in a minute |
| `--request-log F` | `serve` | append each request and the tokens of its replies to F. Prompts are stored as they came, unencrypted |
| `--stop-loops` | `serve`, `generate`, `chat` | end a reply whose last 256 tokens are one run of up to 64 tokens over and over. It ends as `length` |
| `--embeds F` | `generate` | the prompt as vectors instead of text: a safetensors file with one F32, F16 or BF16 tensor of shape (tokens, hidden size). Not for Qwen4 or two cards |
| `--control-vector F[:S]` | `generate`, `chat` | steer the model: a GGUF control vector as llama.cpp takes it, times S (1 without). Not for Qwen4 or two cards |
| `--queue N` | `serve` | replies that may wait for a slot, 32 without it |
| `--host ADDR` | `serve` | the address to listen on, default 127.0.0.1; any other needs `FERRIX_API_KEY` |
| `--port N` | `serve` | default 8000 |
| `--chats DIR` | `serve` | keep chats in files there, for the next start |
| `--quantize q8_0` | all, on a Hugging Face folder | round the weight matrices to 8 bits while the model loads, as its Q8_0 file has them: less memory on the card, and an output that is not that of bf16 |
| `--expert-ram G` | models with experts | GiB of RAM for the experts |
| `--chunk N` | all | fixes how many tokens of a prompt are read per call, a multiple of 64; without it the measured best |
| `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--seed` | `generate`, `chat` | sampling |
| `--system`, `--think`, `--no-think` | `generate --chat`, `chat` | the conversation |
| `--image F` | `generate --chat` | a PNG or JPEG file in front of the prompt; more than once for several |
| `--profile` | `generate` | time of each kernel |

| Variable | Meaning |
|---|---|
| `FERRIX_API_KEY` | the keys of `serve`, with commas between them |
| `FERRIX_GPU` | the card or two cards: index or UUID |
| `FERRIX_CACHE_DIR` | where tuning tables and counts of experts are kept, instead of `~/.cache/ferrix` |
| `CUDA_PATH` | where the toolkit is, for the build |

## Problems

| What you see | What to do |
|---|---|
| `there is no NVIDIA driver on this machine` | Install the driver. In a container, start it with the card (`--gpus all`) |
| The first start takes a minute | Ferrix times its kernels once for each model and card. Later starts are quick |
| `nvcc` complains about the host compiler | Install `g++-14`; the build finds it by its name |
| The model does not fit | Use a quantized file, `--quantize q8_0` with a folder, or a smaller `--ctx` or `--slots`. The message says how much fits |
| Prompts are slow, and `ferrix` prints `kernel module: ptx` | There are no kernels built for your generation of cards. See the [card table](../README.md#what-runs) |
| 403 from the server | The request names another host than this machine, see [The server](#the-server) |
| Another program used the card during the first start, so the timing may be off | Delete `~/.cache/ferrix/tune` and start again |
