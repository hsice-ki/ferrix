# How Ferrix works

For people who want to change the code. It describes the engine as it is; why it became like this is in [FINDINGS.md](FINDINGS.md), marked here with numbers such as F42.

1. [Words](#words)
2. [Source map](#source-map)
3. [From a start to an answer](#from-a-start-to-an-answer)
4. [Numbers and rounding](#numbers-and-rounding)
5. [The same bits every time](#the-same-bits-every-time)
6. [The tuner](#the-tuner)
7. [Several requests](#several-requests)
8. [Models with experts](#models-with-experts)
9. [Two cards](#two-cards)
10. [Memory](#memory)
11. [How to add something](#how-to-add-something)

## Words

| Word | Meaning |
|---|---|
| prefill | reading a prompt. All of its tokens are known, so many go through the model in one *call* |
| decode | writing an answer, one token per step |
| DeltaNet | the layers of Qwen3.5 that keep a state of fixed size instead of all earlier tokens: three of four layers. The fourth is ordinary attention |
| KV cache | what attention keeps of the earlier tokens (keys and values) |
| GEMM, GEMV | matrix times matrix (prefill), matrix times vector (decode) |
| tensor cores | units of the card that multiply small matrices, in the RTX 20 series and later. Ferrix uses those of the RTX 30 series and later (sm_80 and up) |
| tile | the block of a matrix that one thread block of a kernel computes |
| SM | one processor of the card; an RTX 3060 has 28 |
| M, N, K | rows (tokens), outputs and inputs of a multiplication |
| slot | the place of one request: its state and context |
| expert, place | one of the 256 small networks of a layer; the room for one of them on a card |

## Source map

All kernels are in `kernels/ferrix.cu`. `build.rs` compiles them for sm_60, 70, 75, 80, 86 and 89, and as PTX for anything else.

| File in `src/` | What is in it |
|---|---|
| `main.rs` | the commands |
| `model.rs` | the engine: loading, tuner, prefill, decode, slots. The largest file; start with `Engine::load_on`, `Engine::prefill` and `Engine::step` |
| `gpu.rs` | the card, loading of kernels, lists of kernel variants, profiler |
| `graph.rs` | a decode step recorded as a CUDA graph and replayed |
| `weights.rs`, `gguf.rs` | model files |
| `tok.rs`, `chat.rs`, `tools.rs`, `json.rs` | tokens, chat templates, tool calls, JSON with the order of its keys |
| `sample.rs` | temperature and filters |
| `serve.rs`, `batch.rs`, `sched.rs` | HTTP server, files of requests, and the scheduler that both use |
| `decide.rs` | `/v1/decisions`: the questions of a request and the odds of their answers |
| `chat.html` | the chat page that `serve` gives at `/` |
| `messages.rs`, `responses.rs` | the Messages API of Anthropic and the Responses API of OpenAI: a request becomes one of the chat API, the reply is written in their form |
| `rules.rs` | what a request asks of the logits before a token is picked: a grammar, penalties, bias, the end of the thinking, log probabilities |
| `stats.rs` | health and metrics of the server |
| `steer.rs` | control vectors |
| `park.rs` | chats that wait in RAM |
| `shelf.rs` | the same chats in files |
| `picture.rs` | PNG and JPEG files as patches, and the tokens that stand for a picture in a text |
| `vision.rs` | the picture part of a model: a vision transformer, run some blocks at a time, whose rows take the place of embeddings; and the positions of tokens behind a picture |
| `moe.rs`, `disk.rs`, `watch.rs`, `embed.rs` | experts in RAM and on the card, experts read from the file, checksums, embedding table in RAM |
| `qwen4.rs` | the parts that only Qwen4 has |
| `draft.rs` | guessed tokens |
| `multi.rs`, `relay.rs` | two cards; and how they read a prompt in turns |
| `pages.rs` | memory of the card that changes hands while the engine runs |
| `metrics.rs`, `selftest.rs`, `unit_tests.rs` | result rows and tests |

`eval/` has the tests in Python and shell, [TESTING.md](TESTING.md) describes them.

## From a start to an answer

**Start.** `Engine::load` maps the file, copies the weights to the card, takes the tuning table from the cache or makes one, sizes the KV cache for what is left, and compares a decode step as a graph with the same step launched kernel by kernel. If the two differ, it does not use the graph.

**Prefill.** `plan_calls` cuts the prompt into calls of at most 2,048 tokens (4,096 on cards with more than 28 SMs). A call goes through all layers:

- In a DeltaNet layer: the projections, a short convolution, then the state. Its kernels (`dn_chunk`, `dn_scan`) take 64 tokens at a time, one group after the other.
- In an attention layer: projections, K and V into the cache, and a flash attention kernel on tensor cores. Its time grows with the tokens in front, so deep in a long prompt attention decides the speed (F37).
- The feed-forward part: both input matrices and their product in one kernel, then the output matrix.

**Decode.** The same layers with a single row and other kernels. Here the speed of the memory decides, because every weight is read once per token. The kernels keep x in registers and issue all loads of a group before they use the first (F28). About 400 launches are recorded once as a CUDA graph and replayed, which removes the gaps between them. A DeltaNet state is written back on every fourth token only (F48).

**Quantized files.** Q4_K, Q5_K, Q6_K and Q8_0 weights stay as they are on the card, except on cards without tensor cores and for a few small matrices, which become fp16. Decode multiplies them directly. Prefill unpacks them tile by tile inside the multiplication, between the tensor instructions (F47).

## Numbers and rounding

| | |
|---|---|
| Weights (bf16 file) | stored as fp16, which holds them exactly except for values below 2^-17 |
| Inputs and outputs of a multiplication, KV cache | fp16 |
| Every sum, the residual between layers, the logits | fp32 |
| Experts of a prompt or answer | sums of 8-bit integer products, which are exact, with a small rest in fp32 (F57) |

The reference is Hugging Face's model in fp32. Its bf16 model rounds more than Ferrix does, so agreeing with that one is no goal (F41).

## The same bits every time

Sums of floating point numbers depend on their order. Ferrix keeps the order fixed, so that the way to a result cannot change it:

- Every kernel that the tuner may choose adds the K products of an output in the same order, whatever its tile. Variants that split K are not allowed (F16).
- A prompt is cut at multiples of 64 tokens, where the DeltaNet kernels start a new group anyway, and never ends in a call of fewer than 64, because very short calls run other kernels (F39).
- In a decode step with several requests, each row is computed as if it were alone.
- With two cards the sum of a row stays on one card, and rows cross as fp32.
- An expert gives the same bits on both cards and on the processor.
- Saved states are copies, not recomputed.

The engine checks some of this at every start, and [the tests](TESTING.md) check the rest.

### Where the output may change

- A Q4_K_M file with `--slots 2` or more runs other kernels than with one slot.
- Cards of different generations may differ in the last bit. The order inside a tensor core is not documented by NVIDIA, and cards without them run other kernels. Our two cards, both RTX 30, agree.
- A new version of Ferrix, if its pull request says so.

A difference in the last bit changes the text only where two tokens are almost equally likely.

## The tuner

At the first start of a model on a card, Ferrix times the candidates on the real weights and writes a table to `~/.cache/ferrix/tune`. Later starts replay it. The file name holds the card, its SM count, the shape of the model and a hash of the kernels, so a changed kernel gets a new table.

| What | Candidates |
|---|---|
| tile of every prefill multiplication, for 27 numbers of rows | those of 46 tiles (25 for quantized weights) that fit the shared memory of the card |
| layout of the DeltaNet scan | 7 |
| decode kernels per matrix | 22, and 2 kernels with several layouts for quantized weights |
| length of the prefill calls | every multiple of 64 up to the limit, at the start of a prompt and deep in one; `plan_calls` then finds the fastest cut for each prompt |
| one card or two, if the estimate is close | the best layout of each |

A candidate is used only if it beats the reference by 2% and gives its bits. `ferrix autotune M` prints the table, `ferrix gemm-tune` times all tiles on random data.

Three things that a tuner gets wrong easily, and this one did: a probe that punishes some candidates by its own length (F42), a probe too short to meet the power limit of the card (F44), and timing under a profiler (F31).

## Several requests

`sched.rs` takes a request into a free slot, reads its prompt call by call, and takes all running requests along in every step. Between two calls of a prompt, the answers get their share of the time. With experts, where calls are long, a call stops between two layers instead, the answers take a step in buffers of their own, and the call goes on (F65).

The step reads the weights once for all rows, which is why several requests are cheap. Up to 8 rows go into one step; more run in groups of 8.

A slot saves its state at a few points. A new prompt that begins like an old one starts from the last point that both share, in its own slot or in a copy from another.

## Guessed tokens

The files of many models have one layer more than the model needs. It takes the hidden state behind a token and the next token, and guesses the one after that. `draft.rs` runs it in front of a step and puts the guesses into the step as rows of their own, behind the token they belong to. The step reads the weights once for all of its rows, so a row more costs little, and a guess that was right is a token for free.

- **The answer stays the same**, bit for bit. A row gives the same logits whatever runs next to it, and a guess only counts if it is the token that the row in front of it gives, drawn tokens included.
- **A wrong guess is taken back.** Its K and V are written over. The recurrent states keep the updates of guesses apart until the next step says which of them to leave out (`delta_token` and `conv_step_d` in `ferrix.cu`).
- **Which guesses run.** The layer says how likely each one is. Up to 3 for each request, and 8 rows in a step: the free rows go to the likeliest. With more than 4 requests there are none.
- **What came before.** If the last 12 tokens stand in the text already, what came after them is the guess, and the layer need not run.
- **Cheap guesses.** The layer remembers the last 2,048 tokens of each text only, a prompt runs through it only at its end and after the first token is out, and it picks its guess from the first 32,768 tokens of the vocabulary, the frequent ones, unless the text is full of others.

## Models with experts

A layer picks 8 of 256 experts per token. All of them lie in RAM (`moe.rs`), and the most used also on the card. A step works like this:

1. The card computes which experts each token takes and writes that into memory that the processor can see.
2. The card computes the experts it has. A team of processor threads computes the others at the same time, with the same integer arithmetic.
3. A kernel on the card waits for the threads' result and adds everything up in a fixed order.

Nothing is launched from the host between the layers, so a whole step is one graph. Meanwhile a thread counts the picks and exchanges experts on the card for ones in more use.

In a prompt many tokens share an expert, so there the missing ones are copied to the card, for the next layer ahead of time, and the processor takes those that only a few tokens want.

If RAM is short, the least used experts are read from the file (`disk.rs`). The counts are kept for the next start.

Qwen4 adds four residual streams, a table of 160 million rows for pairs and triples of tokens, which the processor looks up before a call starts, and attention that picks 2,048 earlier tokens.

## Two cards

GeForce cards cannot read each other's memory. They trade through pinned RAM, and a kernel on each card waits for the other's part: 7 to 10 us for 5 KB (F50).

- Answers: every card has a share of the rows of each matrix, and the cards trade four times per layer.
- Prompts, where each card has room for the whole model: the cards read the text in turns (`relay.rs`). While one is at layer 10 of its part, the other is at layer 9 of the next. In front of each layer it gets what the part before left there: K and V, or the states. In the end each card has everything; saved states follow beside the answer. No wrong bit stays: both add up what went over, and if the sums differ the prompt is read again.
- Prompts of larger models: the first layers are on one card and the rest on the other. Sharing rows would move gigabytes (F51).
- Models with experts: the second card has the last rows of the output matrix (`lm_head`) too, as many as its memory speed allows, and gives its part of the logits in every step of an answer. The first card keeps the whole matrix for prompts.
- Experts: the second card is a place for more of them. Each runs where it is, in answers and in prompts, and a prompt leaves those of the second card there (F77), except in calls of 4,096 tokens (F82).
- Guessed tokens: both cards have rows of the layer that guesses, and the first one decides which guesses a step gets. When an answer begins, the layer reads the last 256 tokens of the prompt.
- More than 8 requests: a step takes 8, so where there is room each card gets a copy of the model and a share of the slots.

`plans` in `multi.rs` estimates all layouts from the free memory, the speeds and the measured time of an exchange, and the best is loaded. Every transfer carries check words.

## Memory

- The context is as long as the card allows. For models with experts it is a range of addresses that gets memory in pieces of 2 MiB while a text grows, and the least used experts give up their places for it (F64).
- A chat that loses its slot goes to RAM and comes back from there.
- Copies between RAM and card are checked, because RAM and cables do flip bits (F36). What stays in RAM for long has checksums and a thread that goes through them.

## How to add something

**A tile.** Add a `TC_VARIANT(...)` line in `kernels/ferrix.cu` and its entry in `TC_VARIANTS` in `src/gpu.rs`. The tuner and `gemm-var` find it there.

**A generation of cards.** Add its number to `NATIVE_ARCHS` in `build.rs`. The tensor-core kernels are empty in builds below sm_80, and an empty kernel writes nothing and reports nothing. `tc_capable` keeps them from being started: extend it only together with kernels that have a body for that card. Then run `gemm-test`, `attn-test`, `deltanet-test`, `gemm-var` and `gemv-var`.

**A format of weights.** `Dtype` in `src/weights.rs`, the unpacking in the kernels, and `Q_TILES` and `Q_VARIANTS` in `src/gpu.rs`. Compare the unpacked values with those of `gguf-py` before anything else (F59).

**A model.** `Cfg` in `src/model.rs` reads the shape and refuses what it does not know, and `src/chat.rs` knows a template by its exact text. A new kind of layer gets a file of its own, as `qwen4.rs` did.

**A command or option.** `src/main.rs`, and [USAGE.md](USAGE.md).
