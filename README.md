# Ferrix

An LLM inference engine written in Rust and CUDA, with no Python in the engine. NVIDIA GPUs only, CUDA 12.x.
Ferrix measures your GPU when a model loads and picks its kernel variants (GEMM tiles, DeltaNet scan slicing, decode GEMV) from those measurements instead of from hard-coded values for one card.

Status: early. Qwen3.5 0.8B, 2B and 4B (bf16, safetensors) run end to end, and so do GGUF files of them: Q8_0 of all three, Q4_K_M of the 2B. The kernels read the quantized weights directly. At a short context the 2B takes 2.5 GiB of GPU memory in Q8_0 and 1.7 GiB in Q4_K_M, where the bf16 model takes 4.0 GiB. The 4B takes 5.2 GiB in Q8_0 and so runs on an 8 GB card, where its bf16 model does not fit. Qwen3.5-35B-A3B, a mixture of 256 experts per layer, runs from its 20.7 GiB UD-Q4_K_XL GGUF file on one card that cannot hold it (see [Models with experts](#models-with-experts)). So does Qwen4-35B-A3B with its n-gram table of 10.7 GiB (see [Qwen4-35B-A3B](#qwen4-35b-a3b)). Weights are read as bf16 and multiplied in fp16; the residual stream, every total and the final logits are fp32. On the nine suite prompts, the mean logit error against Hugging Face's fp32 model is 0.0023 for the 0.8B, 0.0016 for the 2B and 0.0011 for the 4B. Hugging Face's own bf16 model has 0.0137, 0.0130 and 0.0115.

## Speed

Tokens per second at batch 1 with bf16 weights, and in brackets the difference to llama.cpp b13562 (unmodified, the same weights as a bf16 GGUF, flash attention on, its best ubatch) on the same card. Measured with the code of [#103](https://github.com/hsice-ki/ferrix/pull/103); method and history are in [docs/PERF_LOG.md](docs/PERF_LOG.md).

| Prefill, prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 7,625 (+29%) | 5,526 (+46%) | 3,920 (+19%) | 2,790 (+23%) | 1,882 (+16%) |
| 512 | 16,610 (+87%) | 12,040 (+82%) | 8,078 (+61%) | 6,102 (+69%) | 3,462 (+41%) |
| 4,096 | 18,227 (+67%) | 12,950 (+59%) | 9,078 (+50%) | 6,596 (+52%) | 3,499 (+33%) |
| 16,384 | 15,665 (+52%) | 11,309 (+50%) | 8,432 (+45%) | 6,150 (+47%) | 3,200 (+29%) |
| 32,768 | 13,230 (+50%) | 9,563 (+45%) | 7,668 (+45%) | 5,584 (+44%) | 2,914 (+29%) |
| 65,536 | 10,040 (+46%) | 7,334 (+40%) | 6,488 (+44%) | 4,754 (+42%) | 2,415 (+27%) |
| 131,072 | 6,764 (+41%) | 4,998 (+36%) | 4,940 (+44%) | 3,642 (+38%) | does not fit |
| 262,016 | 4,089 (+42%) | 3,051 (+33%) | 3,336 (+50%) | 2,491 (llama.cpp does not fit) | does not fit |

| Decode, tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 0 | 192.1 (+28.5%) | 125.8 (+17.6%) | 83.5 (+1.6%) | 53.6 (+1.7%) | 38.2 (-0.5%) |
| 4,096 | 186.2 (+28.4%) | 122.3 (+17.3%) | 82.4 (+1.7%) | 52.9 (+1.8%) | 37.6 (-0.5%) |
| 65,536 | 128.8 (+18.2%) | 83.6 (+11.4%) | 68.8 (+1.5%) | 44.1 (+1.5%) | 30.7 (-0.2%) |
| 262,016 | 65.1 (+11.0%) | 41.8 (+6.0%) | 45.3 (+2.5%) | 28.9 (llama.cpp does not fit) | does not fit |

The 2B from a Q4_K_M GGUF file (Unsloth's), and in brackets the difference to the best of 24 llama.cpp runs on the same file:

| | RTX 3060 | RTX 3050 |
|---|---|---|
| Prefill, 64 tokens | 4,936 (+6%) | 3,797 (+1%) |
| Prefill, 512 tokens | 7,679 (level) | 5,609 (level) |
| Prefill, 4,096 tokens | 8,400 (+5%) | 6,338 (+9%) |
| Decode | 210.5 (+9%) | 141.8 (+6%) |

The mean logit error against the exact result of that file is 0.0017 for Ferrix and 0.025 for llama.cpp.

Q8_0 GGUF files, and in brackets the difference to the best of eight llama.cpp runs on the same file:

| | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 | 4B, RTX 3050 |
|---|---|---|---|---|---|---|
| Prefill, 64 tokens | 9,530 (+24%) | 7,088 (+23%) | 5,458 (+21%) | 4,037 (+21%) | 2,658 (+22%) | 1,950 (+29%) |
| Prefill, 512 tokens | 17,465 (+27%) | 12,673 (+46%) | 8,663 (+5%) | 6,506 (+10%) | 3,656 (+1%) | 2,717 (+6%) |
| Prefill, 4,096 tokens | 18,629 (+33%) | 13,752 (+33%) | 9,482 (+14%) | 7,003 (+14%) | 3,674 (+2%) | 2,786 (+4%) |
| Decode | 322.7 (+22%) | 219.9 (+15%) | 149.4 (+7%) | 97.6 (+6%) | 69.0 (+5%) | 44.6 (+4%) |

The mean logit error against the exact result of the same file is 0.0021, 0.0016 and 0.0012 (0.8B, 2B, 4B) for Ferrix and 0.028, 0.027 and 0.019 for llama.cpp.

The first launch of a model on a card times the kernels (45 s for the 0.8B and 74 s for the 2B on the RTX 3050; 34 s, 55 s and, for the 4B, 54 s on the RTX 3060); later launches replay the result.

## Requirements

- Linux x86_64 and an NVIDIA GPU with a recent driver.
- CUDA toolkit 12.x (tested with 12.9). CUDA 13 is not supported because it drops Pascal.
- A host compiler that nvcc accepts: `g++-12`, `g++-13` or `g++-14`.
- Rust (edition 2024) and cargo.
- A Hugging Face model folder in safetensors format (`config.json`, `tokenizer.json`, `model*.safetensors`), or a `.gguf` file, which needs no other file: Qwen3.5 in Q8_0 (0.8B, 2B, 4B), Q4_K_M (2B) or UD-Q4_K_XL (35B-A3B, best with 19 GiB of free RAM), and Qwen4-35B-A3B in UD-Q4_K_XL (two files, best with 33 GiB of free RAM). Other types are refused by name.

## How to run

```
cargo build --release
cargo run --release -- generate /path/to/Qwen3.5-0.8B --prompt "The capital of France is" -n 32
cargo run --release -- generate /path/to/Qwen3.5-2B-Q4_K_M.gguf --prompt "The capital of France is" -n 32
```

Chat (Qwen3.5 and Qwen4; a model with another chat template is refused):

- One answer: `ferrix generate <model> --chat --prompt "Why is the sky blue?" [--system TEXT] [--think | --no-think]`
- A conversation: `ferrix chat <model> [--system TEXT] [--think | --no-think]`, one message per line; `/clear` forgets, `/exit` ends.
- A file of requests: `ferrix batch <model> --input in.jsonl --output out.jsonl [-n 64]`, each line `{"custom_id", "prompt" or "messages", "max_tokens", "tools", "enable_thinking"}`.
- The prompt a chat request becomes, with its token ids and no GPU: `ferrix render <model> cases.jsonl`, each line `{"messages", "tools", "enable_thinking"}`.

`chat`, `batch` and `serve` do not read again what the request before already covered: a turn reads the new text plus at most a few hundred tokens of the old, and requests that share a long start (a system prompt) resume at its end from the third one on. The bits are those of reading everything, and no first token is slower for it. For this Ferrix keeps four copies of its recurrent state on the GPU (75 MiB on the 0.8B and 2B, 197 MiB on the 4B), taken from the context.

Answers go to stdout, thinking to stderr. Without `--think` or `--no-think` the model's template decides (0.8B and 2B: no thinking; 4B: thinking). As with Hugging Face, a marker such as `<|im_end|>` typed inside a message becomes that special token.

The context is the model's full length (262,144 tokens) when it fits in the card's free memory, and the longest that fits otherwise; `--ctx N` allocates less. The 4B gets 95,838 tokens on a 12 GB card, about 7,000 fewer than without the saved states and their buffers. `--prompt-file F` reads the prompt from a file, for prompts too long for a command line.

`generate` takes the most likely token at every step. `--temperature T` (above 0) samples instead, with `--top-k N`, `--top-p P` and `--min-p P` filtering in the order Hugging Face applies them (all off unless given) and `--seed N` to repeat a run; without `--seed` the seed used is printed.

`cargo run --release -- serve /path/to/Qwen3.5-0.8B` answers the OpenAI API (`/v1/models`, `/v1/completions`, `/v1/chat/completions`) on `http://127.0.0.1:8000`; `--port N` picks another port. A request whose `Host` or `Origin` is not this machine (`127.0.0.1`, `localhost`, `[::1]`) is refused with 403, so a web page cannot reach the server; a proxy in front must send such a `Host`.

Chat requests take `tools` with `tool_choice` `auto` or `none`: a reply that is a well-formed call comes back as `tool_calls` (streamed, each call whole in one chunk) with arguments typed by the tool's schema, and the calls and their `role: "tool"` results can be sent back as history. A malformed call stays text. `required` or a named function is refused: nothing forces the model to call. With `parallel_tool_calls` false a reply brings its first call only.

`serve` and `batch` take `--slots N` (default 1) to run N requests at once: each decode step reads the weights once for all of them (more than 8 run in groups of 8), so the total tokens per second rise while each request gets somewhat fewer. Every request gets the bits it gets alone. A slot has its own state and context, `--ctx` is the context of one slot, and the free memory is split between them; a number that does not fit is refused.

- **A long prompt does not hold up the others.** While `serve` reads one, the running answers keep about 70% of their speed and pause for less than 70 ms. The prompt pays for that: it takes 3.4 to 4.1 times as long as on an idle server. A prompt that needs less than about 150 ms is read at once. `batch` reads prompts as fast as it can, since nobody waits for its single answers.
- **Short prompts that wait are read together**, up to 8 in one call.
- **A chat that loses its slot waits in RAM.** Whoever goes on with it reads only the new text, also when more chats than slots take turns. These chats take at most half of the RAM that is free, and the one that waited longest goes first. This works on one card.
- **A common start is read once.** When several requests begin with the same text (a system prompt), one slot reads it and the others copy it, also when they all arrive at the same moment.
- **A GGUF file takes slots too.** A Q8_0 file is decoded by the same kernels with any number of slots. A Q4_K_M file is decoded by other kernels with more than one slot, made for several requests. A request that runs alone is then 4 to 5% slower than with `--slots 1`, and its text can differ from that of `--slots 1` where two tokens are almost equally likely. On a card without tensor cores, more slots do not raise the total speed of a quantized file.

Decode, tokens per second of all requests together at 128 tokens of context, RTX 3060 / RTX 3050:

| requests at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 0.8B | 195 / 128 | 378 / 249 | 704 / 472 | 1,237 / 832 |
| 0.8B Q8_0 | 322 / 220 | 618 / 423 | 1,135 / 789 | 1,978 / 1,380 |
| 2B | 85 / 54 | 167 / 107 | 320 / 208 | 584 / 389 |
| 2B Q8_0 | 149 / 98 | 292 / 191 | 554 / 369 | 1,023 / 687 |
| 2B Q4_K_M | 206 / 139 | 399 / 269 | 754 / 512 | 1,331 / 927 |
| 4B | 39 / does not fit | 76 / - | 148 / - | not measured |
| 4B Q8_0 | 69 / 45 | 134 / 87 | 255 / 167 | 464 / does not fit |
| 35B-A3B Q4_K_XL | 70 / 49 | 105 / 76 | 165 / 99 | 209 / 115 |
| Qwen4-35B-A3B Q4_K_XL | 70 / 48 | 116 / 78 | 170 / 108 | 217 / 128 |

`scripts/run.sh` does the same `cargo run --release --` call and puts cargo and CUDA on PATH for that call. `FERRIX_GPU=<index or UUID>` picks the GPU on a multi-GPU machine, `FERRIX_GPU=0,1` two of them.

Other commands: `info`, `tokenize`, `bench`, `verify`, `autotune`, and the kernel self-tests `gemm-test`, `gemm-tune`, `deltanet-test`, `attn-test`, `sample-test`, `kernel-info`, `cache-test <model>`, `batch-test <model>`. Every command and every measured field is described in [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md).

## Models with experts

Qwen3.5-35B-A3B has 256 small networks ("experts") in each of its 40 layers, and a token uses 8 of them per layer. They are 18.2 GiB of the 20.7 GiB file, so they do not fit a 12 GB card. Ferrix keeps them in the memory of the computer, and as many as fit also on the card. The embedding table (0.5 GiB) stays in the memory of the computer too. When a token picks an expert that is not on the card, the CPU runs it. While Ferrix answers, the experts that the text uses most move onto the card, in the place of those it uses least.

```
cargo run --release -- generate /path/to/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf --prompt "The capital of France is" -n 32
```

- It takes 19 GiB of RAM if that much is free. With less, the experts used most stay in RAM and the others are read from the file when a token wants them, so put the file on an SSD. `--expert-ram 8` limits the experts to 8 GiB; the least is 3.5 GiB. The output has the same bits.
- Any 64-bit PC gives the same output; AVX2 gives the speed.
- Decode runs at 78.8 tokens per second on an RTX 3060, where 115 of the 256 experts of each layer fit and 88% of the picks are on the card, and at 52.4 on an RTX 3050 (59 of 256, 71%), with 12 cores of a Xeon E5-2650 v4. llama.cpp's best placement gives 43 and 32.
- The output has the same bits wherever an expert runs and however a prompt is cut: the card and the CPU compute the same integers, and add the rest in the same order ([FINDINGS F57](docs/FINDINGS.md)). So moving experts changes only the speed.
- The context is the model's 262,144 tokens on 12 GB and 225,280 on 8 GB, and costs nothing until a text fills it: the KV cache takes memory from the experts in steps of 4,096 tokens (80 MiB, the room of one expert per layer) and gives it back when the text is gone. So long texts are answered more slowly, in tokens per second:

  | tokens in front of the answer | 128 | 4,096 | 32,768 | 131,072 | 261,800 |
  |---|---|---|---|---|---|
  | RTX 3060 | 79 | 76 | 60 | 32 | 20 |
  | RTX 3050 | 51 | 49 | 39 | 20 | 14 (224,980 tokens) |
  | both | 89 | 85 | 64 | 36 | 22 |

- A bit that changes in RAM does not stay: every expert, the embedding table and the n-gram table have checksums, a background check goes through all of them every few minutes, and wrong bytes are read from the file again, with a line in the log.
- Ferrix remembers which experts your texts use (in `~/.cache/ferrix/experts`, counts only) and puts those on the card at the next start. The first answer then runs at 78 tokens per second on the RTX 3060, and at 56 with 8 GiB of RAM for the experts.
- The mean logit error against the exact result of the file is 0.030 on the nine suite prompts, 0.068 for llama.cpp and 0.060 for Hugging Face in bf16. It is higher than for the other models because close calls between experts tip over with the smallest rounding error, also in Hugging Face's fp32 model ([FINDINGS F52](docs/FINDINGS.md)).
- Prompts, tokens per second. Ferrix: the first one after a load; later ones are faster, because their experts are on the card by then. llama.cpp: the best placement for each length.

  | | 64 tokens | 512 | 4,096 |
  |---|---|---|---|
  | RTX 3060: Ferrix / llama.cpp | 319 / 139 | 914 / 550 | 2,791 / 1,256 |
  | RTX 3050: Ferrix / llama.cpp | 194 / 65 | 412 / 257 | 1,395 / 622 |

- `--slots N` works, and each request gets the bits it gets alone. A slot costs nothing until a request uses it, so a request that runs alone in a server with 8 slots is as fast as with one. Without `--ctx` every slot gets an equal share of what the memory of the card can hold.
- Several requests gain less than with the other models: 8 together get 209 tokens per second on the RTX 3060 and 115 on the RTX 3050, which is about a third of eight times one request, where the other models get 70% and more. llama.cpp gets 70 on the RTX 3060. Eight different texts need about 53 different experts per layer in every step, and the CPU runs those that are not on the card. Making this faster is [issue #113](https://github.com/hsice-ki/ferrix/issues/113).
- A long prompt does not hold up the answers beside it: while `serve` reads 7,000 tokens, three answers keep 67% of their speed or more and pause for up to 0.1 s on the RTX 3060 and 0.2 s on the RTX 3050. The prompt takes about 3.6 times as long as alone: 9 s and 15 s.
- A second card holds more experts and runs them in answers: with an RTX 3050 beside the RTX 3060, 214 of the 256 experts of each layer are on a card, and decode runs at 84 to 89 tokens per second. Several requests gain more: 8 together get 282 tokens per second instead of 209, with 9 slots of 8,192 tokens. Prompts still run on the first card alone. As with other models there is nothing to set.

Decode on an RTX 3060 by the RAM for experts, with the file on a Samsung 970 EVO:

| `--expert-ram` | all (18.2 GiB) | 12 | 8 | 4 |
|---|---|---|---|---|
| Tokens per second in a text that goes on | 83 | 81 | 77 | 60 |
| The first 160 tokens with nothing on the card yet | 79 | 54 | 33 | 29 |
| Experts read from the file per token | 0 | 0.2 | 0.7 | 4.5 |
| Prompt of 4,096 tokens in a text that goes on, tokens per second | 2,857 | 2,648 | 2,538 | 1,413 |

### Qwen4-35B-A3B

```
cargo run --release -- generate /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --prompt "The capital of France is" -n 32
```

Give the first of the two files; the second one must be next to it. All of the above holds for this model too. What is new:

- **The n-gram table.** The model looks up every pair and every triple of tokens in a table of 160 million rows. Ferrix keeps the whole table in RAM (10.7 GiB) if that fits beside the experts (20 GiB). If not, the experts get the RAM, and the rows are read from the file: 16 short reads per token, done before the card needs them. The output has the same bits, and answers are about 4% slower. There is nothing to set.
- **Sparse attention.** Above 2,048 tokens the model itself picks which 2,048 earlier tokens a new one looks at, so long texts slow its answers down less: 53 tokens per second behind 30,000 tokens and 35 behind 240,000 on the RTX 3060. The context is 262,144 tokens on 12 GB and 172,032 on 8 GB.
- **Guesses.** The file has a layer that guesses its next token. Ferrix checks one or two guesses in the same step as the token in front of them, and takes the wrong ones back. If the last 12 tokens stand in the text already, what followed them there is the guess. The output has the same bits as without guesses, also with a temperature. This works with one slot (the default).
- Decode, tokens per second. The question decides how many guesses are right. llama.cpp is its best placement, without guesses.

  | | no guesses | story | explanation | code | JSON | a given file with one change | llama.cpp |
  |---|---|---|---|---|---|---|---|
  | RTX 3060 (96 of 256 experts per layer on the card) | 69.1 | 90.7 | 97.5 | 98.3 | 107.8 | 119.5 | 36 |
  | RTX 3050 (46 of 256) | 46.8 | 60.0 | 60.4 | 61.4 | 65.3 | 70.5 | 27 |
- Prompts, tokens per second. Ferrix: the first one after a load; later ones are faster. llama.cpp: the best placement for each length.

  | | 64 tokens | 512 | 4,096 |
  |---|---|---|---|
  | RTX 3060: Ferrix / llama.cpp | 229 / 91 | 774 / 404 | 2,213 / 938 |
  | RTX 3050: Ferrix / llama.cpp | 151 / 52 | 364 / 250 | 1,170 / 591 |

- The mean logit error against the exact result of the file is 0.074 on the nine suite prompts, 0.119 for llama.cpp and 0.119 for Hugging Face in bf16. Close calls between experts make almost all of it: if Hugging Face's fp32 model takes the experts that Ferrix picked, the two are 0.001 apart.
- With an RTX 3050 beside the RTX 3060, 184 of the 256 experts of each layer are on a card, and decode runs at 73 tokens per second (103 with guesses). Eight requests at once get 217 tokens per second together on the RTX 3060 alone and 128 on the RTX 3050, about a third of eight times one request.

## Which GPUs work

- Tested: RTX 3060 and RTX 3050 (sm_86).
- The tensor-core prefill path needs sm_80 or newer. Older GPUs fall back to a slower CUDA-core path.
- Volta, Turing, Pascal and consumer Blackwell are open work: issues [#67](https://github.com/hsice-ki/ferrix/issues/67), [#68](https://github.com/hsice-ki/ferrix/issues/68), [#70](https://github.com/hsice-ki/ferrix/issues/70), [#71](https://github.com/hsice-ki/ferrix/issues/71), [#72](https://github.com/hsice-ki/ferrix/issues/72), tracked in [#69](https://github.com/hsice-ki/ferrix/issues/69). If you have one of these cards, a run of the hardware probe or the benchmarks is useful.
- One process uses one or two GPUs (next section), not more.

## Two GPUs

With two cards Ferrix runs a model on both when that is faster or when one has no room for it. The output has the same bits as on one card. There is nothing to set: without `FERRIX_GPU` it takes the card with the fastest memory and the next one, if both have tensor cores and the second has at least a quarter of the speed. `FERRIX_GPU=0` keeps it on one card.

- **A model with experts** uses the second card only for experts ([above](#models-with-experts)). The points below are about the other models.
- **Prompts are read by layers.** The first layers are on one card and the others on the second. The two work on different parts of a long prompt at the same time.
- **Answers are written by rows.** Each card holds a share of the rows of every matrix, by the speed of its memory, and the cards trade their results four times per layer.
- **The layout is picked at load** from the free memory and speed of the cards and the measured time of an exchange between them. When one card and two look about equally fast, Ferrix times both once and keeps the result with the tuning tables. A longer `--ctx` gets a layout with room for it: the 4B has its full 262,144 tokens on 12 + 8 GB, but then writes answers more slowly than one card would.
- **Every transfer is checked.** GeForce cards reach each other only through the memory of the computer. A bit that flips on the way is put right, or the copy is repeated. If a card stops answering, the request ends with an error after about 5 seconds.

The RTX 3060 alone, and with the RTX 3050 beside it (bf16 where the column names no format):

| | 0.8B | 2B | 4B | 2B Q4_K_M | 4B Q8_0 |
|---|---|---|---|---|---|
| First token, 64 tokens | 8.4 / 10.5 ms | 16.3 / 20.4 ms | 34.0 / 41.4 ms | 13.3 / 15.5 ms | 24.7 / 28.6 ms |
| First token, 512 tokens | 31.1 / 32.5 ms | 64.2 / 61.4 ms | 149 / 140 ms | 68.1 / 58.4 ms | 142 / 121 ms |
| First token, 4,096 tokens | 222 / 172 ms | 451 / 325 ms | 1,154 / 854 ms | 484 / 351 ms | 1,112 / 825 ms |
| First token, 16,384 tokens | 992 / 680 ms | 1,881 / 1,250 ms | 4,929 / 3,438 ms | 2,020 / 1,407 ms | 4,791 / 3,349 ms |
| Decode, tokens per second | 196 / 220 | 85 / 114 | 38.8 / 55.1 | 206 / 217 | 68.8 / 89.0 |
| 4 requests at once, all together | 703 / 782 | 320 / 419 | 148 / 203 | 751 / 744 | 254 / 313 |

A prompt of 64 tokens starts 2 to 7 ms later on two cards. The 0.8B in Q8_0 stays on one card, which is as fast. With `--slots 8` and eight requests at once the 2B in Q4_K_M writes 5% fewer tokens per second on two cards; its prompts are read faster.

## Tests

Needs a CUDA GPU, cargo, git and python3, a Hugging Face model folder, and a folder with one reference sub-folder per prompt (`fr p1 p2 p3 p4 med p5 p6 long`; made with `eval/dump_reference.py`):

```
eval/suite.sh --model <HF model dir> --ref <reference dir> --speed
```

It builds the tree, runs the GPU self-tests, checks that 10 fresh processes give one logits hash, and compares logits and greedy output with `origin/main` on nine prompts. With `--speed` it also times 64, 1024 and 4096 tokens against the base. Results go to `target/suite-out/summary.txt`; the exit status is 0 only when every stage passes. Options are listed in the header of `eval/suite.sh`.

The Python in `eval/` is test and reference tooling. It is not part of the engine or its build.

## Documentation

| | |
|---|---|
| [SPEC.md](SPEC.md) | goals, scope and definition of done |
| [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) | commands, result rows, how to read a change |
| [docs/PERF_LOG.md](docs/PERF_LOG.md) | speed history, one entry per change |
| [docs/FINDINGS.md](docs/FINDINGS.md) | mistakes made and lessons learned |
| [docs/AUTOTUNE.md](docs/AUTOTUNE.md) | what the load-time tuner measures and picks |
| [docs/PROFILES.md](docs/PROFILES.md), [docs/COMPUTE.md](docs/COMPUTE.md), [docs/SCAN.md](docs/SCAN.md) | Nsight profiles, pipe utilization, DeltaNet scan analysis |

Measured results are committed in `results/*.jsonl`, one JSON row per run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
