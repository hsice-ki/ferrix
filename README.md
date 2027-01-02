# Ferrix

Ferrix runs large language models on NVIDIA cards. It is one program written in Rust and CUDA, with no Python in it, and it answers from a terminal or as a server with the APIs of OpenAI and Anthropic.

- **Models larger than the card.** A mixture-of-experts model of 20.7 GiB runs on a card with 8 or 12 GB at 52 or 79 tokens per second: the experts in use sit on the card, the others in RAM or on the SSD.
- **Tuned on your card.** On the first start Ferrix times its kernels on the card it finds and keeps the fastest. Nothing is chosen from a list of known cards.
- **The same answer every time.** The output does not change with the number of requests, the way a long prompt is cut, a second card or where an expert runs. [The few exceptions](docs/ARCHITECTURE.md#where-the-output-may-change) are written down.
- **Closer to the exact result.** The logits are 1.6 to 17 times closer to the exact result than llama.cpp's on the same quantized file.

Status: early and moving fast. It is developed on two cards, an RTX 3060 and an RTX 3050.

## Speed

Tokens per second on an RTX 3060 12 GB, one request, against the best llama.cpp setting we found on the same card and the same weights:

| Model | Prompt of 4,096 tokens | Answer |
|---|---|---|
| Qwen3.5 2B, Q4_K_M | 9,351 (+17%) | 210.5 (+9%) |
| Qwen3.5 4B, Q8_0 | 3,891 (+8%) | 69.0 (+5%) |
| Qwen3.5 4B, bf16 | 3,499 (+33%) | 81.5 (+27%) |
| Qwen3.5-35B-A3B, UD-Q4_K_XL | 2,964 (2.4 times) | 82.9 (1.9 times); from a file with the layer for guesses 128 (2.6 times) |
| Qwen4-35B-A3B, UD-Q4_K_XL | 2,313 (2.5 times) | 75.9 (2.1 times); with guesses 102 |

Answers with guesses are the mean of 30 questions, and llama.cpp guesses there too where it can (not for Qwen4). [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has every length, the RTX 3050, several requests at once, two cards, the error of the logits, how it was measured, and where Ferrix is not ahead.

## What runs

| Model | Files | Memory |
|---|---|---|
| Qwen3.5 0.8B, 2B, 4B | Hugging Face folder (bf16, or loaded as Q8_0 with `--quantize q8_0`) or GGUF in Q8_0 or Q4_K_M | 1.0 GiB (0.8B Q4_K_M) to 12 GB (4B bf16) on the card |
| Qwen3.5-35B-A3B | GGUF in UD-Q4_K_XL | a card with 8 GB or more; best with 19 GiB of free RAM, 3.5 GiB is the least |
| Qwen4-35B-A3B | GGUF in UD-IQ2_XXS, UD-Q4_K_XL or Q8_0 (two files each) | the same card; best with 23, 33 or 53 GiB of free RAM |

All of them read pictures; a GGUF model needs its `mmproj` file for that ([how](docs/USAGE.md#pictures)).

| Card | State |
|---|---|
| RTX 30 series | tested on the RTX 3060 and the RTX 3050 |
| RTX 40 series, A100 | built for, not tested by us: [a report helps](CONTRIBUTING.md#run-it-on-your-card) |
| RTX 50 series | open work, [#72](https://github.com/hsice-ki/ferrix/issues/72) |
| GTX 10 series, V100, RTX 20 series | a slower path without tensor cores, not tested by us; Qwen4 does not run. Open work: [#71](https://github.com/hsice-ki/ferrix/issues/71), [#67](https://github.com/hsice-ki/ferrix/issues/67), [#70](https://github.com/hsice-ki/ferrix/issues/70) |

Not supported: AMD, Apple and CPU-only machines, Windows, other model families, video, audio, more than two cards. A file or option that Ferrix cannot handle is refused with a message.

## How to run

You need Linux x86_64, a recent NVIDIA driver, the CUDA toolkit 12 or 13, `g++` 12, 13 or 14, and [Rust](https://rustup.rs).

```
git clone https://github.com/hsice-ki/ferrix && cd ferrix
cargo run --release -- chat /path/to/Qwen3.5-2B-Q4_K_M.gguf
```

The build takes a few minutes, because it compiles the kernels for six generations of cards. The first start of a model takes about a minute more for the timing; later starts reuse it.

The same with a server, for any client of the OpenAI API, and eight requests at once:

```
cargo run --release -- serve /path/to/Qwen3.5-2B-Q4_K_M.gguf --slots 8
curl http://127.0.0.1:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

`--host 0.0.0.0` opens it to your network; set `FERRIX_API_KEY` first.

Open `http://127.0.0.1:8000` in a browser to chat.

[docs/USAGE.md](docs/USAGE.md) explains every command and option.

## Features

- Chat in the terminal, single answers, files of requests, and a server with streaming, tool calls, JSON that fits a schema, log probabilities, API keys, priorities and metrics
- Several requests at once (`--slots N`), with short pauses for the running answers while a long prompt is read
- The full context of the model, 262,144 tokens, where the card has room
- Saved chats: a new turn reads only the new text, and requests with the same system prompt read it once
- Temperature, top-k, top-p, min-p and a seed
- Two different cards on one model
- Guessed tokens for every model file with a layer for it, checked in the same step: answers come up to twice as fast and do not change

## Documentation

| | |
|---|---|
| [docs/USAGE.md](docs/USAGE.md) | every command and option, the server, large models, two cards, problems and what to do |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | speed and accuracy, and how they were measured |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the engine works and where to find things in the code |
| [docs/FINDINGS.md](docs/FINDINGS.md) | what was tried, what did not work and why |
| [docs/TESTING.md](docs/TESTING.md) | how to test a change |

## Contributing

The most useful thing is a run on a card that we do not have. It takes about ten minutes and no code. [CONTRIBUTING.md](CONTRIBUTING.md) says how, lists work that is open, and has the rules and tests for a code change.

## License

MIT, see [LICENSE](LICENSE). The codebooks in `kernels/iq2.inc` and `kernels/iq3.inc` come from [ggml](https://github.com/ggml-org/ggml), also under the MIT licence.
