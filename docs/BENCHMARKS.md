# Speed and accuracy

All speeds are tokens per second. "Prompt" is the time until the first token of the answer is there; "answer" is the speed after that.

1. [Where Ferrix is not ahead](#where-ferrix-is-not-ahead)
2. [Models with experts](#models-with-experts)
3. [Quantized files](#quantized-files)
4. [Full bf16 weights](#full-bf16-weights)
5. [Guessed tokens](#guessed-tokens)
6. [Several requests at once](#several-requests-at-once)
7. [Two cards](#two-cards)
8. [Accuracy](#accuracy)
9. [How it was measured](#how-it-was-measured)

## Where Ferrix is not ahead

| Case | |
|---|---|
| 4B in bf16, answers without guesses | 0.2 to 0.5% behind llama.cpp; with guesses on both sides Ferrix is ahead |
| 2B in Q4_K_M, prompts of 512 tokens | level |
| New kinds of text with little RAM (Qwen3.5-35B-A3B, 8 GiB for the experts) | level: 41 tokens per second at first; 54 in the first answer after a start, 83 in a text that goes on |
| Several requests, any model but Qwen3.5-35B-A3B | not compared |
| Two cards | not compared |
| Answers of the 35B models behind more than 4,096 tokens | not compared |
| Other engines (vLLM, SGLang, TensorRT-LLM) | not compared |

## Models with experts

UD-Q4_K_XL files, larger than the card. Ferrix / llama.cpp:

| | Prompt of 64 tokens | 512 | 4,096 | Answer |
|---|---|---|---|---|
| Qwen3.5-35B-A3B, RTX 3060 | 333 / 139 | 946 / 550 | 2,775 / 1,256 | 82.9 / 42.9 |
| Qwen3.5-35B-A3B, RTX 3050 | 202 / 65 | 406 / 257 | 1,377 / 622 | 53.9 / 31.6 |
| Qwen4-35B-A3B, RTX 3060 | 221 / 91 | 805 / 404 | 2,242 / 938 | 75.9 / 36.4 |
| Qwen4-35B-A3B, RTX 3050 | 157 / 52 | 364 / 250 | 1,184 / 591 | 49.6 / 27.2 |

Ferrix's prompts are the first ones after a start. Later ones are faster, because their experts are on the card by then. For llama.cpp each cell is its best placement, so no single setting of it gives a whole row.

The answers are without guesses, which make them 20 to 50% faster ([table](#guessed-tokens)).

Qwen3.5-35B-A3B behind longer texts, which take memory from the experts:

| Tokens in front of the answer | 128 | 4,096 | 32,768 | 131,072 | 261,800 |
|---|---|---|---|---|---|
| RTX 3060 | 79 | 76 | 60 | 32 | 20 |
| RTX 3050 | 51 | 49 | 39 | 20 | 14 (at 224,980) |
| both cards | 89 | 85 | 64 | 36 | 22 |

Qwen4 looks at 2,048 earlier tokens only and slows down less: 54 behind 30,000 tokens and 34 behind 240,000 on the RTX 3060. Its long prompts, tokens per second, Ferrix / llama.cpp:

| Qwen4-35B-A3B | 16,384 | 30,053 | 32,768 | 120,054 | 240,053 |
|---|---|---|---|---|---|
| RTX 3060 | 2,345 / 932 | 1,963 | 2,126 / 899 | 1,395 | 992 |
| RTX 3050 | 1,611 / 586 | 1,080 | 1,482 / 537 | 800 | does not fit |

Those of 30,053, 120,054 and 240,053 tokens are the first ones after a start.

The same model with less RAM for the experts, on the RTX 3060 with the file on a Samsung 970 EVO:

| `--expert-ram` | all (18.2 GiB) | 12 | 8 | 4 |
|---|---|---|---|---|
| Answer in a text that goes on | 87 | 85 | 83 | 61 |
| First answer after a start | 78 | 69 | 54 | 35 |
| Prompt of 4,096 tokens in a text that goes on | 2,857 | 2,648 | 2,538 | 1,413 |

## Quantized files

In brackets the difference to llama.cpp with the same file.

2B, Q4_K_M:

| | RTX 3060 | RTX 3050 |
|---|---|---|
| Prompt of 64 tokens | 4,936 (+6%) | 3,797 (+1%) |
| Prompt of 512 tokens | 7,679 (level) | 5,609 (level) |
| Prompt of 4,096 tokens | 8,400 (+5%) | 6,338 (+9%) |
| Answer | 210.5 (+9%) | 141.8 (+6%) |

Q8_0:

| | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 | 4B, RTX 3050 |
|---|---|---|---|---|---|---|
| Prompt of 64 tokens | 9,530 (+24%) | 7,088 (+23%) | 5,458 (+21%) | 4,037 (+21%) | 2,658 (+22%) | 1,950 (+29%) |
| Prompt of 512 tokens | 17,465 (+27%) | 12,673 (+46%) | 8,663 (+5%) | 6,506 (+10%) | 3,656 (+1%) | 2,717 (+6%) |
| Prompt of 4,096 tokens | 18,629 (+33%) | 13,752 (+33%) | 9,482 (+14%) | 7,003 (+14%) | 3,674 (+2%) | 2,786 (+4%) |
| Answer | 322.7 (+22%) | 219.9 (+15%) | 149.4 (+7%) | 97.6 (+6%) | 69.0 (+5%) | 44.6 (+4%) |

## Full bf16 weights

In brackets the difference to llama.cpp with the same weights.

Prompts:

| Prompt tokens | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 64 | 7,625 (+29%) | 5,526 (+46%) | 3,920 (+19%) | 2,790 (+23%) | 1,882 (+16%) |
| 512 | 16,610 (+87%) | 12,040 (+82%) | 8,078 (+61%) | 6,102 (+69%) | 3,462 (+41%) |
| 4,096 | 18,227 (+67%) | 12,950 (+59%) | 9,078 (+50%) | 6,596 (+52%) | 3,499 (+33%) |
| 16,384 | 15,665 (+52%) | 11,309 (+50%) | 8,432 (+45%) | 6,150 (+47%) | 3,200 (+29%) |
| 32,768 | 13,230 (+50%) | 9,563 (+45%) | 7,668 (+45%) | 5,584 (+44%) | 2,914 (+29%) |
| 65,536 | 10,040 (+46%) | 7,334 (+40%) | 6,488 (+44%) | 4,754 (+42%) | 2,415 (+27%) |
| 131,072 | 6,764 (+41%) | 4,998 (+36%) | 4,940 (+44%) | 3,642 (+38%) | does not fit |
| 262,016 | 4,089 (+42%) | 3,051 (+33%) | 3,336 (+50%) | 2,491 (llama.cpp does not fit) | does not fit |

Answers:

| Tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 0 | 192.1 (+28.5%) | 125.8 (+17.6%) | 83.5 (+1.6%) | 53.6 (+1.7%) | 38.2 (-0.5%) |
| 4,096 | 186.2 (+28.4%) | 122.3 (+17.3%) | 82.4 (+1.7%) | 52.9 (+1.8%) | 37.6 (-0.5%) |
| 65,536 | 128.8 (+18.2%) | 83.6 (+11.4%) | 68.8 (+1.5%) | 44.1 (+1.5%) | 30.7 (-0.2%) |
| 262,016 | 65.1 (+11.0%) | 41.8 (+6.0%) | 45.3 (+2.5%) | 28.9 (llama.cpp does not fit) | does not fit |

## Guessed tokens

Files with a layer for it ([which](USAGE.md#guessed-tokens)) let Ferrix guess the next tokens and check them in the same step. The answers have the same bits as without. 30 questions, six of each kind, answers of up to 128 tokens; the first column is without guesses, the others are with them:

| | without | story or article | chat | code | text with corrections | tool call | all |
|---|---|---|---|---|---|---|---|
| 0.8B, RTX 3060 | 192 | 262 | 280 | 337 | 404 | 425 | 327 (+70%) |
| 0.8B, RTX 3050 | 127 | 174 | 166 | 226 | 270 | 283 | 212 (+67%) |
| 2B, RTX 3060 | 84.2 | 126 | 139 | 157 | 191 | 219 | 159 (+88%) |
| 2B, RTX 3050 | 54.1 | 82.2 | 90.8 | 103 | 125 | 143 | 104 (+92%) |
| 4B, RTX 3060 | 38.6 | 66.3 | 72.9 | 79.1 | 93.9 | 110 | 81.5 (+111%) |
| Qwen3.5-35B-A3B Q4_K_XL, RTX 3060 | 86.5 | 116 | 125 | 125 | 130 | 153 | 128 (+48%) |
| Qwen3.5-35B-A3B Q4_K_XL, RTX 3050 | 56.2 | 73.2 | 76.4 | 76.9 | 74.8 | 86.2 | 77.3 (+38%) |
| Qwen4-35B-A3B Q4_K_XL, RTX 3060 | 75.9 | 94.3 | 95.4 | 97.6 | 111 | 112 | 102 (+34%) |
| Qwen4-35B-A3B Q4_K_XL, RTX 3050 | 49.6 | 60.5 | 59.9 | 60.4 | 66.7 | 67.2 | 62.8 (+27%) |

Several requests, all together, without / with guesses:

| Requests | 2 | 3 | 4 |
|---|---|---|---|
| 0.8B, RTX 3060 | 351 / 396 | 510 / 573 | 640 / 751 |
| 0.8B, RTX 3050 | 234 / 249 | 336 / 381 | 432 / 505 |
| 2B, RTX 3060 | 162 / 208 | 239 / 297 | 306 / 381 |
| 2B, RTX 3050 | 105 / 140 | 155 / 199 | 202 / 260 |
| 4B, RTX 3060 | 75.0 / 115 | 111 / 167 | 144 / 200 |
| Qwen3.5-35B-A3B Q4_K_XL, RTX 3060 | 135 / 159 | 144 / 163 | 157 / 171 |
| Qwen3.5-35B-A3B Q4_K_XL, RTX 3050 | 86.0 / 97.7 | 82.2 / 86.4 | 83.2 / 86.6 |
| Qwen4-35B-A3B Q4_K_XL, RTX 3060 | 121 / 136 | 138 / 147 | 140 / 148 |
| Qwen4-35B-A3B Q4_K_XL, RTX 3050 | 78.4 / 84.9 | 77.7 / 79.3 | 74.4 / 76.5 |

A step has 8 rows. With more than four requests it runs without guesses.

llama.cpp can use the same layer (`--spec-type draft-mtp`). The same questions on the RTX 3060, without / with, and its best number of guesses (1 to 3):

| | llama.cpp | Ferrix | replies that llama.cpp changes with guesses |
|---|---|---|---|
| 0.8B | 143 / 178 (2 guesses) | 192 / 327 | 10 of 29 |
| 2B | 78.6 / 106 (2) | 84.2 / 159 | 6 of 29 |
| 4B | 37.4 / 64.1 (3) | 38.6 / 81.5 | 4 of 29 |
| Qwen3.5-35B-A3B Q4_K_XL | 39.0 / 49.8 (3) | 86.5 / 128 | 16 of 29 |

## Several requests at once

Tokens per second of all requests together, without guesses, behind 128 tokens each, RTX 3060 / RTX 3050:

| Requests | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 0.8B | 195 / 128 | 378 / 249 | 704 / 472 | 1,237 / 832 |
| 0.8B Q8_0 | 322 / 220 | 618 / 423 | 1,135 / 789 | 1,978 / 1,380 |
| 2B | 85 / 54 | 167 / 107 | 320 / 208 | 584 / 389 |
| 2B Q8_0 | 149 / 98 | 292 / 191 | 554 / 369 | 1,023 / 687 |
| 2B Q4_K_M | 206 / 139 | 399 / 269 | 754 / 512 | 1,331 / 927 |
| 4B | 39 / does not fit | 76 / - | 148 / - | not measured |
| 4B Q8_0 | 69 / 45 | 134 / 87 | 255 / 167 | 464 / does not fit |
| 35B-A3B Q4_K_XL | 76 / 49 | 124 / 76 | 177 / 99 | 220 / 115 |
| Qwen4-35B-A3B Q4_K_XL | 70 / 48 | 116 / 78 | 170 / 108 | 217 / 128 |

A 35B model keeps about a third of eight times one request, the others 77 to 90%. Eight different texts need about 53 different experts per layer in every step, and the processor computes those that are not on the card ([#113](https://github.com/hsice-ki/ferrix/issues/113)). llama.cpp gets 35, 50, 64 and 70 with Qwen3.5-35B-A3B on the RTX 3060 (`llama-batched-bench`, a similar test but not the same).

A prompt of 7,000 tokens that arrives while three answers are running:

| | alone | beside the answers | speed that the answers keep | their longest pause |
|---|---|---|---|---|
| Qwen3.5-35B-A3B, RTX 3060 | 2.6 s | 9.3 s | 71% | 99 ms |
| Qwen3.5-35B-A3B, RTX 3050 | 4.5 s | 15.4 s | 67% | 152 ms |
| Qwen4-35B-A3B, RTX 3060 | 3.2 s | 11.3 s | 83% | 134 ms |
| Qwen4-35B-A3B, RTX 3050 | 4.7 s | 17.3 s | 87% | 195 ms |

With the smaller models the answers keep about 70% and pause for less than 70 ms.

## Two cards

The RTX 3060 alone / with the RTX 3050 beside it, without guesses. Two cards do not guess yet, so with one slot (`--slots 1`) the engine now takes the RTX 3060 alone for the bf16 files, whose answers get more from guesses than from the second card:

| | 0.8B | 2B | 4B | 2B Q4_K_M | 4B Q8_0 |
|---|---|---|---|---|---|
| First token after 64 tokens | 8.4 / 10.5 ms | 16.3 / 20.4 ms | 34.0 / 41.4 ms | 13.3 / 15.5 ms | 24.7 / 28.6 ms |
| First token after 512 tokens | 31.1 / 32.5 ms | 64.2 / 61.4 ms | 149 / 140 ms | 68.1 / 58.4 ms | 142 / 121 ms |
| First token after 4,096 tokens | 222 / 172 ms | 451 / 325 ms | 1,154 / 854 ms | 484 / 351 ms | 1,112 / 825 ms |
| First token after 16,384 tokens | 992 / 680 ms | 1,881 / 1,250 ms | 4,929 / 3,438 ms | 2,020 / 1,407 ms | 4,791 / 3,349 ms |
| Answer, tokens per second | 196 / 220 | 85 / 114 | 38.8 / 55.1 | 206 / 217 | 68.8 / 89.0 |
| 4 requests at once, all together | 703 / 782 | 320 / 419 | 148 / 203 | 751 / 744 | 254 / 313 |

| Models with experts | Answer | 8 requests |
|---|---|---|
| Qwen3.5-35B-A3B | 81 / 86, with guesses 108 to 126 / 140 | 209 / 282 |
| Qwen4-35B-A3B | 73 / 76, with guesses 95 to 106 / 114 | 217 / not measured |

Short prompts start a little later on two cards, and eight requests with the 2B in Q4_K_M get 5% fewer tokens.

## Accuracy

The error is the distance of the logits from the exact result, relative to their size, for the last token of a prompt: the mean over nine prompts of 5 to 1,060 tokens, which [the test suite](TESTING.md#references) uses too. The exact result comes from Hugging Face's code in fp32. For a quantized file it uses the weights of that file, so what the quantization loses is not in the number.

| Model | Ferrix | llama.cpp | Hugging Face in bf16 |
|---|---|---|---|
| 0.8B / 2B / 4B, bf16 | 0.0018 / 0.0016 / 0.0011 | not measured | 0.0147 / 0.0130 / 0.0115 |
| 0.8B / 2B / 4B, Q8_0 | 0.0021 / 0.0016 / 0.0012 | 0.028 / 0.027 / 0.019 | |
| 2B, Q4_K_M | 0.0017 | 0.025 | |
| Qwen3.5-35B-A3B, UD-Q4_K_XL | 0.030 | 0.068 | 0.060 |
| Qwen4-35B-A3B, UD-Q4_K_XL | 0.074 | 0.119 | 0.119 |

Why the models with experts have a larger error: in every layer the model takes the 8 experts with the highest scores out of 256, and the 8th and 9th are often almost equal. The smallest rounding error then swaps them. The other expert is about as good by the model's own scores, but the logits move by a few percent. Hugging Face's exact model does the same when its input is changed by a thousandth: 0.032 to 0.038. If it is made to take the experts that Ferrix took, the two are 0.001 apart, as with the other models.

## How it was measured

- **Machine:** RTX 3060 12 GB and RTX 3050 8 GB, 12 cores of a Xeon E5-2650 v4 with DDR4-2400, PCIe 3.0, driver 580, CUDA 12.9. Your processor and RAM matter for the models with experts only.
- **Ferrix:** one process, a warm-up, then 3 to 5 repeats; most tables hold the mean of two such runs. The tables are from 2026-12-23 (bf16), 2026-12-25 and 26 (quantized files, two cards) and 2026-12-28 (models with experts, several requests); guessed tokens are from 2026-12-29, one run of `ferrix guess-test` for each model and card.
- **llama.cpp:** b13562, unmodified, flash attention on, the same card, the same file or the same weights as a bf16 GGUF. It gets the best of several settings: ubatch 512 to 4,096; for the models with experts also 22 to 36 layers of experts on the processor, 12 threads, and a file that is read into its own memory instead of mapped. The page cache is dropped before each run.
- **To repeat it:** `ferrix bench` and the rules in [TESTING.md](TESTING.md#measure-speed).

The records of every step up to 2026-12-28, with raw rows, are in the history: [docs](https://github.com/hsice-ki/ferrix/tree/36428dd/docs) and [results](https://github.com/hsice-ki/ferrix/tree/36428dd/results) at commit `36428dd`.
