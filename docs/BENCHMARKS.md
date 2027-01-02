# Speed and accuracy

All speeds are tokens per second. "Prompt" is the time until the first token of the answer is there; "answer" is the speed after that.

1. [Where Ferrix is not ahead](#where-ferrix-is-not-ahead)
2. [Models with experts](#models-with-experts)
3. [Quantized files](#quantized-files)
4. [Full bf16 weights](#full-bf16-weights)
5. [Guessed tokens](#guessed-tokens)
6. [Several requests at once](#several-requests-at-once)
7. [Two cards](#two-cards)
8. [Pictures](#pictures)
9. [Accuracy](#accuracy)
10. [How it was measured](#how-it-was-measured)

## Where Ferrix is not ahead

| Case | |
|---|---|
| 4B in bf16, answers without guesses | 0.2 to 0.5% behind llama.cpp; with guesses on both sides Ferrix is ahead |
| Qwen4-35B-A3B in UD-IQ2_XXS on the RTX 3060, which llama.cpp has whole on the card: first prompt of 64 tokens after a start | level |
| New kinds of text with little RAM (Qwen3.5-35B-A3B, 8 GiB for the experts) | level: 41 tokens per second at first; 54 in the first answer after a start, 83 in a text that goes on |
| Several requests, any model but Qwen3.5-35B-A3B | not compared |
| Two cards | not compared |
| Small pictures, models with experts | seen in 94 ms instead of 28 (80 tokens); the answer still starts sooner |
| Answers of the 35B models behind more than 4,096 tokens | not compared |
| Other engines (vLLM, SGLang, TensorRT-LLM) | not compared |

## Models with experts

Files larger than the card, UD-Q4_K_XL if no other type is named. Ferrix / llama.cpp:

| | Prompt of 64 tokens | 512 | 4,096 | Answer |
|---|---|---|---|---|
| Qwen3.5-35B-A3B, RTX 3060 | 360 / 139 | 986 / 550 | 2,964 / 1,256 | 82.9 / 42.9 |
| Qwen3.5-35B-A3B, RTX 3050 | 205 / 65 | 511 / 257 | 1,602 / 622 | 53.9 / 31.6 |
| Qwen4-35B-A3B, RTX 3060 | 259 / 91 | 832 / 404 | 2,313 / 938 | 75.9 / 36.4 |
| Qwen4-35B-A3B, RTX 3050 | 158 / 52 | 439 / 250 | 1,395 / 591 | 49.6 / 27.2 |
| Qwen4-35B-A3B UD-IQ2_XXS, RTX 3060 | 806 / 816 | 1,718 / 1,540 | 2,092 / 1,878 | 91.4 / 72.3 |
| Qwen4-35B-A3B UD-IQ2_XXS, RTX 3050 | 217 / 166 | 793 / 539 | 1,488 / 971 | 63.4 / 34.8 |
| Qwen4-35B-A3B Q8_0, RTX 3060 | 107 / 39 | 378 / 212 | 1,519 / 585 | 38.8 / 23.4 |
| Qwen4-35B-A3B Q8_0, RTX 3050 | 74 / 24 | 197 / 133 | 794 / 379 | 22.5 / 15.0 |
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
| RTX 3060 | 2,343 / 932 | 1,971 | 2,130 / 899 | 1,395 | 992 |
| RTX 3050 | 1,609 / 586 | 1,080 | 1,487 / 537 | 800 | does not fit |

Those of 30,053, 120,054 and 240,053 tokens are the first ones after a start.

The same model with less RAM for the experts, on the RTX 3060 with the file on a Samsung 970 EVO:

| `--expert-ram` | all (18.2 GiB) | 12 | 8 | 4 |
|---|---|---|---|---|
| Answer in a text that goes on | 87 | 85 | 83 | 61 |
| First answer after a start | 78 | 69 | 54 | 35 |
| Prompt of 4,096 tokens in a text that goes on | 2,857 | 2,648 | 2,538 | 1,413 |

## Quantized files

In brackets the difference to llama.cpp with the same file.

Q4_K_M:

| | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 | 4B, RTX 3050 |
|---|---|---|---|---|---|---|
| Prompt of 64 tokens | 9,442 (+17%) | 7,470 (+20%) | 5,122 (+10%) | 3,898 (+4%) | 2,470 (+9%) | 1,808 (+4%) |
| Prompt of 512 tokens | 17,522 (+57%) | 12,300 (+25%) | 8,301 (+7%) | 6,114 (+9%) | 3,430 (+6%) | 2,592 (+9%) |
| Prompt of 4,096 tokens | 18,579 (+38%) | 13,634 (+34%) | 9,351 (+17%) | 6,932 (+20%) | 3,645 (+8%) | 2,712 (+10%) |
| Answer | 402.3 (+24%) | 287.9 (+21%) | 210.5 (+9%) | 141.8 (+6%) | 95.9 (+2%) | 64.7 (+4%) |

Q8_0:

| | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 | 4B, RTX 3050 |
|---|---|---|---|---|---|---|
| Prompt of 64 tokens | 9,818 (+28%) | 7,347 (+27%) | 5,644 (+25%) | 4,174 (+25%) | 2,702 (+24%) | 1,966 (+30%) |
| Prompt of 512 tokens | 18,028 (+31%) | 13,112 (+51%) | 9,098 (+10%) | 6,640 (+12%) | 3,812 (+5%) | 2,818 (+10%) |
| Prompt of 4,096 tokens | 19,334 (+38%) | 14,119 (+37%) | 9,934 (+19%) | 7,370 (+20%) | 3,891 (+8%) | 2,906 (+8%) |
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

The prompt table is from before #165, which gave the kernels for 16-bit weights fewer instructions. Measured back to back from 64 to 16,384 tokens, prompts became 0.7 to 6.5% faster on the RTX 3060 and up to 3.3% faster on the RTX 3050, where the 2B at 512 tokens is 0.3% slower.

Answers:

| Tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 0 | 192.1 (+28.5%) | 125.8 (+17.6%) | 83.5 (+1.6%) | 53.6 (+1.7%) | 38.2 (-0.5%) |
| 4,096 | 186.2 (+28.4%) | 122.3 (+17.3%) | 82.4 (+1.7%) | 52.9 (+1.8%) | 37.6 (-0.5%) |
| 65,536 | 128.8 (+18.2%) | 83.6 (+11.4%) | 68.8 (+1.5%) | 44.1 (+1.5%) | 30.7 (-0.2%) |
| 262,016 | 65.1 (+11.0%) | 41.8 (+6.0%) | 45.3 (+2.5%) | 28.9 (llama.cpp does not fit) | does not fit |

Share of the time that attention takes, prompts / answers in percent:

| Tokens in front | 0.8B, RTX 3060 | 0.8B, RTX 3050 | 2B, RTX 3060 | 2B, RTX 3050 | 4B, RTX 3060 |
|---|---|---|---|---|---|
| 512 | 1.6 / 2.2 | 1.4 / 1.5 | 0.8 / 1.0 | 0.7 / 0.6 | 0.7 / 0.6 |
| 4,096 | 6.2 / 4.9 | 5.4 / 4.0 | 3.2 / 2.4 | 2.8 / 1.8 | 3.1 / 2.2 |
| 16,384 | 17.5 / 12.3 | 16.2 / 12.3 | 9.4 / 6.0 | 8.9 / 5.8 | 10.4 / 6.8 |
| 65,536 | 44.4 / 31.2 | 42.3 / 32.5 | 28.0 / 17.2 | 26.9 / 17.5 | 31.1 / 20.4 |
| 262,016 | 75.0 / 62.9 | 73.7 / 65.0 | 60.6 / 43.8 | 58.9 / 44.9 | does not fit |

For prompts the attention kernel runs at the same rate from 32,768 tokens on (26 TFLOP/s on the RTX 3050, 31 to 35 on the RTX 3060), so its time grows in a straight line with the length. Its blocks fill the card at the chosen call sizes, so splitting the keys over more of them is not needed.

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
| 0.8B Q4_K_M | 399 / 283 | 752 / 536 | 1,358 / 977 | 2,215 / 1,627 |
| 2B | 85 / 54 | 167 / 107 | 320 / 208 | 584 / 389 |
| 2B Q8_0 | 149 / 98 | 292 / 191 | 554 / 369 | 1,023 / 687 |
| 2B Q4_K_M | 206 / 139 | 399 / 269 | 754 / 512 | 1,331 / 927 |
| 4B | 39 / does not fit | 76 / - | 148 / - | not measured |
| 4B Q8_0 | 69 / 45 | 134 / 87 | 255 / 167 | 464 / does not fit |
| 4B Q4_K_M | 96 / 65 | 185 / 125 | 346 / 235 | 605 / 410 |
| 35B-A3B Q4_K_XL | 76 / 49 | 124 / 76 | 177 / 99 | 220 / 115 |
| Qwen4-35B-A3B Q4_K_XL | 70 / 48 | 116 / 78 | 170 / 108 | 217 / 128 |

A 35B model keeps about a third of eight times one request, the others 69 to 90%. Behind 1,024 tokens each the 0.8B in Q4_K_M keeps 65 and 66% ([#162](https://github.com/hsice-ki/ferrix/issues/162)). Eight different texts need about 53 different experts per layer in every step, and the processor computes those that are not on the card ([#113](https://github.com/hsice-ki/ferrix/issues/113)). llama.cpp gets 35, 50, 64 and 70 with Qwen3.5-35B-A3B on the RTX 3060 (`llama-batched-bench`, a similar test but not the same).

A prompt of 7,000 tokens that arrives while three answers are running:

| | alone | beside the answers | speed that the answers keep | their longest pause |
|---|---|---|---|---|
| Qwen3.5-35B-A3B, RTX 3060 | 2.6 s | 9.3 s | 71% | 99 ms |
| Qwen3.5-35B-A3B, RTX 3050 | 4.5 s | 15.4 s | 67% | 152 ms |
| Qwen4-35B-A3B, RTX 3060 | 3.2 s | 11.3 s | 83% | 134 ms |
| Qwen4-35B-A3B, RTX 3050 | 4.7 s | 17.3 s | 87% | 195 ms |

With the smaller models the answers keep about 70% and pause for less than 70 ms.

## Two cards

The RTX 3060 alone / with the RTX 3050 beside it. The 0.8B and both files of the 2B are read in turns, the 4B by layers ([how](ARCHITECTURE.md#two-cards)):

| | 0.8B | 2B | 4B | 2B Q4_K_M | 4B Q8_0 |
|---|---|---|---|---|---|
| First token after 64 tokens | 8.5 / 8.5 ms | 16.3 / 16.3 ms | 34.4 / 41.7 ms | 13.3 / 13.3 ms | 24.7 / 28.4 ms |
| First token after 512 tokens | 31.3 / 24.6 ms | 64.2 / 46.4 ms | 151 / 138 ms | 68.9 / 47.8 ms | 143 / 120 ms |
| First token after 4,096 tokens | 222 / 141 ms | 450 / 275 ms | 1,166 / 818 ms | 485 / 300 ms | 1,114 / 819 ms |
| First token after 16,384 tokens | 999 / 612 ms | 1,886 / 1,119 ms | 5,030 / 3,276 ms | 2,031 / 1,261 ms | 4,803 / 3,286 ms |
| Second token after the first, at 512 tokens | 5 / 12 ms | 12 / 16 ms | 26 / 31 ms | 5 / 12 ms | 15 / 24 ms |
| Answer, tokens per second | 196 / 220 | 85 / 114 | 38.7 / 55.1 | 207 / 218 | 69.0 / 89.2 |
| Answer with guesses | 336 / 350 | 161 / 200 | 81.5 / 110 | - | - |
| 4 requests at once, all together | 700 / 778 | 318 / 418 | no room | 748 / 744 | 254 / 313 |

The 2B in Q4_K_M and the 4B in Q8_0 are files without the layer that guesses. The 4B in bf16 has room for three slots of 16,640 tokens; two requests at once get 76 / 107 tokens per second.

| Models with experts | Answer | Answer with guesses | Prompt of 512 tokens | Prompt of 4,096 tokens | 8 requests |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | 86 / 96 | 126 / 142 | 1,290 to 1,430 / 1,760 to 2,030 | 2,940 to 3,110 / the same | 220 / 301 |
| Qwen4-35B-A3B | 76 / 82 | 106 / 116 | 1,110 to 1,250 / 1,440 to 1,690 | 2,390 to 2,510 / the same | 217 / 247 |

Tokens per second. The second card holds 98 and 90 more of the 256 experts of each layer.

What two cards do not help with:

- Prompts of 64 tokens; those of the 4B start 4 to 7 ms later.
- The second token after a long prompt that was split by layers: 102 ms after 16,384 tokens with the 4B, 28 on one card.
- Eight requests with the 2B in Q4_K_M: 1,255 instead of 1,321 tokens per second.
- Guesses: up to two of a hundred fewer are right (0.8B 68%, on one card 70%). Two cards read a prompt in turns, and the layer that guesses sees the last call only.

With more than eight requests and room for the model on both, each card gets a copy: 16 clients of the 0.8B get 1,559 instead of 1,200 tokens per second.

## Pictures

Milliseconds from the decoded picture to the rows that the model reads, for pictures of 256 x 320, 704 x 1,024 and 1,312 x 1,888 pixels:

| | 80 tokens | 704 tokens | 2,419 tokens |
|---|---|---|---|
| 0.8B, RTX 3050 | 8 | 73 | 381 |
| 2B, RTX 3060 | 16 | 152 | 749 |
| 4B, RTX 3060 | 16 | 151 | 758 |
| Qwen4-35B-A3B Q4_K_XL, RTX 3060 | 98 | 211 | 969 |
| Qwen3.5-35B-A3B Q4_K_XL, RTX 3060 | 94 | 216 | 1,151 |
| the same in llama.cpp | 28 | 238 | 1,283 |
| Until the first token of the answer, Ferrix / llama.cpp | 449 / 1,437 | 1,103 / 2,529 | 2,564 / 5,728 |

The last two rows are Qwen3.5-35B-A3B on the RTX 3060; the last one is from before Ferrix saw small pictures 0.14 to 0.2 s sooner. The first large picture after a start takes 0.7 s longer. A model whose experts fill the card brings its picture part anew for each picture (0.9 GB), so small ones are seen later than in llama.cpp, which keeps that part on the card and has fewer experts there.

Error against Hugging Face's code in fp32, which bf16 brings there in brackets:

| | rows of the picture | logits behind the prompt | equal tokens of the answers |
|---|---|---|---|
| 0.8B | 0.006 to 0.033 (0.036 to 0.16) | 0.0025 to 0.0046 (0.024 to 0.029) | 96 of 96 |
| 2B | 0.013 to 0.10 (0.12 to 0.28) | 0.0066 to 0.011 (0.028 to 0.035) | 96 of 96 |

## Accuracy

The error is the distance of the logits from the exact result, relative to their size, for the last token of a prompt: the mean over nine prompts of 5 to 1,060 tokens, which [the test suite](TESTING.md#references) uses too. The exact result comes from Hugging Face's code in fp32. For a quantized file it uses the weights of that file, so what the quantization loses is not in the number.

| Model | Ferrix | llama.cpp | Hugging Face in bf16 |
|---|---|---|---|
| 0.8B / 2B / 4B, bf16 | 0.0018 / 0.0016 / 0.0011 | not measured | 0.0147 / 0.0130 / 0.0115 |
| 0.8B / 2B / 4B, Q8_0 | 0.0021 / 0.0016 / 0.0012 | 0.028 / 0.027 / 0.019 | |
| 0.8B / 2B / 4B, bf16 folder with `--quantize q8_0`, against the weights of the Q8_0 file | 0.0020 / 0.0016 / 0.0011 | | |
| 0.8B / 2B / 4B, Q4_K_M | 0.0017 / 0.0017 / 0.0012 | 0.026 / 0.025 / 0.018 | |
| Qwen3.5-35B-A3B, UD-Q4_K_XL | 0.030 | 0.068 | 0.060 |
| Qwen4-35B-A3B, UD-Q4_K_XL | 0.074 | 0.119 | 0.119 |
| Qwen4-35B-A3B, UD-IQ2_XXS (five of the prompts) | 0.051 | not measured | 0.095 |
| Qwen4-35B-A3B, Q8_0 (three of the prompts) | 0.056 | not measured | 0.120 |

Why the models with experts have a larger error: in every layer the model takes the 8 experts with the highest scores out of 256, and the 8th and 9th are often almost equal. The smallest rounding error then swaps them. The other expert is about as good by the model's own scores, but the logits move by a few percent. Hugging Face's exact model does the same when its input is changed by a thousandth: 0.032 to 0.038. If it is made to take the experts that Ferrix took, the two are 0.001 apart, as with the other models.

## How it was measured

- **Machine:** RTX 3060 12 GB and RTX 3050 8 GB, 12 cores of a Xeon E5-2650 v4 with DDR4-2400, PCIe 3.0, driver 580, CUDA 12.9. Your processor and RAM matter for the models with experts only.
- **Ferrix:** one process, a warm-up, then 3 to 5 repeats; most tables hold the mean of two such runs. The tables are from 2026-12-23 (bf16), 2026-12-31 (prompts of quantized files), 2026-12-25 and 26 (their answers) and 2026-12-28 (models with experts, several requests; the prompts of the two Q4_K_XL files and of two cards with experts from 2027-01-01, one run each); two cards and guessed tokens are from 2026-12-29, one run of `ferrix guess-test` for each model and card. From 2026-12-30 and 31, one run each: answers of the 0.8B and the 4B in Q4_K_M, Qwen4 in UD-IQ2_XXS and in Q8_0, pictures of the 35B models, and answers on two cards of the 35B models and with guesses.
- **llama.cpp:** b13562, unmodified, flash attention on, the same card, the same file or the same weights as a bf16 GGUF. It gets the best of several settings: ubatch 512 to 4,096; for the models with experts also 0 to 38 layers of experts on the processor, 12 threads, and for Qwen3.5-35B-A3B a file that is read into its own memory instead of mapped. The page cache is dropped before each run.
- **To repeat it:** `ferrix bench` and the rules in [TESTING.md](TESTING.md#measure-speed).

The records of every step up to 2026-12-28, with raw rows, are in the history: [docs](https://github.com/hsice-ki/ferrix/tree/36428dd/docs) and [results](https://github.com/hsice-ki/ferrix/tree/36428dd/results) at commit `36428dd`.
