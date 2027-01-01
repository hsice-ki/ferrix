# Testing

How each test works, what its output means, and what to do when it fails. Which tests a change needs is in [CONTRIBUTING.md](../CONTRIBUTING.md#which-tests-to-run).

In the commands, `F` is `target/release/ferrix`, `M` a model and `R` the folder of references.

## The parts

| Test | Needs a card | What it proves |
|---|---|---|
| `cargo test --release` | no | templates, tokenizer, file formats, scheduling, planning of calls and layouts |
| `cargo test --release -- --include-ignored --test-threads=1` | yes | the same and a few kernels |
| `$F attn-test`, `deltanet-test`, `gemm-test`, `gemv-var`, `gemm-var`, `argmax-test` | yes | each kernel against fp64 or against an older kernel, on random data |
| `$F chunk-test M` | yes | a prompt gives the same bits however it is cut into calls |
| `$F batch-test M`, `cache-test M` | yes | a request gets the same bits alone, among others and from a saved state; speed of several requests |
| `$F guess-test M --slots 8` | yes, and a model whose file has the layer that guesses | answers have the same bits with guessed tokens as without, one by one and up to eight at once; how much faster they are |
| `$F pair-test M` | two cards | two cards give the bits of one; a flipped bit on the way is found; a card that stops ends with an error |
| `$F expert-test M text.txt` | yes, and a 35B model | the bits do not depend on where an expert runs; a changed bit in RAM is found and repaired |
| `$F sample-test M` | yes | sampling against fp64 |
| `eval/suite.sh` | yes | the whole engine against `main` and against Hugging Face |
| `eval/checks/*.sh` | yes | the program from outside: terminal, files, server, many clients |

A kernel test prints `FAIL` or `MISMATCH` and ends with an error when something is wrong. `text.txt` for `expert-test` is any text of 16,384 tokens or more.

## The suite

```
eval/suite.sh --model M --ref R [--base upstream/main] [--gpu N] [--speed] [--quick] [--allow-change]
```

It builds your tree and the base, and runs these stages. Each prints `PASS` or `FAIL`, all of it lands in `target/suite-out/summary.txt`, and the script succeeds only if every stage passes. It needs `git`, `cargo`, `python3`, `flock` and `nvidia-smi`.

| Stage | Fails when |
|---|---|
| build | either tree does not compile |
| self-tests | a kernel test fails |
| tune tables, K order | the tuner writes no table, or picks tiles that add up a row in different orders |
| determinism | ten fresh processes give more than one result |
| output against the base | any bit of the logits or any token differs on one of nine prompts. With `--allow-change` this is only reported |
| accuracy | fewer tokens agree with Hugging Face's fp32 model than on the base, or the mean error of the logits is over 3% larger |
| accuracy, teacher-forced | the next-token distribution over 32 positions moves away from fp32: mean KL over 3% larger, or fewer equal top tokens |
| speed (`--speed`) | a prompt of 64, 1,024 or 4,096 tokens or the decode behind it is over 3% slower than the mean of two base runs around it |

If your change alters the output on purpose, run with `--allow-change` and then read the accuracy stage yourself: that option also turns its limits off. The two lines to put into the pull request start with `RESULT greedy_bf16_base` and `FORCED`.

Each build uses the tuning table that it times for itself, as a user's start does. To run both on the table of the base, so that only the code differs, add `--table base`.

### References

`eval/dump_reference.py` runs Hugging Face's own code in fp32 and in bf16 and writes the logits, the hidden state after every layer and 32 greedy tokens for each prompt. The nine prompts, 5 to 1,060 tokens long, are in `eval/batch_prompts.json`.

`eval/dump_pictures.py` does the same for pictures (it needs `pillow` and `torchvision` too), and `ferrix picture-test M folder` compares the patches, the rows of the picture part and the logits.

- fp32 is what we compare with. bf16 is there to show how much Hugging Face's own rounding changes.
- References from two different cards differ by about one millionth in fp32 and by about 1% in bf16. So compare two builds with the same folder, and do not copy error numbers from one folder to another.
- The 4B does not fit a 12 GB card in fp32. `FERRIX_REF_FP32_DEVICE=cpu` runs that part on the CPU.

One prompt, with the error of every layer: `$F verify M R/p3 --label x`. The first layer whose `ours_vs_fp32_rel_l2` jumps is where to look.

## Quantized files

The references above belong to the unquantized model, so the error of a quantized file contains what the quantization loses. It is still good for a comparison: run `verify` with the build of `main` and with yours and compare the `logits:` lines. They must be equal, or yours must not be larger over the nine prompts.

```
for p in fr p1 p2 p3 p4 med p5 p6 long; do $F verify Qwen3.5-2B-Q4_K_M.gguf R/$p --label q4-$p | grep -E '^(logits|greedy ours)'; done
```

Here `R` is made from the 2B folder. A Q4_K_M file has other kernels for several requests; `--slots 2` checks those.

## Check the program from outside

The scripts in `eval/checks` start the built program and talk to it. They take their settings from the environment:

```
mkdir -p /tmp/ferrix-checks
export F=$PWD/target/release/ferrix M08=/path/to/Qwen3.5-0.8B PY=python3 OUT_DIR=/tmp/ferrix-checks
bash eval/checks/server.sh
```

| Script | What it does |
|---|---|
| `chat.sh` | chat templates against Hugging Face, a conversation, a file of requests |
| `chat_cache.sh` | a second turn reads only the new text and gives the same answer |
| `chats.sh` | the same after a restart of the server; a damaged file is noticed |
| `copies.sh` | two cards: 16 clients at once get the replies of one card, faster |
| `sampling.sh` | the kept tokens against Hugging Face's filters |
| `pictures.sh` | colours of drawn pictures, several at once, the next turn, all three APIs, what is refused |
| `api.sh` | JSON, forced calls, log probabilities, `n`, the other two APIs, keys, priorities, metrics |
| `server.sh` | the API: streaming, stop strings, bad requests, clients that leave, speed |
| `tools.sh` | tool calls, streamed and as history |
| `batch.sh` | 1 to 8 requests at once: same bits as alone, and the total speed |
| `storm.sh` | 32 clients on 8 slots with long prompts in between: same answers, and how long the others wait |
| `diagnostics.sh` | `bench`, `census` and `verify` themselves; needs `nsys` |

A script fails with a line `FEATURE FAIL ...`. `PY` is a Python with `torch` and `transformers`. For a GGUF file, set `M08` to the file, `HF_DIR` to the Hugging Face folder of the same model, and run only the scripts that have a line `# models:`.

## Where the card sits idle

```
eval/timeline.sh $F M label
```

It runs a prompt of 4,096 tokens and 32 answer tokens under `nsys`, and prints for each how much of the time is kernels, copies and nothing, which kernels take most of it, and between which two kernels the time without one lies. Run it once per batch of changes, on each card, and compare with the run before the changes. `nsys` itself costs the host time at every step of an answer, so read the line "without nsys" first: it says how much time is really outside the kernels.

## Test a new kernel

1. Compare it with a reference in fp64 on the CPU, or bit for bit with the kernel that it replaces. `src/selftest.rs` has a test for each family to start from.
2. Use odd sizes: one row, a number of rows that is no multiple of the tile, the smallest matrix (32 columns), a start position that is not zero, two calls in a row with a state between them.
3. Use more than one row or request, also if you changed it for one. A kernel can be right for one row and write the second over the first.
4. Run it on the model. Random data does not show an overflow in fp16.
5. If it is one of several candidates for the tuner, `gemm-var` or `gemv-var` must see it, so that its bits are compared with the others.
6. `$F kernel-info` prints registers, spilled registers, shared memory and how many blocks fit on an SM. Look at it first when a kernel is slower than you expected.

## Measure speed

```
$F bench M --label before --prompt-tokens 64,1024,4096 -n 128 --reps 5
```

It loads the model once, warms up, times the repeats, and then profiles one extra run. The line for each length has the prompt's speed (from the start until the first token is there) and the speed of the answer. The row in `results/bench.jsonl` has more: times per kernel, the tiles that ran, bytes per token, memory. Rows with the same label replace each other. `results/` is ignored by git.

- **Order.** `main`, yours, `main` again. If the two runs of `main` are further apart than your gain, you have not measured a gain.
- **Heat and power.** Cards slow down when they get hot, and up to 1% from one hour to the next. Runs back to back are comparable; a number from yesterday is not.
- **The first start** times the kernels and writes a table to `~/.cache/ferrix/tune`. Later starts use it. Two builds with different tables may run different tiles; `FERRIX_TUNE_FILE=<table>` gives both the same.
- **Profilers change the timing**, so under Nsight always replay a table with `FERRIX_TUNE_FILE`. `$F census M --phase prefill|decode` runs one phase inside the profiler's range.
- **Warnings.** `sanity_warnings` in a row must be empty. It reports uncommitted changes and results that are too good to be true, such as more bytes per second than the memory can deliver.
- **llama.cpp.** Use the same file, flash attention, and the best of ubatch 512 and 2,048. The first sample of `llama-bench` is slow, so take medians. For a file larger than the card, also try `-ncmoe` with a few values, and drop the file from the page cache before each run (`dd if=<file> iflag=nocache count=0`): with old pages in the wrong place llama.cpp ran at half its speed here.

Settings for comparisons only, not for users: `FERRIX_GEMM=tc64` (one fixed tile), `FERRIX_GEMM=fp32`, `FERRIX_ATTN=simple`, `FERRIX_DELTANET=seq` (the paths for cards without tensor cores), `FERRIX_GRAPH=off` (launch every kernel of a token), `FERRIX_DRAFT=0` (no guessed tokens; `bench` runs without them anyway, because every guess would be right in its text), `FERRIX_PAR` (a fixed layout for two cards, see `src/multi.rs`).

## When results change from run to run

Ferrix gives the same bits every time on the same card. If it does not:

1. Look at the tuning table. Did both runs replay the same one?
2. Run `eval/suite.sh --quick`. Its determinism stage starts ten processes.
3. Suspect the memory of the machine. On one of ours, faulty RAM flipped the same bit about once in 1.6 GB copied to the card. The signs: one run in several differs, the wrong value differs from the right one in a single bit, and a second read is right. `memtest86+` or another machine settles it.

A result that changed once is not "noise". Find out which of the three it was before you go on.
