# Contributing to Ferrix

Thank you for looking. This page says what helps most, how to set up, the rules a change has to follow, and which tests to run for it.

1. [Ways to help](#ways-to-help)
2. [Run it on your card](#run-it-on-your-card) (ten minutes, no code)
3. [Report a bug](#report-a-bug)
4. [Set up for a code change](#set-up-for-a-code-change)
5. [Rules](#rules)
6. [Which tests to run](#which-tests-to-run)
7. [Claims about speed](#claims-about-speed)
8. [Open a pull request](#open-a-pull-request)

## Ways to help

Ferrix is developed on an RTX 3060 and an RTX 3050. Everything beyond them needs somebody else, so the first row is worth the most.

| You have | What helps |
|---|---|
| Any other NVIDIA card | [Run it on your card](#run-it-on-your-card) and send the output. RTX 40 and A100: does it work, and how fast? RTX 50: [#72](https://github.com/hsice-ki/ferrix/issues/72). RTX 20: [#70](https://github.com/hsice-ki/ferrix/issues/70). V100: [#67](https://github.com/hsice-ki/ferrix/issues/67). GTX 10 and P100: [#71](https://github.com/hsice-ki/ferrix/issues/71) |
| An RTX 30 or 40 card and CUDA knowledge | Kernels: the experts of a prompt or answer ([#115](https://github.com/hsice-ki/ferrix/issues/115), [#135](https://github.com/hsice-ki/ferrix/issues/135)), the DeltaNet scan ([#60](https://github.com/hsice-ki/ferrix/issues/60)), many requests at once ([#113](https://github.com/hsice-ki/ferrix/issues/113)) |
| An RTX 30 or 40 card and Rust knowledge | Guessed tokens with several requests ([#140](https://github.com/hsice-ki/ferrix/issues/140)) or for Qwen3.5 ([#139](https://github.com/hsice-ki/ferrix/issues/139)), saved chats with two cards ([#142](https://github.com/hsice-ki/ferrix/issues/142)) |
| No NVIDIA card | Test models made of random weights ([#49](https://github.com/hsice-ki/ferrix/issues/49)), the build with CUDA 13 ([#96](https://github.com/hsice-ki/ferrix/issues/96)), documentation. A CUDA toolkit is enough to compile and to run what CI runs |
| Little time | [#99](https://github.com/hsice-ki/ferrix/issues/99) is a small clean-up in one file |

Say in the issue that you are working on it. For anything larger than a day, describe your plan there first: many ideas have been tried already, and [docs/FINDINGS.md](docs/FINDINGS.md) lists them with their results.

Not wanted: AMD, Metal or CPU-only support, Python in the engine, and a move to CUDA 13 that drops older cards.

## Run it on your card

You need what [How to run](README.md#how-to-run) lists, and the folder of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) from Hugging Face or any other [supported file](README.md#what-runs). Close other programs that use the card.

```
cargo build --release
F=target/release/ferrix; M=/path/to/Qwen3.5-0.8B

$F                                        # the card, and which kernels were loaded for it
for t in attn-test deltanet-test gemm-test gemv-var gemm-var argmax-test; do echo "== $t"; $F $t; done
$F generate $M --prompt "The capital of France is" -n 32
$F bench $M --label my-card --prompt-tokens 64,512,4096 -n 128 --reps 3
```

Open an issue with the "Report from a card" form and paste all of the output, also when something fails: a failed test on a new card is the reason to ask. If `kernel module` in the first output says `ptx`, there are no kernels built for your generation yet and prompts will be slow. We expect that on RTX 50 cards.

## Report a bug

Use the "Bug" form. What we need most is the exact command, all of its output, and the output of `target/release/ferrix` without arguments. If the text is wrong, run the same command twice and say if both runs give the same text. A result that changes from run to run is often a memory fault of the machine; the [notes on faulty memory](docs/TESTING.md#when-results-change-from-run-to-run) say how to tell.

Security problems: do not open an issue. [Report them privately](https://github.com/hsice-ki/ferrix/security/advisories/new); only you and the maintainer can see the report.

## Set up for a code change

1. Fork the repository and clone your fork. Add this one as `upstream`, because the tests compare with its `main`:

   ```
   git remote add upstream https://github.com/hsice-ki/ferrix && git fetch upstream
   ```

2. Download the Hugging Face folder of Qwen3.5-0.8B (1.8 GB). It is enough for most changes and fits any card with 6 GB.
3. Make the reference results once. This runs the model in Hugging Face's own code, in fp32, over the nine test prompts. It takes a minute and 1.2 GB of disk, and it needs `pip install torch transformers`:

   ```
   python3 eval/dump_reference.py /path/to/Qwen3.5-0.8B eval/ref/08b --ids-file eval/batch_prompts.json
   ```

4. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). It has a map of the source files.

## Rules

**The output**

1. A change that is not meant to alter the output must not alter one bit of it. The test suite compares with `main`.
2. A change that does alter it must not move it away from Hugging Face's fp32 result: neither a larger mean error of the logits nor fewer equal tokens over the nine prompts. Say in the pull request why the bits change.
3. Kernels among which the tuner chooses must all give the same bits. Above all they must add up a row's products in the same order.
4. Residuals, totals and logits stay fp32. Do not round to bf16 in order to look like Hugging Face's bf16 model.

**The design**

5. Nothing in the code is chosen by the name of a card. Offer candidates and let the tuner measure them, or compute the value from what the driver reports.
6. No option for something that the program can find out. A value that is measured gets a flag `--name auto|N` to pin it and a place in the tuning table.
7. What cannot be done is refused with a message that names the reason. No silent fallback to something slower or less exact.
8. Rust and CUDA only in the engine and its build. Python stays in `eval/`.
9. The build keeps working with CUDA 12.x. CUDA 13 cannot build for Pascal and Volta.
10. No new dependency, version bump or change of `Cargo.lock` unless the pull request is about that.

**The pull request**

11. One topic. Keep a clean-up apart from a change of behavior.
12. The smallest change that solves the problem. Follow the style of the file you edit: long lines are normal here, and comments give the reason, not a translation of the code.
13. New logic comes with a test that fails without it. A new kernel is compared with a reference in fp64 or with an older kernel, on odd sizes and with more than one row (see [docs/TESTING.md](docs/TESTING.md#test-a-new-kernel)).
14. Do not commit results (`results/`), references (`eval/ref/`), models, host names or paths of your machine. Numbers belong in the text of the pull request.

## Which tests to run

Run the first row for every change, and the rows that fit yours. `M` is the model, `R` the folder of references from the set-up. The times are from an RTX 3050.

| You changed | Run | Time |
|---|---|---|
| Anything in the code | `cargo test --release` and `cargo clippy --release --all-targets -- -D clippy::correctness -D clippy::suspicious` | 1 min, or 3 to 10 when the kernels are compiled again |
| A kernel, or how the model runs | `cargo test --release -- --include-ignored --test-threads=1`, then `eval/suite.sh --model M --ref R --base upstream/main --speed` | 15 min |
| Requests at once, the server, chat, sampling, tools | the matching script in [`eval/checks`](docs/TESTING.md#check-the-program-from-outside), for example `server.sh` and `batch.sh` | 1 min each |
| Reading of GGUF files, quantized kernels | the same scripts with a GGUF file as the model, and [`verify` before and after](docs/TESTING.md#quantized-files) | 5 min |
| Two cards | `target/release/ferrix pair-test M` | 1 min |
| Models with experts | `target/release/ferrix expert-test M text.txt` with a 35B model | 3 min |
| Documentation | the commands that you wrote down | |

While you work, `eval/suite.sh --quick` skips the comparison with `main` and takes 7 minutes.

You are not expected to own every card and model. Run what you can and write the rest under "Not tested". Before a merge the maintainer runs the tests on both cards with the 0.8B, the 2B, the 4B and a quantized file, and with a 35B model if the change touches it.

[docs/TESTING.md](docs/TESTING.md) explains each test, its output and what to do when it fails.

## Claims about speed

A claim needs numbers of both builds, `main` and yours, from the same card on the same day:

- run them in turn: `main`, yours, `main` (the suite does this with `--speed`),
- at three prompt lengths at least: 64, 1,024 and 4,096 tokens,
- with nothing else on the card, and after the first start, which times the kernels.

A change counts as faster if no length gets slower. If one does, write it down and we decide together. A difference below 1% is noise on most cards.

A change that turned out slower is useful too: tell us in the issue, and we add it to [docs/FINDINGS.md](docs/FINDINGS.md) so that nobody tries it again.

## Open a pull request

1. Branch from the current `main`. Title: what gets better for a user, for example "Prompts of 64 tokens start 10% sooner on two cards".
2. Fill in the template: what and why, your card and driver, the tests you ran with their result, and what you did not test.
3. CI builds the program, compiles the tests, runs clippy and scans for secrets and known holes in dependencies. It has no GPU, so your test results are the only ones until the maintainer runs the tests.
4. The maintainer ([@hsice-ki](https://github.com/hsice-ki)) reviews, runs the tests on the development cards and merges with a squash. Nobody pushes to `main`.
5. If the change alters a command, a number or a rule in the documentation, change that text in the same pull request.

Your contribution is published under the [MIT license](LICENSE) of the project.
