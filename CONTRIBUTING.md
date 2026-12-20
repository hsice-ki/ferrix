# Contributing

Issues and pull requests are welcome.

## Workflow
1. Branch from `main` (collaborators) or fork the repo (everyone else).
2. Open a pull request against `main`. Only the maintainer merges; nobody pushes to `main` directly.
3. CI checks that the project builds. It has no GPU, so it cannot run the tests.
4. Fill in the PR template: GPU, driver, CUDA version, and what you ran.

## Before you open a PR
- Run `eval/suite.sh` on a real GPU and paste the result.
- Speed claims need a baseline build on the same GPU with the same protocol ([docs/MEASUREMENTS.md](docs/MEASUREMENTS.md)). A result counts as better only if it holds at several prompt lengths.
- Output must stay the same: the accuracy stage of the suite must pass.
- CUDA 12.x only (13 drops Pascal). Kernels must pick their settings through the load-time autotune, not per-GPU constants.

## GPU ports
Volta, Turing, Pascal and consumer Blackwell work is tracked in issues #67-#72. If you have one of those GPUs, run the standalone probe or the suite and attach the output to the matching issue.
