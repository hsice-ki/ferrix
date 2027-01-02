# Findings

What we tried and what it taught us, so that nobody has to learn it twice. Search here before you start on a kernel or a measurement. The numbers (F1 to F84) are fixed, because code and issues cite them; new entries go to the end of their section with the next number.

Unless a card is named, numbers are from the RTX 3060 with the 0.8B. The long version of every entry, with tables, is in the history: [docs at `36428dd`](https://github.com/hsice-ki/ferrix/tree/36428dd/docs).

1. [Tried and dropped](#tried-and-dropped)
2. [Kernels for prompts](#kernels-for-prompts)
3. [Kernels for answers](#kernels-for-answers)
4. [The tuner](#the-tuner)
5. [Accuracy and equal bits](#accuracy-and-equal-bits)
6. [Models with experts](#models-with-experts)
7. [Two cards](#two-cards)
8. [Measuring](#measuring)
9. [The machine](#the-machine)

## Tried and dropped

| | Idea | Result |
|---|---|---|
| F15 | Larger tiles for every matrix | 128x128 and larger lose on narrow matrices: too few blocks for the SMs. The best tile depends on the shape |
| F20 | Vector loads in the DeltaNet scan | 5% instead of the hoped-for half; the limit was the number of blocks per SM (F18) |
| F24 | Thinner column slices in the scan, for a balance over the SMs | 6 to 50% slower: every block repeats the same loads and barriers |
| F26 | Split K for the narrow multiplications | 0 to 1% on a whole prompt, and the bits then depend on the tile |
| F33 | Two buffers in the scan, for half the barriers | 57% slower: 8 KB more shared memory, so 2 blocks per SM instead of 3 |
| F34 | A scan with 256 threads and smaller register tiles | 28 to 36% slower: twice the reads of shared memory for each operation |
| F35 | Attention heads that share K and V in one block | no gain at 512 tokens, slower on short prompts |
| F67 | One launch for the three of a hyper-connection (Qwen4, #135) | nothing: 1.65 instead of 1.62 ms for the 81 of a token in a CUDA graph, on both cards. With 8 rows 3.30 instead of 3.29 ms |
| F100 | The scan's output products (`q S`, `Aq v`) in a kernel of their own, so the chain has 8 tiles instead of 14 | about 2% slower prompts at every length: at 512 tokens the chain fell from 4.29 to 2.86 ms, but the new kernel took 2.09 ms, and it needs the state of every 64 tokens saved (32 MB) |
| #118 | Guessing the next experts and reading them early (35B model) | 5% faster while the card fills up, 4 to 5% slower ever after |

## Kernels for prompts

- **F8.** The tensor-core kernels are empty in builds for cards below sm_80. An empty kernel writes nothing and reports nothing, so `tc_capable` must keep it from being started.
- **F11.** A limit from operation counts is not a forecast. The first DeltaNet scan took 69 us per chunk where the count said 9, because loads, barriers and multiplications waited for each other. Loading the parts that do not depend on the state ahead of time halved it.
- **F12.** What a prompt kernel brings depends on the length: flash attention gave 2% at 128 tokens and 19% at 1,024. Measure several lengths before you rank ideas.
- **F18.** The number of blocks that fit on an SM decides. 64 blocks at 2 per SM leave 8 for a second round, which doubles the time; at 33 KB instead of 43 KB of shared memory all fit. `ferrix kernel-info` shows it.
- **F19.** Long chains of dependent operations cap a kernel far below its operation count. The triangular solve became 1.9 times faster by working on 16 independent chains.
- **F23.** 64 blocks on 28 SMs leave the busiest SM 20% more work than the average (Nsight). F24 is the attempt to fix it.
- **F25.** Narrow matrices are limited by the L2 cache, wide ones reach 88% of what the tensor cores can do.
- **F37.** Deep in a prompt, attention decides the speed, since every token scores every earlier one. Keeping Q in registers halved the shared memory and gave 20 to 25% with the same bits.
- **F38.** Attention in fp16 with fp32 totals is twice as fast as in bf16, and more exact, because a sum of only 16 products is made in fp16. V is stored divided by 16; divided by 256 it lost faint keys.
- **F43.** On a card with an SM for every block, only the time of a single block counts. A layout should have as many blocks as the card has SMs, and no more.
- **F47.** Unpack quantized weights between the tensor instructions, not after them: 2 to 4% on whole prompts. Tiles of 64 rows lose with it.
- **F49.** A Q8_0 byte becomes fp16 fastest inside the number 1024 + byte, with one paired subtraction and one paired multiplication.
- **F55.** A fully unrolled kernel can be too long for the instruction caches: 170 KB of code ran at less than half speed, and no memory counter showed why. Look at the size with `cuobjdump -sass`.
- **F61.** A kernel that is right for one row can be wrong for two: four partial sums of the second token overwrote those of the first, and every test with one token passed.
- **F92.** A new case can slow the old ones down, and only the machine code shows whether it does. For matrices of new widths the kernels that read prompts asked at every load how wide the last group of columns is. ptxas made two copies of the loads for it (94 instead of 68), and the 2B in Q4_K_M, whose widths are old, read prompts of 64 tokens 6% slower. Five other ways to write that index each repaired some tiles and made others 2 to 7% slower, with the same number of instructions. Both cases in one kernel, asked once at its start, were the slowest. So the new widths have kernels of their own. Time the old files too when a kernel learns something new.
- **F93.** Count the instructions in the loop of a kernel before you give it a new shape. Prompts of the 0.8B in Q4_K_M were read up to 4% slower than from unpacked 16-bit weights, and two guesses about why were wrong: tiles with half the warps gained 1%, and unpacking in several small parts instead of one between the tensor instructions lost 2 to 14%. `cuobjdump -sass` showed the reason. The scales of 64 weights were taken apart four times, each weight took four instructions to become a float where two are enough, the addresses of rows that never change were computed for every tile, and in the larger tiles for gate and up half of the threads unpacked everything while the others waited. Without that the loops have 40 to 66% fewer instructions and give the same bits, and prompts of all Q4_K_M and Q8_0 files are read 1 to 9% faster than before.
- **F94.** Fewer instructions can still be slower. Keeping the address of a row in a register pair took the largest tile kernel for 16-bit weights from 246 to 255 registers, and the RTX 3050 read prompts of 512 and 1,024 tokens 1.4 to 2% slower while the RTX 3060 got faster. A 32-bit offset in place of the pointer (250 registers) gave that back. Read the register count beside the instruction count, and time both cards.
- **F95.** A kernel on a stream of copies holds up the copies behind it. Each load of experts for a prompt was summed on the card by kernels on the stream that copied it. A kernel waits until the other kernels leave room, here 3 to 4 ms per load, and the next copies waited with it: 48 experts asked for 25 ms ahead were not all there, and the engine asked for fewer the next time. The sums have a stream of their own now (#167). A trace shows it: look at the gaps between copies, not at their rate.
- **F96.** How much the processor should take of the work that a card waits for depends on the link. The CPU team computes experts of a prompt that would otherwise be copied, at most so many rows of a layer. With 768 in place of 256, later prompts of 4,096 tokens got 7 to 11% faster on the RTX 3050, which has 8 lanes of PCIe 3.0 (5.6 GB/s at most), and up to 8% slower on the RTX 3060 with 16: the team reads the same RAM as the copies. The cap follows the copy time that the load measures. Test a number like this on every kind of card before it goes in. With experts on the SSD the higher cap cost 0.5 to 1% of a first prompt on the RTX 3050, so there the lower one holds.
- **F97.** A change to a kernel that two models share has to be timed on both. In the widest tile for 16-bit weights, 32-bit offsets for the rows in place of pointers took 6 registers away and made the 2B 0.3% faster at 512 tokens on the RTX 3050. The 0.8B runs the same tile and got 0.1 to 0.4% slower on that card at most lengths, which two runs of each build showed. Taken back.
- **F101.** The DeltaNet scan is held back the same way at every length. Nsight Compute on `dn_scan`, calls of 256 to 2,048 tokens: 43 to 45 us for each 64 tokens on the RTX 3060 and 54 to 56 us on the RTX 3050 (Nsight's clock, F22). Of warp time, 13 to 16% waits for shared memory, 12 to 13% for the result of earlier arithmetic and 6 to 8% at barriers. The busiest SM is active 17% longer than the average on the RTX 3060 and 36% longer on the RTX 3050. A thread holds 155 registers, so an SM holds 3 blocks of 128 threads and would hold 1 of 256: sharing a block's sums among more threads is out (#59).

## Kernels for answers

- **F28.** Each multiplication of a decode step had 6.5 us of fixed cost. Keeping x in registers and issuing all loads before the first use saved 6% per token.
- **F29.** The gaps between the kernels of a step are 5% of its time. The CUDA graph removed them.
- **F45.** Indexing an array in a struct parameter (`d.n[i]`) puts the struct into slow local memory. Choose the field with `?:`.
- **F46.** A load after a store waits for it. All loads first, then all stores: 2.3 us instead of 4.0.
- **F48.** The DeltaNet state need not be written back for every token. Writing it on every fourth and keeping the small updates in between saves 17 to 36% of that kernel with the same bits.
- **F68.** A guessed token must be cheap to pay. Choosing it from the whole vocabulary took the 0.8B a third of a step, and its answers got 45% faster. From the first 32,768 tokens, the frequent ones, fewer guesses are right (76 instead of 85%), and answers get 73% faster.
- **F69.** Work that only some steps need must cost the others nothing. The state kernels for guesses took 3.5% of a step with eight rows and no guess: they always kept the old values, in an array with an index that changes, which lies in slow local memory. Now those values are in registers, and a row alone takes the short way.
- **F91.** Look at the stack of a kernel. Local memory is slow, and ptxas puts values there without a word when a block has too few registers; `cuobjdump --dump-resource-usage` shows it as `STACK`. The kernel for matrices of 9,216 columns kept all of its input in registers and had 144 bytes per thread there. It now reads two thirds of the input anew for every 16 rows: 118 instead of 144 us, and answers of the 4B in Q4_K_M are 4% faster. It is not always the limit: the kernel for the DeltaNet of several requests lost its stack and a third of its registers the same way and ran no faster.

## The tuner

- **F16.** All plain tiles give the same bits, because each output adds its products in the same order. Split-K tiles do not, so they are not allowed.
- **F31.** Under Nsight the tuner picks other kernels than in a normal run. Replay a table with `FERRIX_TUNE_FILE`.
- **F32.** Two builds that tune themselves may pick different tiles, so give both one table for a comparison.
- **F39.** The length of the calls could change a prompt's output through the last call: under 16 tokens other kernels run. No prompt ends in a call of fewer than 64 tokens any more.
- **F42.** A probe of 2,048 tokens punished the call lengths that do not divide it, by 3%. Single calls of every length are timed now, and each prompt gets its own best cut.
- **F44.** A short probe never meets the power limit. In a long prompt the card lowers its clock by what the work draws, so the sizes that keep it busiest lose most. The last candidates are timed for 0.2 s each on real keys and values; zeros draw less.

## Accuracy and equal bits

- **F7, F14.** One prompt proves nothing. Correct variants of a kernel moved the error of one prompt from 0.99 to 1.69 times the reference and back. Use the mean over nine prompts.
- **F10.** Equal greedy text is no measure either: Hugging Face's own fp32 and bf16 models part after 5 tokens where two tokens are close. The suite feeds fixed tokens and compares the distributions.
- **F13.** Reading prompts in chunks of 64, as Hugging Face does, lowered the error against the token-by-token formula.
- **F40.** Judge a rounding next to the others around it. fp16 sums looked too coarse alone; with fp16 instead of bf16 inputs and results the whole multiplication became three times more exact.
- **F41.** Rounding where torch's bf16 model rounds only adds error. Without it the mean error fell from 0.0100 to 0.0016 (2B).
- **F53.** Compare tables that may hold NaN as integers. As floats, no copy of a NaN is equal to the original.
- **F59.** The reference needs a test of its own. Our first unpacking of IQ4_NL had 85% of the values wrong, and nothing in the result said so.
- **F76.** What is kept for later must come from the kernels that would write it later. Other kernels read a prompt of under 16 tokens, so its K and V have other bits. A longer prompt that began like it, in the same slot, kept them and copied only the rest from another slot. The words were the same and the logits were not. Our test for shared starts had no short prompt in it, and found this only when a test ran with three slots instead of four.
- **F85.** Columns of a quantized matrix can only move in whole blocks. Files store the heads of the DeltaNet layers in another order than Hugging Face, and Ferrix put the columns of their output matrix back. A block has 256 columns, which are two heads in the 4B and in Qwen4. Now the values in front of the matrix take the order of the file. That costs nothing: the norm in front of it writes them anyway.
- **F102.** A file can hold a value in another form, and the way back is not exact. A GGUF file stores `-exp(A_log)` of each DeltaNet layer. On the 0.8B `ln` of it misses the original in 39 of 288 values, by up to 466 fp32 steps, where `A_log` is near zero. A bf16 folder rounded to Q8_0 therefore has the 187 matrices of the Q8_0 file byte for byte and still other logit bits; with `A_log` taken from the file it has the same bits. Compare the tensors first, then hand one over at a time.

## Models with experts

- **F52.** Near ties between experts make most of the logit error. The 8th and 9th expert are often almost equal, and the smallest rounding swaps them. To compare the arithmetic, make the reference take the same experts: then the error is 0.001. [More](BENCHMARKS.md#accuracy)
- **F54.** Check on which cores the threads run. A failed system call was taken for "no error", and all threads ran on the wrong socket at half speed.
- **F57.** 8-bit integer products on tensor cores are exact, so card and processor can give the same bits. The order of fp16 products inside a tensor core is not documented.
- **F58.** Counters, not arguments, say whether RAM is the limit. The processor team was thought to be limited by RAM and used half of it. Integer arithmetic then made it 1.4 times faster.
- **F60.** Free RAM may be in the wrong place. Pages of the model file pushed experts into swap and onto the other socket, and an expert took 164 us instead of 66.
- **F62.** A copy that nobody waits for can still be in the way. Work with a deadline needs a stream of its own.
- **F63.** More experts on the card brought nothing until the copies were counted. A prompt copied experts for single tokens: 150 us, where the processor needs 66.
- **F64.** Memory of the card can change owners while the engine runs: 80 MiB in 3 to 4 ms, and it is read as fast as any other.
- **F65.** A long prompt does not need short calls to let answers through. Stopping a long call between two layers keeps its speed. Page-locked memory is slow to get (9 to 14 ms for 16 MiB), so get it in small pieces.
- **F66.** With two cards, the experts of a prompt must be on the card that reads it. The second and third prompt after a start show this, the first does not. (Since F77 the second card computes them itself.)
- **F70.** When the texts at hand need about as many experts as the card has places for, every place counts. Eight texts need about 53 per layer; with 58 places instead of 60, 4% more picks missed the card.
- **F72.** Read neighbours at the same time. A warp of the expert kernel had 16 rows and went through their columns one after another, so each load took 32 bytes from 16 distant places, and the memory gave 60% of its speed. Now the 8 warps of a block stand side by side over the columns of the same rows: gate and up take 26% less time on the RTX 3060 and 20% less on the RTX 3050, with the same bits. Prompts keep the old order: there it is as fast, and 2.4% faster at 4,096 tokens, where many tokens share the weights of an expert. Loading further ahead in the old order had gained nothing.
- **F73.** Eight requests on a 35B model are as fast as the RAM lets the processor be. Eight different texts pick 54 experts per layer in a step; on the RTX 3060 14 of them are not on the card and take most of the step. Eight requests about the same text miss only 6.5. Other rules for who stays on the card change the 14 by less than one (simulated on recorded picks).
- **F74.** Do not measure a cost once at the start and steer by it for hours. How many experts of a prompt the processor takes depended on the time of a copy, measured when the model loads. It came out differently from start to start, and after an unlucky one prompts of 512 tokens were 10% slower until the next start. No single value fits anyway: prompts of 64 tokens want twice the share that is best for 512. Now the engine looks after each layer who waited for whom, the card or the processor, and moves the share by a few percent. Prompts of 64 tokens became 12% faster.
- **F75.** A rule measured on one model has to be measured on the next one. Three guesses picked from the frequent tokens are the best for Qwen3.5-35B-A3B (112 tokens per second against 104 with two guesses from all tokens). For Qwen4-35B-A3B, whose guesses are right less often, it is the other way round (85 against 89).
- **F83.** Guessing the experts of a later layer costs more than it brings, and nearly all of the cost is the guess itself. With 8 GiB of RAM for the experts of Qwen3.5-35B-A3B, running the router of the layer two ahead takes 0.55 ms per token, and reading what it names from the SSD 0.12 ms. First answers become 2% faster and all later ones 5% slower.
- **F84.** Work that is multiplied by zero still has to be read. Qwen4's attention looks at 512 groups of keys per token, and the kernel read all the others too. Asking first which tiles of 32 keys no row of the block picked makes the attention 26% faster at 32,768 tokens and 5% at 16,384. All threads of a block have to look: when 4 of 256 did it, one row after the other, prompts of 4,096 tokens lost 5 ms. There nobody looks at all now, because nearly every tile has a key that somebody picked.
- **F86.** Smaller weights help by the places they save, not by less work. Experts in 2 bits cost the processor 73 us instead of 66, because every eight values are looked up in a table. But an RTX 3050 holds 117 of the 256 experts per layer instead of 59, so Qwen4 answers with 64 instead of 49 tokens per second and reads prompts of 512 tokens twice as fast.
- **F87.** Ask for the next copy while the work before it runs. A model whose experts fill the card brings its picture part (0.9 GB) anew for each picture. It read a block from the pages of the file, copied it, ran it, and went on to the next: 236 ms for 80 tokens. Now a thread puts the part into page-locked memory beside the first picture, and each block is copied while the one before it runs: 94 ms, of which 75 are the way over PCIe. The first large picture pays for it with 0.25 s.
- **F88.** Measure where a loss sits before you make the suspect smaller. A 35B file with the layer that guesses read prompts 1 to 2% slower, and the layer takes 2 of 61 or 3 of 116 places for experts, so its places looked guilty. On the RTX 3060 most of the loss was something else: a prompt waited while the layer read the end of the one before it, which nobody needed any more. With that gone, places decide on the RTX 3050 only. With half as many places as the other layers the layer guesses as fast as before; with an eighth, answers are 4 to 7% slower. That leaves 0.6% of the speed at 512 tokens and 1.4% at 4,096 on the RTX 3050, and nothing on the RTX 3060.
- **F98.** Smaller loads of experts trade waiting for kernel time. Loads of 8 experts in place of 16, twice as many places, cut the card's wait for copies in a first prompt of 4,096 tokens from 5.8% to 5.1% on the RTX 3050, but the prompt went from 2,007 to 1,997 ms only, within the noise: the kernels got less work per launch. Left at 16 (#167). Read the time of the whole prompt, not the share that a change was meant to lower.

## Two cards

- **F50.** GeForce cards can trade data from inside their kernels through pinned RAM: 7 to 10 us for 5 KB. For large parts the copy engines are faster. Each card needs its own host thread, and the wait needs a limit.
- **F51.** Split prompts by layers and answers by rows. Prompts by rows would move 2.4 GB per call; answers by layers lose 23 to 26%, by rows they gain 12 to 42%.
- **F77.** An expert that a prompt needs is computed where it is. Bringing those of the second card to the first took longer than letting the second one compute them. The second card takes as many rows as it can in the time of the first.
- **F78.** Two cards that each have the whole model can share one prompt by its text: one is a layer ahead of the other. The 2B starts 10 to 23% sooner than with its layers split, at 64 to 16,384 tokens, and never later than on one card. It needs room for all weights on both cards.
- **F79.** One stream for two directions couples them. Each card sent and fetched on the same side stream, so what it fetched for the next layer waited until the layer before was done and sent: 0.5 to 0.9 ms in every layer, up to a fifth of the time. Events around each layer showed it at once; the total time did not.
- **F80.** The check of a copy can cost more than the copy. The kernel that adds up what went from card to card let every thread add to the same word, one after the other: 0.15 ms for each MB, as long as the copy itself. With one addition per block of 256 threads, prompts that two cards read in turns are 10% faster, and the second token comes after 12 instead of 20 ms.
- **F81.** The time to the first token hides what comes behind it. Two cards bring the states to where the answer is written after the first token, and no test had timed the second one.
- **F82.** Work for the second card is not free for the first. A row of an expert goes over in fp16 and comes back in fp32, 12 KB for something that the RTX 3060 computes in 0.4 us. That pays where the first card would wait for a copy of the expert. In a call of 4,096 tokens it has other work meanwhile: the second card saved 59 ms of it and cost 184 ms, and Qwen4 was 5% slower.
- **F89.** Share what is read whole and gives little. The `lm_head` is the largest matrix of a 35B model that every token reads, and its result is one row of numbers. With its last rows on the second card a token waits 1.14 instead of 1.63 ms for its logits, and answers are 3 to 4% faster, with the same bits. The rows of the layers would not pay: their results have to cross 80 times.
- **F90.** Tell the other engine the text too, not only the states. On two cards one engine reads the prompt and another one writes the answer. Guesses can be copied from the text, and the second engine had zeros where the prompt was. Over all kinds of text 67 instead of 70% of the guesses were right, which looked like bad luck. By kind it was plain: 70 instead of 80% where the answer repeats the question. With the text it is 74%; the rest is missing because two cards read a prompt in turns, and the layer sees the states of the last call only.

## Measuring

- **F1, F9, F21.** Results that are too good are errors of the estimate. Three times bytes were counted twice, up to 150% of what the memory can do. `sanity_warnings` catches this now. Count each byte once, also if a kernel reads it again from the cache.
- **F2.** The first sample of `llama-bench` is cold. Take medians.
- **F5.** Test a cause before you write it down. Slow small multiplications were blamed on the clock; a longer warm-up changed nothing. One block was waiting for its own loads.
- **F6.** Timing every kernel adds 2 us to each. Use the sum to rank kernels, never to compute gaps.
- **F17.** A label must come from what ran, not from what was asked for. Our first tuned rows named the wrong tile.
- **F22, F30.** Nsight holds the clock at about 1.3 GHz, so its times are 35% too long; use its ratios. It counts "tensor pipe active" against the fp16 rate, so 40% can be 88% of what bf16 allows.
- **F56.** Drop the model file from the page cache before a benchmark. With old pages on the wrong socket llama.cpp ran at 23 instead of 43 tokens per second, and we published that wrong number for a day.
- **F71.** With experts, the first run of a text also brings its experts to the card. The second run of the same thing was 5% faster, so compare the later ones only.

## The machine

- **F3.** Write the output of a tool to a file and parse all of it; a cut-off JSON looks like a bug elsewhere.
- **F4.** nvcc 12.9 refuses gcc 15. `build.rs` looks for `g++-14`, 13 and 12.
- **F27.** A restart empties `/tmp`. Keep helper scripts elsewhere.
- **F36.** One bit in 1.6 GB copied to the card was wrong on our machine, always the same bit: faulty RAM. Copies are checked since then. If a result changes between runs, think of this ([how to tell](TESTING.md#when-results-change-from-run-to-run)).
- **F99.** Read the model's files beside the load, and start before the card is set up. On a cold disk the 0.8B loaded in 3.22 s and the 2B in 5.89 s on the RTX 3050. A thread that reads the files gave 2.93 and 5.21 s when it started after the card was set up, and 2.70 and 4.81 s, the warm times, when it started before. The engine asks the system for the bytes (`posix_fadvise`) rather than reading them, so nothing is copied: 2.71 and 4.83 s cold. Measure a fix of this kind from where it is in the code: the first probe started the reader before the whole program.
