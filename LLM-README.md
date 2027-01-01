# Port an Inkling 2 Small kernel

## Library index

Look up the file that failed.
Read [Start here](#start-here), [Build one library](#build-one-library), [Bytes to preserve](#bytes-to-preserve) and [Prove the port](#prove-the-port).

### Serving

| Name | Directory | Sources |
|---|---|---|
| [`inkling2_settle`](#inkling2_settle) | `links/kernels/inkling2_settle/` | `settle.cu` |
| [`inkling2_dense`](#inkling2_dense) | `decode/kernels/inkling2_dense/` | `dense.cu`, `prepare.cu`, `open.cu` |
| [`inkling2_attend`](#inkling2_attend) | `decode/kernels/inkling2_attend/` | `attend.cu` |
| [`inkling2_experts`](#inkling2_experts) | `decode/kernels/inkling2_experts/` | `experts.cu`, `prepare.cu` |
| [`inkling2_draft`](#inkling2_draft) | `drafting/kernels/inkling2_draft/` | `verdict.cu`, `layers.cu`, `steps.cu` |
| [`inkling2_stage`](#inkling2_stage) | `decode/kernels/inkling2_stage/` | `stage.cu` |
| [`inkling2_rank`](#inkling2_rank) | `drafting/kernels/inkling2_rank/` | `rank.cu` |
| [`inkling2_hop`](#inkling2_hop) | `links/kernels/inkling2_hop/` | `hop.cu` |
| [`inkling2_branch`](#inkling2_branch) | `links/kernels/inkling2_branch/` | `branch.cu` |
| [`inkling2_read_attend`](#inkling2_read_attend) | `prefill/kernels/inkling2_read_attend/` | `attend.cu`, `context.cu`, `finish.cu`, `kv.cu`, `multiply.cu` |
| [`inkling2_read_experts`](#inkling2_read_experts) | `prefill/kernels/inkling2_read_experts/` | `route.cu`, `group.cu`, `experts.cu` |
| [`inkling2_read_move`](#inkling2_read_move) | `prefill/kernels/inkling2_read_move/` | `read_move.cu` |
| [`inkling2_read_hop`](#inkling2_read_hop) | `links/kernels/inkling2_read_hop/` | `read_hop.cpp` |
| [`inkling2_read_edge`](#inkling2_read_edge) | `links/kernels/inkling2_read_edge/` | `read_edge.cu` |
| [`inkling2_store`](#inkling2_store) | `caching/inkling2_store/` | `mark.cu`, `store.cpp`, `bind.cpp` |
| [`inkling2_run`](#inkling2_run) | `models/inkling2/run/` | `desk.cpp`, `runner.cpp` |

### Tests and measurements

| Name | Directory | Sources |
|---|---|---|
| [`inkling2_settle_replay`](#inkling2_settle) | `links/kernels/inkling2_settle/` | `replay.cu` |
| [`inkling2_dense_replay`](#inkling2_dense) | `decode/kernels/inkling2_dense/` | `replay.cu` |
| [`inkling2_dense_probe`](#inkling2_dense) | `decode/kernels/inkling2_dense/` | `probe.cu` |
| [`inkling2_attend_clock`](#inkling2_attend) | `decode/kernels/inkling2_attend/` | `clock.cu` |
| [`inkling2_experts_standin`](#inkling2_experts) | `decode/kernels/inkling2_experts/` | `standin.cu` |
| [`inkling2_branch_play`](#inkling2_branch) | `links/kernels/inkling2_branch/` | `play.cu` |
| [`inkling2_read_move_bench`](#inkling2_read_move) | `prefill/kernels/inkling2_read_move/` | `bench.cu` |
| [`inkling2_read_wires`](#inkling2_read_hop) | `links/kernels/inkling2_read_hop/` | `wires.cu` |
| [`inkling2_run_play`](#inkling2_run) | `models/inkling2/run/` | `desk.cpp`, `play/clockwork.cpp` |
| [`inkling2_run_threads`](#inkling2_run) | `models/inkling2/run/` | `play/threads.cpp` |
| [`inkling2_run_cards`](#inkling2_run) | `models/inkling2/run/` | `play/cards.cu` |
| [`inkling2_store_books`](#inkling2_store) | `caching/inkling2_store/` | `play/books.cpp` |
| [`inkling2_store_cards`](#inkling2_store) | `caching/inkling2_store/` | `play/cards.cu`, `mark.cu`, `store.cpp` |
| [`inkling2_store_played`](#inkling2_store) | `caching/inkling2_store/` | `play/cards.cu`, `mark.cu`, `store.cpp`, `play/nocard/card.cpp` |
| [`inkling2_store_played_watched`](#inkling2_store) | `caching/inkling2_store/` | `play/cards.cu`, `mark.cu`, `store.cpp`, `play/nocard/card.cpp` |
| [`inkling2_store_speed`](#inkling2_store) | `caching/inkling2_store/` | `play/speed.cu`, `mark.cu`, `store.cpp` |
| [`inkling2_template_experts`](#inkling2_experts) | `research/template-experts/` | `experts.cu` |
| [`inkling2_draft_replay`](#inkling2_draft) | `drafting/kernels/inkling2_draft/` | `replay.cu` |

## Start here

Use Bash at the repository root.
Read the library name in the loader error or profiler and open its index entry.
The output name is usually `libNAME.so`.
A Python frame can identify the caller even when the CUDA error surfaces at a later synchronization.
Use `git grep -n -F inkling2_dense -- models decode` with the failing name and its folder.

For a short context, replace `inkling2_dense` with the library name and read one entry at a time.
Run from the repository root.

```bash
awk -v lib=inkling2_dense '
  /^## /  { emit=0 }
  /^### / { emit=index(" " substr($0,5) " ", " " lib " ") > 0 }
  emit    { print; found=1 }
  END     { if (!found) exit 1 }
' LLM-README.md
```
For a test or measurement name follow its index link and use that serving library name.

1. On the assigned server run `bash scripts/check.sh --hardware`.
   The full machine check can reject a target that would still run one operation in isolation.
   Check `requirements.txt`, `nvcc --version` and the Torch architecture list.
2. For a build error read the earliest compiler diagnostic, source name and flags.
   Capture a full rebuild with `set -o pipefail` then `bash scripts/build.sh 2>&1 | tee build.log`.
   This installs the serving set.
   Use the isolated command below for experiments.
3. For a test failure save the exact test, layer, slot, input length, seed, expected and actual values.
   See `scripts/test.sh` for the CPU selection.
   For server failures read `$INK/run/server.log` and `tools/serve.py`.
   For asynchronous errors reduce to one operation and synchronize after it.
   For a slowdown separate compilation, copies, waiting on peers and device arithmetic.
4. **Switch off the suspect path, get the reference right, then rebuild it.**
   Use a separate checkout.
   The options in `tools/serve.py` select whole paths.
   For a required operation take its arguments from the test and run the stated reference separately.
   Do not remove a peer or a wait from a live graph.
   For a change of pack or precision make a second comparison using the exact weights the kernel reads.

## Build one library

Use the environment made by `scripts/build.sh`.
The build uses CUDA 12.4, G++ 13, Python 3.12 and Torch 2.10.0+cu128.
All recipes go through nvcc, even those with host code alone.
`models/inkling2/build.py` reads both tables and uses `kernels/build.py` for shared flags.
Read the actual header beside a kernel and `models/inkling2/include/inkling2_abi.h` before changing any pointer.

```bash
source scripts/env.sh
arch=70
one() (
  set -eu
  stage=$(mktemp -d)
  echo "$stage"
  CORES=1 "$PY" -m models.inkling2.build "$stage/out" "$@" --arch "$arch"
)
variants() (
  CORES=1 "$PY" -m models.inkling2.build --tests "$@" --arch "$arch"
)
```

`one` writes a new folder with the selected binary and headers.
The output folder must not already exist.
`variants` builds the clean and deliberately faulty versions in `$INK/build/tests` for the named tests.
Do not add `--define` to `variants`.
With no names it builds every test recipe and the unmodified set for integration tests.
Only use names in the tables.
For a changed source, rebuild before testing.
`built()` checks the source and flags and refuses stale objects.
Use a new build area for a compiler change.

For a 3090 set `arch=86` before calling either function.
Check a CUDA file with `cuobjdump --list-elf FILE.so`.
The builder accepts 70 and 86 only.
A different target needs explicit support in the argument parser, compiler, recipe and runtime.
Read `Variant.flags`, `Variant.finish` and `built`.
Inspect every hard-coded architecture and launch bound.
Do not run the Volta binary trimming step on a different instruction set.
Never treat an sm_86 test build as proof the complete server runs there.

## What the kernels assume

- [The serving plan](docs/design.md) has three TP4 stages.
  Stage boundaries are before layers 17 and 33.
  Hidden width is 4608.
  There are 48 layers and 384 experts per layer.
  A rank has 12 query heads, two KV heads and 576 intermediate expert channels.
  A head has 128 channels.
  A group of six layers ends in a global layer.
- [shape.py](models/inkling2/shape.py) defines **eight** verification rows, one certain token plus seven drafts.
  Prompt graph sizes are 4096, 2048, 1024, 512, 256 and 64 rows.
  Check the live count before writing.
  The serving profile can send additions up to 80 tokens down the writing path.
  A slot can reach 425000 tokens.
  Eight active slots share capacity.
  Budget all weights, workspace, graph allocations and host pages before changing limits.

- Warp size is 32.
  A V100-SXM2 here has 80 SMs, 32 GB HBM2 and 6 MB L2.
  Each SM has 65,536 32-bit registers, up to 2,048 resident threads and a combined 128 KiB L1 and shared memory.
  Up to 96 KiB can be shared.
  Opt in above 48 KiB per block and check the target limit.
  A grid of 80 blocks may encode a synchronization assumption.
  Check resident blocks before using any spin barrier.
- On sm_70 tensor cores take FP16.
  These kernels use `mma.sync.m8n8k4` with FP32 or FP16 sums.
  BF16, FP8 and FP4 are not native matrix inputs here.
  Preserve decoded values, scale application, partial sum order and the exact point of each FP16 conversion.
- In December 2026 on one V100-SXM2 32 GB at 1,530 MHz with CUDA 12, consecutive small host launches were 2.1–2.2 µs apart.
  In a recorded graph the gap was about 0.3 µs and a small node about 3 µs.
  These are different measures.
  Remeasure both under the new workload.
  See the [Volta measurements](https://github.com/ProprietaryLegal/pli-volta-builder/blob/main/skills/pli-volta-builder/references/volta-facts.md).
- Run `nvidia-smi topo -m` and check full messages in both directions.
  The four TP ranks of a stage require direct access in the peer kernels.
  Without NVLink verify peer access independently.
  PCIe alone can make a valid peer kernel lose.
  Without peer access use a supported collective or explicit host staging and an ordered reference reduction.
  Never let one rank skip a barrier.
  Repartitioning needs new weight shards, communication tests and a new sum-order check.

| Target | Change to try and what to keep |
|---|---|
| [sm_70](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html) | Keep the CUDA 12 recipe, FP16 fragments and 32-lane mapping. Recheck spills with `-Xptxas=-v`. |
| [sm_75](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) | Turing has up to 64 KiB shared per SM. Shrink large tiles. Try `ldmatrix` and `m16n8k8` with a matching lane permutation. Keep FP16. |
| [sm_80](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) | A100 has up to 164 KiB shared per SM. Try asynchronous copies and `m16n8k16`. Compare cuBLASLt at the real row counts. BF16 and TF32 change arithmetic. |
| [sm_86](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [sm_89](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) | Budget at most 99 KiB shared per block. Recount SMs, cache and active warps. Retune small grids separately from prompt tiles. Ada FP8 hardware still needs the right scaling and layout. |
| [sm_90](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [newer](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) | Benchmark native attention and GEMM before rewriting. Hopper TMA and warp-group MMA require new descriptors, barriers and tiles. Check the exact target for block-scaled formats, memory limits and toolkit support. Never reinterpret packed bytes as a native format. |

For every target, record the card's actual SM count, L2 size, shared memory, memory capacity and topology.
Retune the split count and thresholds at the serving row counts.
Prefer a stock primitive when it meets the same numerical rule, fits and wins in the complete layer.
See NVIDIA's [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/) for operand and target restrictions.

## Bytes to preserve

- For a native expert, each 64-bit word holds 16 E2M1 codes.
  The scale is a positive normal E4M3 byte per 16 weights.
  Read the global factors separately.
  Gate and up keep 576 outputs each per rank.
  Down consumes 576 inputs.
  [tiles.py](models/inkling2/pack/tiles.py) maps 32-row groups to `[expert,row tile,input group,lane]`.
  Lane L takes row `((L>>2)&3)*8 + (L&3) + 4*(L>>4)`.
  Within each eight nibbles the order becomes 0,2,4,6,1,3,5,7.
  Compare `models/inkling2/pack/experts.py` with `decode/kernels/inkling2_experts/prepare.cu` before changing the permutation.
- The server uses `--bits 8/9`.
  Wide takes integer codes from −127 to 127 and output takes −255 to 255.
  Each group of 32 has one factor byte with exponent e above five fraction bits m.
  The value is `code * (1+m/32) * 2^(e-7) * row_power`.
  The row multiplier is FP32.
  `decode/kernels/inkling2_dense/tile.cuh` lays out strips of 16 output rows in 64-input units.
  Store codes in block, turn, strip, member order, then factor bytes, then row powers.
  A 16-bit prompt tile uses 32 rows and 32 inputs per unit.
  Do not reuse the strip offsets.
  The calibrated weights come from `tools/rounding/learnt.py`.
  Preserve the actual chosen codes for comparison.
- The local KV ring spans 1088 places for a window of 1024.
  Global attention uses `--far-bits 8` and `KV8=1` on both readers and writers.
  Each eight-place slab per head and K or V holds 1024 code bytes then 32 FP16 scale and offset pairs.
  Keys use `[8 pieces,8 places,16]`.
  Values use `[8 places,8 pieces,16]`.
  Decode a byte b as `S*(1+b/1024)+offset` by one half fused multiply-add.
  See [the common definition](models/inkling2/include/inkling2_kv8.h).

## Prove the port

1. Before timing, write down the input source, selected branch, acceptance bound and target hardware.
   Read the test module before running it.
   Some require peers, the base pack, the public checkpoint or the maker's FP32 data.
   `models/inkling2/places.py` defines `PACKS`, `HF` and `GOLDEN`.
   A server pack alone cannot supply every comparison.
   Build the named variants.
   Use `"$PY" -m pytest -q -rs PATH` with the path in the entry on assigned hardware.
   Account for every skip.
   Missing data or a test that never reached the device is inconclusive.
2. Require the named bad variant to give the expected difference or explicit error.
   A failure to build proves nothing about the judge.
   Use the supplied isolated harness for broken waits.
   Check the clean binary against the reference on identical real inputs.
   Synchronize before reading output.
   Compare exact results as bytes, including padding, order, sentinels, indices and signs of zero.
   If arithmetic changes, set absolute and relative tolerances in advance against a higher precision reference.
   Require `abs(new-ref) <= atol + rtol*abs(ref)` and no worse error than the accepted path.
   Reject unexpected nonfinite values.
   Cover zero live rows where legal, every tail, ring reuse, different slots and recorded graph replay.
3. Run `compute-sanitizer --tool memcheck --error-exitcode 17 "$PY" -m pytest -q PATH` on an isolated device test.
   Repeat with racecheck and synccheck where applicable.
   Check that a launch actually ran.
4. On a supported full machine follow [RUNNING.md](RUNNING.md) to prepare the model and complete build.
   Run `bash scripts/test.sh`, `bash scripts/start.sh --dry`, `bash scripts/start.sh` and `bash scripts/check.sh`.
   Check the requested branch in a trace.
   The startup check stops at an accepted alternative because later scores depend on the prefix.
   Replay the same public prompts on both builds.
   Compare scores, token IDs, cached continuation and long reads across all slots.
5. Warm both versions.
   Alternate old, new, new, old in the same run with identical clocks, inputs, layouts and load.
   Time complete layers including copies and waits.
   Synchronize the end event.
   Keep samples and peak memory.
   Require improvement beyond the old path's spread in each pair.
   Measure the service separately with `bash scripts/bench.sh`.
   Keep the reference when speed or correctness remains uncertain.

Preserve [CREDITS.md](CREDITS.md), [NOTICE](NOTICE), [LICENSE](LICENSE) and the included third-party notices.
The model is Thinking Machines Lab's Inkling 2 Small, Apache-2.0, from btbtyler09's NVFP4 checkpoint.
Read the [model acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy).
See [the December 2026 development measurements](docs/what-worked.md) and source comments for the records below.
They are not new target results.

## Dead ends

- A dedicated set of SMs for finishing layer halves lost 8 to 18 µs per layer in the layer replay.
  The other blocks had less capacity for reading weights.
- A load barrier joining all projection reads made every step wait.
  The read study split loads into two batches to overlap arithmetic.
- The direct path between different PCIe roots lost words on the development hardware.
  The link test must exercise the payload and notification order separately.
- A bit difference after regrouping rows need not come from the pack.
  In the stage kernel it can change which warp adds an expert piece.
  Keep the same row grouping for a bit comparison.
- The recorded V100 test of selective low-plane KV reads put 247 to 622 of 640 rows outside the error limit.
  Only 13 were allowed.
  Keep the full eight bits.

## Library entries

Tests and measuring tools share the entry of the operation they exercise.
The index gives their source files.
Use `variants NAME` to build any of them alone.
A replay, timer or stand-in does not provide the expected answer.

### inkling2_settle

**Source** `links/kernels/inkling2_settle/settle.cu`.

**Switch** Required between separate halves.
The list path can include it.
For a reference use the FP64 calculation in the test with four saved parts.

**Contract** Combine four FP16 [8,4608] contributions in FP32 in rank order 0 to 3 and round to half.
Apply four temporal taps, update FP32 partials, mix normalized blocks and return one or three FP16 [8,4608] inputs.
Keep the 32-row history, three preceding rows and per-slot stride.
Empty consumed words to 0x7f7f.

**Why** Extra passes reread the state for each normalization.
Four dot products per chunk let the block compute both norms from the same exchange.
Other blocks prepare the following scores.

**Record** The source records 24 stack bytes per thread when a deadline escaped to the stack.
Inlining removed the call.
Gain not measured alone.

**Port** Retain the two alternating sets of slots, fixed chunk sum order and visibility across blocks.
Check grid residency before combining waits.
Try separate reductions if waits impede progress.

**Build** `one inkling2_settle`.
For `inkling2_settle_replay` use `variants` with the names in the index.

**Proof** `variants inkling2_settle` then `links/tests/test_inkling2_settle.py`.
Check FP64 error, history and identical outputs across ranks.
Reject `BREAK=1` making the rank order depend on the receiver.

**Credit** PLI Labs, Apache-2.0.
Warp operations follow the Apache-2.0 server of our [credits](CREDITS.md#kernel-sources) at `2e4c060`.

### inkling2_dense

**Source** `decode/kernels/inkling2_dense/dense.cu`, `decode/kernels/inkling2_dense/prepare.cu`, `decode/kernels/inkling2_dense/open.cu`.

**Switch** `--bits 8/9` selects the wide and output formats.
Use the test’s FP64 dot products on decoded weights.
Use the 16-bit layout for the prompt path.

**Contract** Multiply FP16 [8,K] by the transpose of [N,K] to FP16 [8,N] for live rows.
A warp takes every crew-th 64-input unit of a strip.
Add FP32 sums in member order and apply row power at the end.

**Why** The matrices exceed cache.
The loader reads packed strips, expands fragments while moving to registers and keeps each output sum inside one block.

**Record** The source records subnormal inputs in unscaled FP16.
The row power moves the range without changing the logical weights.
Rounding uses calibration to compensate later weights.
Speed not measured alone.

**Port** Keep the scaling point and rework `strip_row` together with the MMA layout.
Compare an unpacked cuBLASLt product including conversion time.

**Build** `one inkling2_dense`.
For `inkling2_dense_replay`, `inkling2_dense_probe` use `variants` with the names in the index.

**Proof** `variants inkling2_dense inkling2_dense_probe` then `decode/tests/test_inkling2_dense.py`.
Use the independent FP64 matrix and the bit-pattern probe.
Reject `BREAK=4` forgetting a row power.

**Credit** PLI Labs, Apache-2.0.
Rounding method from Frantar et al., GPTQ.

### inkling2_attend

**Source** `decode/kernels/inkling2_attend/attend.cu`.

**Switch** The separate writing path needs this call.
`--far-bits 8` needs `KV8=1`.
For FP16 global storage omit that define on both attention libraries and use matching cache allocation.
Compare against maker FP32 rows.

**Contract** FP16 [8,3872] becomes gated FP16 [8,1536].
Apply K and V convolutions, clip or normalize, publish cache rows, include position bias and the sink in the softmax, then merge the split value sums.
Keep the [32,512] history and causal limit.

**Why** The global layer reads the full prefix.
Split keys across blocks, combine partials at one owner and decode KV8 as the values enter registers.

**Record** The December read study measured 212 to 101 µs per global layer behind 131064 positions on a V100 with 877 MHz memory using the dedicated 8-bit loop.

**Port** Change key splits for the new cache size.
Compare stock attention only with the same bias, sink and masking.
Check the 1024-place boundary and history across ring wrap.

**Build** `one inkling2_attend --define KV8=1`.
For `inkling2_attend_clock` use `variants` with the names in the index.

**Proof** `variants inkling2_attend` then `decode/tests/test_inkling2_attend.py`.
Check each live row and cache write.
Reject `KV8=1 BREAK=11` using the adjacent scale group and `BREAK=1` extending a local window.

**Credit** PLI Labs, Apache-2.0.
Attention split and shuffles follow the Apache-2.0 server of our [credits](CREDITS.md#kernel-sources) at `2e4c060`.

### inkling2_experts

**Source** `decode/kernels/inkling2_experts/experts.cu`, `decode/kernels/inkling2_experts/prepare.cu`.

**Switch** Required on the separate writing path.
Use the maker’s FP32 rows with the actual published weights in the test.
The stand-in measures scheduling only.

**Contract** Route FP16 [8,4608] through 384 scores with FP32 bias.
Pick eight per live row.
For each rank form gate and up on 576 channels, softcap gate at 4 and up at 25, apply sigmoid and routing weight, then down.
Add nine parts in fixed order and send identical FP16 [8,4608] words to the three peers.

**Why** Writing all routes separately costs memory traffic.
Keep one crew on each output tile through the chosen experts.
Overlap reads of shared activations with weight loads.

**Record** `fp4.cuh` records that opening a word took two thirds of compute.
Reordering the sign and magnitude bits at preparation replaced byte permutations with masks.
Speed not measured alone.

**Port** The served grid expects 80 resident blocks.
Recount register use with the nine computing warps and the transfer warp.
Retain contribution order.
Try a grouped library if it accepts the exact scales.

**Build** `one inkling2_experts`.
For `inkling2_experts_standin`, `inkling2_template_experts` use `variants` with the names in the index.

**Proof** `variants inkling2_experts` then `decode/tests/test_inkling2_experts.py`.
Check routing, publication and error against the FP32 rows.
Reject `BREAK=1` swapping adjacent scale groups.
Compare the independent template using `variants inkling2_template_experts`.

**Credit** PLI Labs, Apache-2.0.
Grouped QPN and decoding from vLLM contributors, Apache-2.0, and dnv2003 and v100-skinny contributors, MIT.

### inkling2_draft

**Source** `drafting/kernels/inkling2_draft/verdict.cu`, `drafting/kernels/inkling2_draft/layers.cu`, `drafting/kernels/inkling2_draft/steps.cu`.

**Switch** At the last stage the drafter supplies guesses and the verdict accepts a prefix.
Isolate the verdict with given guesses.
Check against `models/inkling2/sampling.py` and the maker’s layer reference.

**Contract** For up to eight live rows combine four vocabulary shards, apply the requested sampling rule and break tied scores toward smaller token IDs.
Compare the chosen token to the next guess.
Return accepted IDs, a new certain token and orders for a block of guesses.
Five draft layers work on 4608-wide rows.
When the launch only adds rows to the history, keep the keys and values in separate storage for each layer and change the freshness bit once per launch.
The readers can fall behind the writers. See the [delayed-reader tests](drafting/tests/test_inkling2_layers.py).

**Why** A launch boundary between products emptied the card.
Keep 72 blocks for all five layers, each owning 64 channels.
Maintain the same communication order on every rank.

**Record** `layers.cu` records eight launches per layer before fusion.
On one V100 at 1530 MHz the five draft layers fell from 881 to 459 µs behind 5120 positions and 1091 to 758 µs behind 130000.

**Port** Check simultaneous block residency and peer barriers.
Split the five layers if the device cannot keep the grid resident.
Verify the distribution as well as greedy ties.

**Build** `one inkling2_draft`.
For `inkling2_draft_replay` use `variants` with the names in the index.

**Proof** `variants inkling2_draft inkling2_dense` then `drafting/tests/test_inkling2_draft.py`.
Also run `drafting/tests/test_inkling2_layers.py` against the public text.
Reject `BREAK=1` reversing tie order in verdict and check every accepted length.

**Credit** PLI Labs, Apache-2.0.
Warp operations follow the Apache-2.0 server of our [credits](CREDITS.md#kernel-sources) at `2e4c060`.

### inkling2_stage

**Source** `decode/kernels/inkling2_stage/stage.cu`.
See `decode/kernels/inkling2_stage/trim.py`.

**Switch** `--lists` places eligible half layers together.
Omit it in a test configuration for separate settle, dense, attention and expert launches.
Compare against those operations on identical rows.

**Contract** Execute ordered lists for one through four rows.
Fuse local attention or experts with the preceding state transition.
Leave the same cache, FP32 partials, FP16 output and peer words.
Preserve grouping by distinct experts because assigning nine down pieces to eight warps can change addition order across batches.

**Why** Separate launches leave memory idle.
Sixteen reader warps and four other warps per block overlap weight reads with communication and arithmetic.
`trim.py` removes unused MMA rows only on sm_70.

**Record** In the December layer replay, assigning entire SMs to finish the work lost 8 to 18 µs per layer.
Ten halves from layers 6 through 10 with 8/9-bit weights on one full-clock V100 playing four took 88, 121 and 145 µs per layer at one, two and three rows.
No peer waits were measured there.

**Port** Check that all 80 blocks can run.
Use the untrimmed build on other cards and inspect code size.
Prefer separate launches if they keep the same throughput.

**Build** `one inkling2_stage`.

**Proof** `variants` then `models/inkling2/tests/test_stages.py`.
Run `test_layers_in_halves` and `test_a_spoiled_half_is_found`.
Reject `BREAK=1` leaving a neighbor’s words uncleared.
Check complete lists on a real board as well.

**Credit** PLI Labs, Apache-2.0.
Grouped QPN and decoding from vLLM contributors, Apache-2.0, and dnv2003 and v100-skinny contributors, MIT.

### inkling2_rank

**Source** `drafting/kernels/inkling2_rank/rank.cu`.

**Switch** The small ranking files enable two-step selection.
Use the full head product on every candidate as the standalone reference.
Keep all four shards.

**Contract** One card ranks 50256 padded vocabulary rows of width 4608 using two-bit weights.
Apply softcap, temperature and noise before the margin test.
Rescore nearby tokens with the 11-bit head in groups of 16.
Exclude IDs at or above 200058.
Return per-row leaders for verification and score rows for drafting.

**Why** Reading the complete head dominates a short step.
Each block raises a running lower threshold.
A stale lower value admits more candidates to exact scoring.

**Record** The full product preceded the approximate pass in `rank.cu`.
Its exact path uses the 11-bit values in a different addition order.
On the board with 877 MHz memory, packed reads cut the two-step head from 150 to 111 µs at one row.
The winners agreed on 8,043 of 8,044 rows. One was too close to judge.

**Port** Retune 80 blocks and 18 warps.
Recheck winners against the full product including ties and rows with many close candidates.
Prefer the full head if rescoring dominates.

**Build** `one inkling2_rank`.

**Proof** `variants inkling2_rank` then `drafting/tests/test_inkling2_rank.py`.
Check exact scores, winners and sampling on the reference rows.
Reject `BREAK=1` omitting the last turn from the candidate check.

**Credit** PLI Labs, Apache-2.0.

### inkling2_hop

**Source** `links/kernels/inkling2_hop/hop.cu`.

**Switch** Required at round boundaries.
Use the host route when direct peer writes are unsafe.
Compare with an ordered copy and embedding lookup outside the graph.

**Contract** Read a step, slot, position and live count from the pinned round ring.
Gather four FP16 [201024,1152] embedding quarters for stage zero.
Transfer the live quarters of the 4608-channel state and publish each strip only after its data.
Replicate received strips across the four ranks.

**Why** Waiting for a complete stage message delayed redistribution.
The last sender block publishes the strip flags with one fence.
Each receiver acquires its flags before redistribution.

**Record** `hop.cu` adapts the earlier strip exchange.
Transfers across separate root ports could lose bytes.
Use the tested pinned path there.
In alternating recorded-stage runs on the board with 877 MHz memory, parallel header reads and lighter synchronization cut receive from 74 to 32 µs at one row.

**Port** Check direct access with actual payloads in both directions and test a slow receiver.
Keep the fence and flag generation.
Time a standard send and gather if NVLink is absent.

**Build** `one inkling2_hop`.

**Proof** `variants inkling2_hop inkling2_settle` then `links/tests/test_inkling2_hop.py`.
Check embedding rows, every byte, flags and older generations.
Reject `BREAK=1` dropping a sender write.
Verify the real link separately.

**Credit** PLI Labs, Apache-2.0.

### inkling2_branch

**Source** `links/kernels/inkling2_branch/branch.cu`.

**Switch** Used for conditional work in captured graphs.
For a reference read the same decision and issue the corresponding launches outside the graph.

**Contract** A device word read at replay time controls a CUDA conditional body on the same card.
Zero skips it.
Preserve stream edges, context and the decision for each replay.
All ranks must enter matching peer operations.

**Why** A host decision adds a synchronization point.
Read the word on device and capture the branch body on a second stream into the graph.

**Record** `branch.cu` records the graph construction.
Earlier timing not recorded.
Gain not measured alone.

**Port** Check conditional graph support in the actual driver and toolkit.
Use explicit launches when conditional capture is unavailable.
Test graph reuse with alternating outcomes.

**Build** `one inkling2_branch`.
For `inkling2_branch_play` use `variants` with the names in the index.

**Proof** `variants inkling2_branch inkling2_branch_play` then `links/tests/test_inkling2_branch.py`.
Check the counters in 1000 rounds with `inkling2_branch_play`.
Reject `BREAK=1` leaving the condition unset.
Also run the four-card wait test.

**Credit** PLI Labs, Apache-2.0.

### inkling2_read_attend

**Source** `prefill/kernels/inkling2_read_attend/attend.cu`, `prefill/kernels/inkling2_read_attend/context.cu`, `prefill/kernels/inkling2_read_attend/finish.cu`, `prefill/kernels/inkling2_read_attend/kv.cu`, `prefill/kernels/inkling2_read_attend/multiply.cu`.

**Switch** Required for the prompt attention half.
`--far-bits 8` requires `KV8=1`.
Compare to FP64 and the maker’s rows.
For FP16 global KV use matching allocation and both libraries built without KV8.

**Contract** For N prompt rows form FP16 [N,3872] projections.
Convolve K and V with the preceding three rows, apply clipping or normalization and update the correct slot.
Apply the biased causal softmax with its sink, form gated [N,1536] and project to the output part.
Keep padding out of the causal history.

**Why** The earlier global loop serialized shared-memory reads.
Change the lane placement to avoid bank collisions.
Use two load batches to overlap the projection products with memory traffic.

**Record** The December read study found eight clocks for four shared-memory transactions in the earlier loop.
The manifest allows spills outside the far loop.
Verify the loop itself stays spill free.
Global attention with 877 rows after 126976 keys went from 13.05 to 10.34 ms on a rested V100 with 1053 MHz memory.

**Port** Recheck the stride against the new shared-memory banks.
Retune the far loop separately from local windows.
Compare stock products including the cost of opening weights.

**Build** `one inkling2_read_attend --define KV8=1`.

**Proof** `variants inkling2_read_attend inkling2_dense` then `prefill/tests/test_inkling2_read_attend.py`.
Run the FP64 and reference checks at every recorded width.
Reject `KV8=1 BREAK=23` using the other group’s scale.
Verify retained history at the next chunk.

**Credit** PLI Labs, Apache-2.0.

### inkling2_read_experts

**Source** `prefill/kernels/inkling2_read_experts/route.cu`, `prefill/kernels/inkling2_read_experts/group.cu`, `prefill/kernels/inkling2_read_experts/experts.cu`.

**Switch** Required for prompt expert rows.
Use the unfused route and FP64 reference in the test.
`inkling2_experts` prepares the weight layout.

**Contract** From FP16 [N,4608] and [384,4608] logits inputs, rank sigmoid plus bias, ties to lower IDs.
Keep int32 [N,8] picks and weights summing to 8 per live row.
Group by expert.
Add the eight weighted terms in pick order in FP32, round once to FP16 and send each row to its quarter owner.

**Why** Separate up and down grids wait for the last tile of each step.
Queue tall up tiles early.
The down block completing a strip adds its eight terms in deterministic order.

**Record** The December prompt expert trial on a V100 with 877 MHz memory reduced the 877-row layer operation from 3.10 to 2.73 ms by combining the tiles.

**Port** The manifest records 13 spilled values for tall tiles.
Recheck launch progress for every tile height.
If waiting blocks can occupy the machine before up tiles finish, split the grid.
Try a grouped library with identical activation and reduction order.

**Build** `one inkling2_read_experts`.

**Proof** `variants inkling2_read_experts inkling2_experts` then `prefill/tests/test_inkling2_read_experts.py`.
Test exact tie decisions, grouped placement and FP64 error.
Reject `BREAK=1` taking higher tied IDs and `BREAK=3` dropping a route.

**Credit** PLI Labs, Apache-2.0.
Grouped QPN and decoding from vLLM contributors, Apache-2.0, and dnv2003 and v100-skinny contributors, MIT.

### inkling2_read_move

**Source** `prefill/kernels/inkling2_read_move/read_move.cu`.

**Switch** Required between prompt halves.
Use four saved FP16 parts and perform the FP64 transition in the test.
`FEW` selects the reduced test form.

**Contract** Each card owns N/4 of N rows of 4608 channels.
Sum the four contributions in fixed rank order, convolve using the three preceding rows, update the FP32 partial and mix up to eight completed FP16 blocks.
Normalize and publish the new inputs.
Preserve 32 rows of history.

**Why** Independent reductions and mixing would move the entire state repeatedly.
One resident block processes consecutive rows and uses the previous boundary values while keeping its own strip live.

**Record** The manifest documents register pressure at nine warps and a separate eight-block case with spilled counters.
The source assigns 384 threads twelve channels each.
Gain not measured alone.

**Port** Check register allocation by warp and the maximum shared memory per block.
Adjust the persistent grid to available SMs.
Compare a separate collective and per-row operations on slower links.

**Build** `one inkling2_read_move`.
For `inkling2_read_move_bench` use `variants` with the names in the index.

**Proof** `variants inkling2_read_move` then `prefill/tests/test_inkling2_read_move.py`.
Verify the FP64 transition on real histories.
Reject `FEW BREAK=1` changing rank order and `FEW BREAK=3` swapping taps.

**Credit** PLI Labs, Apache-2.0.
Warp operations follow the Apache-2.0 server of our [credits](CREDITS.md#kernel-sources) at `2e4c060`.

### inkling2_read_hop

**Source** `links/kernels/inkling2_read_hop/read_hop.cpp`.

**Switch** This host library drives prompt copies.
Choose the pinned path without a verified direct link.
Compare with synchronized full copies on each pair.

**Contract** Move numbered messages of a chunk to the matching rank on the following stage.
A stream waits for a ready generation, copies the specified bytes and publishes the corresponding message number.
The receiver must finish before the same slot is reused.

**Why** Waiting for all layers wastes copy-engine time.
Send each completed block as soon as it is final.
For host staging, pipeline pieces through pinned memory.

**Record** `read_hop.h` records lost words on cross-root direct transfers.
Keeping the completion word on the same route prevents it overtaking the bytes.
Gain not measured alone.

**Port** Verify the driver stream wait and write functions and asynchronous copy engines.
Test slow senders, slow receivers, abort and reuse before choosing direct access.

**Build** `one inkling2_read_hop`.
For `inkling2_read_wires` use `variants` with the names in the index.

**Proof** `variants inkling2_read_hop` then `links/tests/test_inkling2_read_hop.py`.
Compare every byte in both modes on a supported pair.
Reject `BREAK=4` misplacing the last piece.
Use `inkling2_read_wires` for a link exercise, not as the expected bytes.

**Credit** PLI Labs, Apache-2.0.

### inkling2_read_edge

**Source** `links/kernels/inkling2_read_edge/read_edge.cu`.

**Switch** The prompt path needs these graph nodes at stage boundaries.
Replay the same records in sequence outside the graph for comparison.

**Contract** Use the numbered chunk record and slot to identify live token IDs and history addresses.
Clear only the selected rings at conversation start.
Mix eight FP16 [N/4,4608] features with FP32 shares, normalize and distribute the drafter inputs across four peers.

**Why** Host edits per chunk prevent graph reuse.
Keep variable offsets and counts in memory and coordinate the four ranks with per-card flags.

**Record** The reset tests preserve a neighboring conversation while clearing a reused seat.
Earlier timing not recorded.
Gain not measured alone.

**Port** Keep byte strides between slots, barriers and epoch checks.
Try explicitly ordered memset and copy operations when peer flags cannot be used.

**Build** `one inkling2_read_edge`.

**Proof** `variants inkling2_read_edge` then `links/tests/test_inkling2_read_edge.py`.
Reject `BREAK=8` clearing slot zero instead of the requested slot.
The reset test covers clearing only.
Verify other calls with `models/inkling2/chunk/through.py` on a complete prompt.

**Credit** PLI Labs, Apache-2.0.

### inkling2_store

**Source** `caching/inkling2_store/mark.cu`, `caching/inkling2_store/store.cpp`, `caching/inkling2_store/bind.cpp`.

**Switch** The serving profile reserves 96 GiB of pinned host memory with `--kept 96`.
For a reference recompute the same public prefix in a fresh slot and compare the restored state.

**Contract** Match token prefixes to valid marks and map pages to seats.
Preserve slot, span, layer, KV precision, byte offsets and the mark covering each readable place.
Restore only completed ranges and publish the mapping after copies finish.

**Why** Rereading long prefixes costs compute.
Separate the thread that owns the records from page mapping and from the two transfer directions per card.

**Record** `store.cpp` and the book tests document wrong starting offsets and reuse of later marks.
An early three-layer trial recovered 377 of 408 tokens after seat reuse.
Speed not measured alone.

**Port** Rebudget page size, pinned memory, host bandwidth and copy engines.
Validate on real cards after CPU playback.
Prefer rereading for short prefixes if restoring costs more.

**Build** `one inkling2_store`.
For `inkling2_store_books`, `inkling2_store_cards`, `inkling2_store_played`, `inkling2_store_played_watched`, `inkling2_store_speed` use `variants` with the names in the index.

**Proof** `variants inkling2_store inkling2_store_books inkling2_store_played inkling2_store_played_watched inkling2_store_cards` then `caching/tests/test_inkling2_store.py`.
Check books and played-device tests, then use `variants inkling2_store_cards` and run `caching/tests/test_inkling2_store_cards.py` on an isolated GPU for the real transfers.
Reject `BREAK=1` accepting a mark beyond the shared prefix in the books test.
Verify a continuation through the server.

**Credit** PLI Labs, Apache-2.0.

### inkling2_run

**Source** `models/inkling2/run/desk.cpp`, `models/inkling2/run/runner.cpp`.

**Switch** The host runner is required for service.
For comparison feed the same starts, completions and verdicts into the independent scene calculation.

**Contract** Process each turn, seat, step, chain and mark once.
Start eligible work, deliver only the accepted token prefix in order and retain a landing place until its reader finishes.
Match each full mark before launching the recorded work.

**Why** Frequent host decisions can leave a stage idle.
One state owner orders the work while separate threads feed the queues.
The library loads the CUDA driver dynamically.

**Record** `runner.cpp` documents the wrong-record fault when distinct marks share their low bits.
The clockwork test exercises order separately from real stream completion.
Gain not measured alone.

**Port** Recheck CPU affinity, stream callbacks and pinned-memory traffic.
Keep the same state transitions if a simpler host queue suffices.
Time with all seats active.

**Build** `one inkling2_run`.
For `inkling2_run_play`, `inkling2_run_threads`, `inkling2_run_cards` use `variants` with the names in the index.

**Proof** `variants inkling2_run inkling2_run_threads inkling2_run_play` then `models/inkling2/tests/test_run_threads.py`.
Also run `models/inkling2/tests/test_run.py`.
Reject `BREAK=45` matching marks modulo eight.
Use `inkling2_run_cards` separately to check device progress.

**Credit** PLI Labs, Apache-2.0.
