# Where the time went

We worked backward from the wait for an answer. For a long prompt the cards have plenty of rows to read together. While writing, they can have as little as one row each time the model goes around. Starting programs, moving that row and waiting for the next word can then take as much time as the arithmetic.

These are development measurements from December 26, 2026. The [README](../README.md) gives the finished server's speeds. We give the earlier measurements here so that somebody changing one part can see how much difference we found. Some changes overlap. Adding up the savings would count some of the work twice.

We ran Tesla V100-SXM2-32GB cards in four-card NVLink groups. The memory clocks of the input, middle and output groups were 1,053, 877 and 1,053 MHz. We name the group where it matters, including when a single card or one group played the part of another. Short kernels can run faster at the start of a test than under a sustained power limit. A row in the writing tests is one token position being evaluated. Times separated by slashes are for one, two and three rows, in that order.

## Getting a prompt through

We recorded CUDA graphs for 64, 256, 512, 1,024, 2,048 and 4,096 rows. The [planner](../models/inkling2/run/plan.py) splits a prompt to keep the three stages busy. It charges for both the total work and the longest piece traversing two more stages. A few extra rows can have a disproportionate cost. On the input board, a 512-row read took 52.6 ms and 550 rows took 61.6 ms. The new table accounts for the jump to the next graph size.

We made these changes to the [reading kernels](../prefill/kernels).

| Change and test | Before | After |
| --- | ---: | ---: |
| Compute a layer's experts in one launch, 877 rows on the middle group | 3.10 ms | 2.73 ms |
| Choose experts in one pass over the live rows, 877 rows on one V100 | 0.48 ms | 0.10 ms |
| Global attention with 126,976 earlier keys, 256 rows | 3.73 ms | 3.07 ms |
| Same test, 877 rows | 13.05 ms | 10.34 ms |
| Same test, 4,096 rows | 65.1 ms | 52.7 ms |
| Wide projection, 2,048 rows | 1.22 ms | 0.99 ms |
| Wide projection, 4,096 rows | 2.20 ms | 1.92 ms |
| Output projection, 4,096 rows | 0.89 ms | 0.79 ms |

The attention and projection rows are individual kernel times on a rested card in the output group. We repeated the tests under load. After 100 ms of work the 877-row attention test went from 14.28 to 11.96 ms and the 4,096-row wide projection from 2.57 to 2.32 ms.

- Each expert gets tiles of 8 to 48 rows. The block that supplies the last of a row's eight contributions also adds them up. For routing, we share the input and router across rows.
- In global attention, pairs of neighboring lanes had been trying to read the same bank of shared memory. We changed the layout, put values in their own loop and worked on 32 keys at a time. The loop went from 279 instructions outside the products to 220.
- The compiled matrix loop made all its loads wait at one barrier. We split them into two batches and select among seven kernel shapes by the number of live rows. We keep the middle stage's matrices unpacked in half precision alongside the packed copies. That costs about 50 MB per layer on each card of that stage. We measured the full server with that stage alone unpacked.
- We tried equal shares of the projection work. The multiplication took 3.66 ms against 2.43 ms. Grouping loads more tightly cost 2 to 10%. Opening matrices in a second queue gave no gain. We also set aside opening inside the multiplication, equal-height expert tiles, fetching more tiles ahead, interleaving them and rearranging stores. At 877 rows, giving a warp three strips made the experts 13% slower.
- A larger 8,192-row chunk offered at most 2% by our estimate. Skipping the end of the model for most input rows would leave the drafter without the states it reads. Fewer than 0.1% of the measured expert choices carried less than 0.5% weight, leaving little to omit safely.

## Writing a few rows at a time

We put a succession of operations into [one list](../decode/kernels/inkling2_stage) that a card executes in a single launch. In an early one-card test in the middle group, a layer at one row fell from 145 to 122 microseconds (µs). At three rows it fell from 243 to 217 µs. The long attention operation still has its own kernel. We can fold work on either side of it into neighboring lists.

We then alternated old and new implementations on an input-group V100. The table gives the change in µs **per layer** in launches covering ten half-layers at full clock. Each row has its own control in the same run.

| Change | One row | Two | Three |
| --- | ---: | ---: | ---: |
| Fetch the keys with the workers that need them and combine both heads before waiting for values | −2.5 | −2.7 | −4.1 |
| Use all 32 lanes of the last reader to sum each tile, compared with the earlier baseline | −6.1 | −5.7 | −7.4 |
| Delay unused input requests and share the sum | −3.5 | −3.3 | −2.7 |
| Shorten the selection of eight experts from 680 instructions to 285 and start the smaller reductions earlier | −1.1 | −0.1 | −0.8 |

Volta can compute rows the answer will never use. We exchanged the operands and [removed the unused operations](../decode/kernels/inkling2_stage/trim.py) from the compiled library. We also gave the dense weights a loop of their own, cutting a piece from 185 instructions to 100. At the power limit the combined change brought a ten-half-layer launch from 492.2 / 711.0 / 860.9 µs to 476.1 / 672.1 / 812.7 on an input-group card. On a middle-group card the same test went from 529.4 / 744.4 / 897.3 to 524.0 / 728.1 / 876.2 µs.

We also tried to do more at once.

- Assigning some units exclusively to the work that finishes a half-layer cost 8 to 18 µs a layer. Splitting the input in two changed the last bits and saved 1.4 µs at one row, broke even at two and lost 0.8 at three. Pairing input rows lost 2 to 3 µs a launch at three rows.
- Predicting which experts to fetch looked good in an early loop. Once we had the 8- and 9-bit weights and a shorter loop, prediction never beat the simpler loop at any tested row count on either memory speed. Different predictors added 3.3 to 15 µs a layer at one row. Putting one unit in charge of choosing for everyone cost 4 to 6 µs. Using fewer bits or channels to choose, starting the router earlier and keeping the early pieces in cache did not earn a place.
- Combining the last two tiles added 5 / 9 / 9 µs a launch. Fetching further ahead added 4 to 27 µs. Reading the biases earlier saved nothing. Touching pages in advance added 1 / 2 / 5 µs. More shared memory left too little cache. The position of the buffers alone moved one launch from 491 to 517 µs. That is why we repeated small differences at different addresses.
- Bypassing cache for dense weights saved about 5 µs a layer on a card alone. The following experts lost the benefit on a board. A similar hint raised one drafter multiplication from 80.7 to 86.6 µs. We took it out. A fixed cache split gave no gain. Loading the program itself early had little to buy. Up to 16 KB of intervening instructions made no measurable difference and 24 KB cost 3 µs per launch.

## Getting to the next board

We measured the [transfers](../links/kernels) inside recorded stages, alternating implementations on a four-card board.

- Twenty threads now read the twenty words of a round's header. Acquire loads and release stores replace full fences where the protocol permits it. On the middle board the receive step fell from 74 / 83 / 93 to 32 / 36 / 42 µs. An empty round went from 48 to 10 µs.
- The output stage can retrieve the input stage's data directly from the host buffer. The middle board sends only its own eight strips per row in place of fourteen. Its send fell from 31 / 57 / 86 to 20 / 34 / 48 µs.
- We let the last block announce that all the data are ready, with one fence. On the input board, playing the input stage, the send fell from 26 / 48 / 69 to 20 / 37 / 58 µs. Playing the middle stage it fell from 20 / 35 / 51 to 15 / 26 / 40 µs.
- We stopped spilling temporary sums to the stack. That saved about 1 µs per layer in the reductions. The same idea in an early decision kernel cut stack use from 176 bytes to zero but slowed the launch from 39 to 60 µs. Too few reads could proceed together.
- Separate launches to forward completed blocks early gave no gain. Sending less also removed the reason to split the model into three equal groups of 16 layers. We kept 17, 16 and 15. We simulated a single chat over 750 splits that fit in memory. With two visits to each board per round, the best split cut writing time by 3.1 to 5.2% in four timing scenarios. In a fifth, with a 100 µs launch cost after an idle spell, even the best split took 0.1% longer. We did not simulate several chats for this change. Reversing the outside stages or moving the opening layers around the end did not justify a change.

## How many words can we settle on one trip?

The [drafter](../drafting/kernels/inkling2_draft) can offer seven guesses. A repeated piece of the conversation can supply guesses too. We join the two sources position by position, using the record of accepted words. The model still checks the guesses. With one or two active writers we can start another block before the preceding block finishes. In a twelve-card development run we saw 1,980 additional blocks in 1,243 chains. The longest chain reached 320 tokens.

We changed what we send as the number of simultaneous writers changes. With one, we can send a known token immediately. With more, the token waits for guesses so the next launch can carry more useful work. We stop extending the chain at three active writers. We simulated the scheduling rule on previously generated sequences. Raising the minimum probability from 0.2 to 0.3 for four or more writers was worth an estimated 1.1 to 2.4%. We did not isolate that change in a full-server timing.

- **Skip work that will be thrown away.** An idle drafter cost 268 µs in a continuing round on a four-card board. Skipping it added 37 µs when a chain ended. After a rejection we cancel work that has not started. A running list can now stop at the next half-layer. In the board tests cancellation freed the board in 82 to 133 µs. Checking cost 0.1 to 0.2 µs per half-layer when the work remained valid. The cancellation tests stopped 480 rounds. A separate branch around a whole stage for an empty round lost time.
- **Rank candidates before computing full scores.** On the middle board the original output head took about 398 µs. A small two-bit copy followed by exact scoring of candidates took 150 / 156 / 161 µs. Reading the packed codes directly reduced that to 111 / 113 / 118 µs. The small copy fell from 66 MB to 59 MB per card. We compared 8,044 rows with full scoring. One was too close to call. The other 8,043 agreed on the winner. That test cannot rule out a miss on another input.
- **Keep the draft layers together.** On an output-group V100 at 1,530 MHz the draft block went from 1,373 to 753 µs behind 5,120 positions and from 1,583 to 1,069 µs behind 130,000. Running the five layers together and scoring in two steps accounted for most of the change. The layers alone fell from 881 to 459 and from 1,091 to 758 µs respectively.
- **Measure with the drafter's own rows.** Many words still have similar scores in those rows. We timed blocks behind one and three rows. On the middle board the times were 1,581 and 1,316 µs at a margin of eight natural-log units, and 866 and 867 µs at two. On the input board we measured 909 and 932 µs at four. The clocks differed between boards. We kept four. The tighter margin would discard more candidates.
- **Use less memory for the draft history.** On a single output-group V100, alternating 20 laps, an 8-bit history for the drafter's second layer took 747.0 µs per block against 745.0 with half precision at 5,120 positions. At 130,000 it took 922.1 against 1,042.4 µs.

A second guess at the same position was worth between −1.4 and +2.3% in simulation. After a rejection, reusing a step of the old block got 46% of the next guesses right on code and 36% on an opinion. A fresh block got 63% and 59%. Trying to predict the answer after layer 32 recovered only 17 to 20% of the drafter's initial mistakes. We kept the current sampling rule. When we tested the same random draw for the two models, agreement at the opening guess was 76.5% and 63.5% on the two texts, close to the single-guess limits of 77.9% and 65.2%.

We did not retrain the drafter. Checking an entire block at once would still leave work between rounds. We estimated by hand that combining rows from separate chats could raise throughput by 25 to 35% from five writers up, with no gain below four. We did not implement that change.

### A reader could miss a layer

After the speed measurements, the server stopped 38 minutes into a load test. When the drafter saved new rows without proposing more words, each of its five layers wrote keys and values to the same place. A writer could overwrite a layer while a reader was still waiting for it. We gave each layer [its own space](../drafting/kernels/inkling2_draft/layers.cu) and changed the bit that identifies fresh data once per launch.

We [held back the readers](../drafting/tests/test_inkling2_layers.py) by 100,000 clock ticks on one V100 with 877 MHz memory. In a three-second test with eight rows per launch, all six batches of 250 launches using the shared space reported a wait failure. In three seconds with separate spaces, 9,000 launches with the same delay produced no wait failure.

We found a similar risk in the [seven steps that make the guesses](../drafting/kernels/inkling2_draft/steps.cu). Two blocks read intermediate results without sending anything back. The writer had no way to know when they had finished. We could trigger a failure by delaying one of those readers by 20,000 clock ticks on a single V100 simulating the board. Keeping separate storage for each step passed the [same test](../drafting/tests/test_inkling2_draft.py). We did not observe this second failure in the load run.

## Making room without losing the answer

The [packer](../models/inkling2/pack) lays the experts out in the order the kernels consume them. We keep their NVFP4 codes. For the dense matrices we tested several widths against the maker's reference calculations. In our layer tests the output projection accounted for 57% of the squared error at equal bit widths. We spent the extra bit there. The 8/9-bit layout brings about 33.7 MB of dense data per layer and card down to 26.2 MB.

In a separate whole-model precision test we fed the same 5,124 token positions of a public opinion through all 48 layers on an RTX 3090. We counted positions where the highest-scoring next token differed from the maker's FP32 calculation. This tests the numerics on one fixed text. It does not score the quality of an answer.

| Precision test | Different choices |
| --- | ---: |
| Maker's BF16 calculation | 157 |
| 11-bit dense weights and half-precision attention history | 116 |
| 11-bit dense weights and simulated 8-bit history | 131 |
| Both dense matrices rounded to 8 bits, 8-bit history | 139 |
| Calibrated 8/9-bit matrices and actual 8-bit history | 142 |

The extra bit did not win on that one count. We chose it on the layer errors and tested the server with those calibrated files. [RUNNING.md](../RUNNING.md) explains how to obtain those exact files and how to experiment with the rounding.

The eight global layers keep keys and values in 8 bits, taking 144 bytes where they took 256. With a separate loop for those keys on the middle board, a writing layer behind 131,064 positions went from 212 to 101 µs. We tested the cheaper alternatives before deciding to keep eight bits.

- Averaging keys gave median errors of 14 to 40% per row. Keeping fewer directions gave medians of 2.0 to 8.5%. To collect 99% of the attention weight we needed 42 to 84% of the keys. We could not safely omit the rest.
- On unseen text in the eight-layer CPU test, median error was 0.000471 for BF16, 0.00330 for a 112-byte layout with variable bit widths and 0.0135 for 112 channels. Seven bits also failed on the worst row. On a V100 we split eight bits across two four-bit planes and read the low plane selectively. We could allow 13 of 640 rows to fall outside tolerance. At a 0.3% cutoff 622 failed. Keeping the latest 1,024 keys exact and using a 0.1% cutoff brought that to 247.
- We set aside more copies of busy experts, shorter scale codes and using all twelve cards for the same layer. They would add memory, change precision or put more traffic on the links between boards. We removed redundant unpacked copies where the reader does not need them.

## Keeping a conversation going

The [store](../caching/inkling2_store) saves state at prompt and turn boundaries, at intervals of 16,384 tokens and where prefixes part or the client asks for a mark. An early three-layer test recovered 377 of 408 tokens after other chats took the seat. We tested the store with 19 deliberately faulty versions. Reserving 96 GiB on the host lets it keep more than a copy of the history already on the cards. We allow eight turns to run at once.

A short follow-up can go through the writing path four known tokens at a time. On twelve cards a round took 3.8 ms. Over 62 prompts the cost caught up with reading a 64-row chunk at about 56 to 70 new tokens. We kept a cutoff of 80. Rounds of eight would need a different list. For larger reads we let prompt work proceed alongside writers and give the inter-board transfer priority over copying a conversation out. The public benchmark includes a read alongside an active writer and a return after losing a seat.

We also removed a 0.66-second delay allocating the opening row of a short chat. At startup we staggered the work of pinning host memory and loading weights. In one earlier twelve-card start the weights waited 58.7 seconds just for the driver to allocate space. Spreading the files over more drives could shorten startup again. We did not test that configuration.

## Outside the measured release

Two late experiments illustrate why we kept the measured version intact. A shorter second expert multiplication saved 4 / 9 / 10 µs per launch of ten half-layers on a middle-group card at the power limit. It still needed a board test. A separate draft-step kernel took a block from 714.2 to 648.7 µs over 30 laps at 5,120 positions on one output-group card playing all four parts. It still needed to demonstrate the gain across real links. Neither experiment contributes to the published speeds.
