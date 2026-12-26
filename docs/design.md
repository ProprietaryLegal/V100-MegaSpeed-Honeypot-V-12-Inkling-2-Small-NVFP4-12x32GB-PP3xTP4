# How we serve Inkling 2 Small

## One answer crosses three boards

We use twelve 32 GB Tesla V100-SXM2 cards. A board has four cards joined by NVLink. Each board handles a consecutive group of layers. Inside a board all four cards work on a layer together. This is the meaning of PP3×TP4 in the build name.

| Stage | Layers, numbered from zero | Other work |
| --- | --- | --- |
| 0 | 0–16 | Look up the input tokens |
| 1 | 17–32 | Keep the dense matrices open for prompt reads |
| 2 | 33–47 | Score possible next tokens and check draft words |

The stages send activations across boards. A transfer that has to go through host memory uses a separate buffer for the handoff. The receiving stage waits for the signal that its bytes are ready. The programs are in [links/kernels](../links/kernels).

## Keeping the model and chats on the cards

The base pack has four slices per layer. The experts keep the source checkpoint's four-bit codes and scales in an order the Volta kernels can use. The V100 has no native NVFP4 instruction. Our kernels turn the codes into operands for its half-precision tensor operations.

The serving directory replaces the dense files with matrices rounded to 8 bits for the wide projection and 9 for the output projection. It shares the experts, embeddings, output head and drafter with the base pack. Four small ranking files let us narrow the candidates before scoring them in full. They belong beside the serving files. The release checks them separately because the engine's original weight index does not cover them.

The attention layers that can see the entire history store keys and values in 8 bits. This leaves room to keep longer conversations. We allow up to eight active turns, with a limit of 425,000 tokens for the prompt and its answer together. The cards share space for 1,398,080 token positions across those turns. Eight conversations cannot all use the individual maximum at once.

The server reserves 96 GiB of page-locked host memory for conversation state. When a conversation leaves a seat, the store can bring it back without reading the entire prompt again. It operates in memory for the life of this process. Treat it and the server logs as sensitive. Run on a trusted machine.

## Reading and writing

The engine breaks a long prompt into chunks of up to 4,096 tokens. A turn with at most 80 new tokens can go through the writing path. That avoids setting up a large prompt read for a short addition.

When writing, the model's drafter proposes several words. The target model checks them. The server advances by the accepted prefix and the word the target chose. Recorded CUDA graphs and lists of operations reduce how often the host must arrange work for the next layer. The build step runs [trim.py](../decode/kernels/inkling2_stage/trim.py) on the stage library. It removes tensor operations whose rows the list never reads. The build is tied to the specified CUDA toolchain.

## What opens the server

Before it listens, the engine runs the public text integration test. The pinned tokenizer must turn that prompt into 24 tokens and the test completion into 30. We compared the maker's FP32 and BF16 calculations at each position. The tolerance is the largest difference between their scores for a common top-five candidate at that position.

At positions 25 and 27, two candidates fell within that tolerance. At all other positions only one qualified. We kept those choices in [the startup check](../models/inkling2/house/first_words.py). If the answer takes an accepted alternate, the check ends there. The next scores in the reference depend on the original prefix. A word outside the accepted set fails startup. The smoke test repeats the check through the HTTP endpoint and also requests a chat response.

## Where to look

- [Model shapes and cuts](../models/inkling2/shape.py) define the geometry.
- [The serving table](../models/inkling2/libraries.toml) lists sources and build flags.
- [The runner](../models/inkling2/run) drives the three stages. [The store](../caching/inkling2_store) manages seats and history.
- [The product](../models/inkling2/house/product.py) computes the memory plan. [The web server](../models/inkling2/server) translates requests to and from the engine.
- [Running and checking the build](../RUNNING.md) gives the commands and the limits of our tests.
