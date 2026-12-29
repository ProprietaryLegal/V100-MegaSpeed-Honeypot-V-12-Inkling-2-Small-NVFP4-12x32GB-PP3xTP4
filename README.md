# V100 Megaspeed Honeypot V-12: Inkling 2 Small on twelve Tesla V100s

![V100 Megaspeed Honeypot V-12, Inkling 2 Small on twelve V100s: at 128K it reads 11,070 tokens a second, writes 383 on code in one chat and 788 in four, and begins to answer a next turn after 0.28 seconds](docs/img/banner.png)

Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

The number is the number of cards. Until December 28, 2026 this build was called **Volta 12X AmPLIfy**. Old links lead here.

We serve [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) on twelve 32 GB Tesla V100-SXM2 cards. We built the engine, the CUDA kernels and the text server here. Download [the model files](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) ready for this layout or [convert the NVFP4 checkpoint](RUNNING.md#convert-from-the-original-checkpoint).

On a new 128,000-token prompt, we waited **11.56 seconds** on average for the answer to begin. Adding 877 tokens to a chat of that size took **0.279 seconds** on average. At an opening length of 127,642 tokens, one chat wrote **383.0 tokens per second on code** and **277.0 on legal text** at temperature zero, and four chats wrote **788.5 together** on code. The [measurements](#measurements) give the run counts, clocks and power settings.

[Run it](RUNNING.md) · [Design](docs/design.md) · [What worked and what lost time](docs/what-worked.md) · [Credits](CREDITS.md) · [Changes](CHANGELOG.md)

## Run it

Use an x86-64 Linux host with three NVLink groups of four V100s, at least 130 GiB of host memory available at startup and about 400 GB free on disk. We use Python 3.12, uv, CUDA 12.4, GCC 13 and a driver that supports the CUDA 12.8 runtime.

Read the [requirements and device order](RUNNING.md#before-starting). Set `CUDA_VISIBLE_DEVICES` in the shell to the twelve full GPU UUIDs in that order. Then run

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4.git honeypot-v-12-inkling
cd honeypot-v-12-inkling
scripts/install.sh
```

The script checks for idle cards, builds the kernels, downloads and verifies the weights, runs the local tests, starts the server and checks two HTTP requests. It listens at `http://127.0.0.1:18046` by default.

```bash
curl --fail-with-body http://127.0.0.1:18046/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-small","messages":[{"role":"user","content":"Explain in one sentence why the sky is usually blue."}],"temperature":0,"max_tokens":64,"reasoning_effort":"none"}'
```

Run `scripts/bench.sh` to measure the server and `scripts/stop.sh` to stop it. [RUNNING.md](RUNNING.md) gives the individual steps, data paths and options. For kernel changes and troubleshooting see [LLM-README.md](LLM-README.md).

## Measurements

We measured one running server over loopback HTTP on December 26, 2026, before [two repairs to the drafter](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4/blob/main/docs/what-worked.md#a-reader-could-miss-a-layer). It had twelve 32 GB Tesla V100-SXM2 cards. Each of the three groups had four cards linked by NVLink. The input group ran at a power limit of 185 W per card and a memory clock of 1,053 MHz. The middle group ran at 185 W and 877 MHz. The output group ran at 200 W and 1,053 MHz. The groups communicate across PCIe. The several chats on code followed on December 29, on the same cards and settings, with both repairs in.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/context-dark.svg">
  <img alt="Tokens per second by context: reading a new prompt from 1K to 420K tokens, and writing code, reasoning, legal text and prose from 1K to 252K" src="docs/img/context-light.svg" width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Inkling writing speed on code and legal text by opening length, and seconds to the first token for a new prompt" src="docs/img/speed-light.svg" width="880">
</picture>

### One chat

We report mean output tokens per second after the opening piece of the streamed answer. We divide the tokens after that piece by the time from that piece to the last. Each cell covers two questions with a limit of 500 output tokens apiece. Reasoning was on for the reasoning column alone. At 1,024 tokens each question began a new chat. For longer contexts we continued a chat with the opening length shown, using a separate chat for reasoning. The context grew with the answers.

| Opening tokens | Temperature | Prose | Law | Code | Reasoning |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 0 | 277.2 | 327.0 | 509.9 | 413.7 |
| 1,024 | 1 | 274.9 | 327.0 | 488.6 | 387.1 |
| 61,440 | 0 | 267.6 | 296.6 | 332.1 | 360.8 |
| 61,440 | 1 | 256.7 | 282.6 | 302.7 | 346.5 |
| 127,642 | 0 | 256.2 | 277.0 | 383.0 | 370.2 |
| 127,642 | 1 | 242.4 | 281.1 | 313.8 | 347.9 |
| 251,893 | 0 | 232.9 | 271.4 | 289.6 | 321.1 |
| 251,893 | 1 | 218.1 | 250.5 | 290.5 | 320.2 |

### Several chats

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chats-dark.svg">
  <img alt="Combined speed of one to four chats writing code and seconds to answer a follow-up" src="docs/img/chats-light.svg" width="880">
</picture>

Every chat got its own coding task at temperature zero: a Python class with unit tests, a SQL schema with queries, a Python script and a Rust function. After reading together, the chats wrote at the same time. The combined figure is the mean of the sums of the individual writing rates in each run. It excludes prompt time. Each chat writes all 768 tokens, also when its answer would have ended sooner.

| Opening tokens each | Chats | Output each | Runs | Mean per chat | Combined |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 1 | 768 | 2 | 508.2 | 508.2 |
| 1,024 | 2 | 768 | 2 | 384.4 | 768.8 |
| 1,024 | 3 | 768 | 2 | 291.5 | 874.4 |
| 1,024 | 4 | 768 | 2 | 227.7 | 910.7 |
| 127,642 | 1 | 768 | 2 | 410.2 | 410.2 |
| 127,642 | 2 | 768 | 2 | 332.3 | 664.6 |
| 127,642 | 3 | 768 | 2 | 261.8 | 785.4 |
| 127,642 | 4 | 768 | 2 | 197.1 | 788.5 |

#### On legal text

We ran the same trial on December 26 with legal writing prompts. Four chats of 127,642 tokens, repeated once on December 29, wrote 572.9 together. The six-chat trial continued six of the eight chats just measured. Each of those two sizes had only one run per opening length.

| Opening tokens each | Chats | Output each | Runs | Mean per chat | Combined |
| --- | --- | --- | --- | --- | --- |
| 1,024 | 1 | 768 | 2 | 348.7 | 348.7 |
| 1,024 | 2 | 768 | 2 | 256.8 | 513.6 |
| 1,024 | 3 | 768 | 2 | 220.6 | 661.7 |
| 1,024 | 4 | 768 | 2 | 180.4 | 721.5 |
| 1,024 | 6 | 384 | 1 | 113.9 | 683.1 |
| 1,024 | 8 | 384 | 1 | 79.5 | 635.8 |
| 61,440 | 6 | 384 | 1 | 107.7 | 646.4 |
| 61,440 | 8 | 384 | 1 | 128.5 | 1,028.0 |
| 127,642 | 1 | 768 | 2 | 299.8 | 299.8 |
| 127,642 | 2 | 768 | 2 | 232.1 | 464.3 |
| 127,642 | 3 | 768 | 2 | 182.6 | 547.9 |
| 127,642 | 4 | 768 | 2 | 138.6 | 554.5 |

### Reading a new prompt

We used the public text of Title 28 of the United States Code. No part of the prompt was reused from an earlier chat. We timed from sending the request until the response began. The speed column gives the mean of prompt length divided by that wait in each run.

| Prompt tokens | Runs | Seconds to opening token | Tokens per second |
| --- | --- | --- | --- |
| 1,024 | 2 | 0.21 | 4,904 |
| 16,384 | 2 | 1.50 | 10,938 |
| 61,440 | 2 | 5.21 | 11,800 |
| 94,208 | 2 | 8.03 | 11,733 |
| 127,642 | 2 | 11.55 | 11,047 |
| 128,000 | 3 | 11.56 | 11,070 |
| 251,893 | 2 | 27.28 | 9,236 |
| 420,387 | 2 | 56.44 | 7,448 |

### Continuing a chat

We continued three chats that opened with 128,000 tokens. Over three trials each, a follow-up of 877 new tokens took 0.279 seconds to begin answering and one of 4,181 took 0.807 seconds.

In a separate trial with two other chats writing, the 877-token follow-up took 0.375 seconds while the chat was on the cards and 0.475 seconds after eight other chats took the seats. We restored the conversation from host memory and read 880 tokens in that return.

### How close we came

We compared the highest-scoring next token at 5,124 positions in one public court opinion. In a separate test through all 48 layers on an RTX 3090, the calibrated 8- and 9-bit weights with 8-bit attention history agreed with the maker’s FP32 calculation at **97.23%** of positions. They differed at 142 positions. The maker’s BF16 calculation differed from its FP32 result at 157 of the same 5,124 positions. This measures numerical agreement on one text. It does not measure the quality of legal advice.

We checked 68,142 output positions from 93 benchmark texts against a separate evaluation of the model. The token differed at 944 positions. Nine fell more than 1.5 score units behind the best choice. At each of those nine, changing how the reference engine split up the input put the emitted token back within tolerance. That met our acceptance rule. The check cannot rule out an error at those nine positions.

### Load test

After we measured the speeds above, the server stopped 38 minutes into a planned hour of heavy use. A writer could overwrite data before a slower reader had finished with it. We gave each layer and each drafting step its own space. We then ran a 14-layer stress test for about 30 minutes on each of the three four-card boards at the same time. All three finished without a failure. We did not repeat the full hour. Of the speed tables, only the several chats on code were measured after the repairs, on December 29.

## Where the gains came from

Our V100s have no native NVFP4 instruction. We rearranged the expert weights so the cards can turn them into half-precision inputs as they work. We cut the time spent waiting between layers, made the drafter cheaper and let long chats leave the cards and come back from host memory. The server uses the same settings as the timed run. We left private chat counts out of this release. The benchmark uses published text and prompts in the code. Some improvements vanished when we went from one card to four. [The development measurements](docs/what-worked.md) cover both the changes that shipped and the ones we dropped.

## Limits and checks

This build serves text only. We tested one machine. Each chat can use up to 425,000 tokens including its answer. Up to eight turns can run at once, sharing 1,398,080 token positions on the cards. The server has no user authentication or TLS. Keep it on a trusted host.

We built the serving libraries from a fresh public clone. Without signing in, we downloaded all 594 model files from Hugging Face into an empty model directory. Every SHA-256 checksum matched. The dry start and all 369 CPU tests passed.

We also converted all 48 layers, the embeddings, the output head and the drafter from a local copy of the NVFP4 checkpoint. With the published calibration files and index, all 594 model files matched the SHA-256 manifest.

For the twelve-card test we used a clean checkout and local copies of the model files. We checked a streamed answer against the reference, received a chat reply and stopped the server cleanly. In 35 of 36 answers, the model included the requested section number or passage from Title 28.

We ran the installation steps separately and have not repeated the full calibration from scratch or tested the full server on another machine.

## License

Our code is [Apache-2.0](LICENSE). Read [NOTICE](NOTICE) and [CREDITS.md](CREDITS.md) for the third-party code and its terms. Thinking Machines Lab released Inkling 2 Small under Apache-2.0. We use [btbtyler09's NVFP4 derivative](https://huggingface.co/btbtyler09/Inkling-2-Small-NVFP4/tree/b3ad9efcc3821a212aa3a87ee33fc96aa94465bf). Thinking Machines Lab's [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy) applies.
