# V100 Megaspeed Honeypot V-12: Inkling 2 Small on twelve Tesla V100s

![V100 Megaspeed Honeypot V-12, Inkling 2 Small on twelve V100s: at 128K it reads 11,070 tokens a second, writes 383 on code in one chat and 788 in four, and begins to answer a next turn after 0.28 seconds](docs/img/banner.png)

Nick Mermiges, Esq., [PLI Labs](https://proprietarylegal.com/labs.html)

[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) on three boards of four used 32 GB Tesla V100s. We built the engine, the CUDA kernels and the text server here. A chat can have 425,000 tokens, up to eight run at once, and it answers requests in the forms of OpenAI and Anthropic. Text only.

## Run it

Set `CUDA_VISIBLE_DEVICES` to the full UUIDs of the twelve cards, [board by board](RUNNING.md#choose-the-devices). Then:

```bash
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4.git honeypot-v-12-inkling
cd honeypot-v-12-inkling
scripts/install.sh
```

It builds the kernels, downloads [the weights](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4) (354 GB), checks every file, runs the local tests, starts the server on 127.0.0.1:18046 and asks it two questions. [Each step, settings, and what to do when something fails](RUNNING.md).

You need twelve V100-SXM2 32 GB on three NVLink boards of four, 130 GiB of free memory at the start, 400 GB of disk, x86-64 Linux, Python 3.12, uv, CUDA 12.4, GCC 13, and a driver that runs CUDA 12.8 programs.

<a id="measurements"></a>
## Speed

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 4,904 | 510 | 277 | 0.21 s |
| 61K | 11,800 | 332 | 268 | 5.21 s |
| 128K | 11,070 | 383 | 256 | 11.6 s |
| 252K | 9,236 | 290 | 233 | 27.3 s |

Tokens a second, one chat, temperature 0, 185 to 200 W a card, December 26, 2026. Four chats of 128K write 788 of code together (December 29). In a chat of 128K a next turn of 877 tokens begins after 0.28 s. [Every figure, and how it was measured](docs/details.md#measurements).

It puts the same word first as the maker's FP32 calculation at 97.2 % of the places of one text. [How close we came](docs/details.md#how-close-we-came).

## Good to know

- A load test stopped after 38 minutes: a writer could overwrite data that a slower reader still needed. We repaired that and ran half an hour of stress on every board, but not the full hour again. [More](docs/details.md#load-test).
- Of the speeds, only those of several chats on code were measured after the repair.
- We tested one machine. No login and no TLS: keep it on a trusted host.

## More

[Details](docs/details.md) · [Design](docs/design.md) · [What worked and what lost time](docs/what-worked.md) · [Porting a kernel](LLM-README.md) · [Changes](CHANGELOG.md)

## Credits and licence

Our code is [Apache-2.0](LICENSE). Thinking Machines Lab released Inkling 2 Small under Apache-2.0; its [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy) applies. We use [btbtyler09's NVFP4 derivative](https://huggingface.co/btbtyler09/Inkling-2-Small-NVFP4/tree/b3ad9efcc3821a212aa3a87ee33fc96aa94465bf). Our expert kernels build on [vLLM](https://github.com/vllm-project/vllm) and [v100-skinny](https://github.com/dnv2003/v100-skinny), and for attention, shuffles and draft steps we studied [1CatAI's Apache-2.0 code](https://github.com/1CatAI/1CatRT/tree/2e4c060). Every source and its terms: [CREDITS.md](CREDITS.md), [NOTICE](NOTICE).
