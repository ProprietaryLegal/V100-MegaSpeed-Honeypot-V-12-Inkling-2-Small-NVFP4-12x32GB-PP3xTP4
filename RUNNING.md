# Run Inkling 2 Small on twelve V100s

We tested this configuration on one x86-64 Linux machine. The engine serves text. It listens on the loopback interface, with no authentication or TLS. Keep it on a trusted machine. The model is subject to [Thinking Machines Lab's Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy).

## Before starting

- Use twelve idle Tesla V100-SXM2-32GB cards arranged as three groups of four. Each group needs a full NVLink mesh. Check with `nvidia-smi topo -m`. The order of the groups is the order in which the model runs.
- Leave at least 130 GiB of host memory available at startup. The engine locks 96 GiB for conversations. Use storage with Linux direct I/O and support for symbolic links. The converted files occupy 354,036,729,041 bytes, before the environment, build and caches. We recommend 400 GB free for the standard installation.
- Install the NVIDIA driver, the CUDA 12.4 toolkit with `nvcc`, `cuobjdump` and `nvdisasm`, GCC and G++ 13, Git, Python 3.12, Bash and [uv](https://docs.astral.sh/uv/). We compile with CUDA 12.4 and use the CUDA 12.8 PyTorch wheel in [requirements.txt](requirements.txt). The driver must support that runtime. The build checks that the wheel includes Volta code.
- Choose an absolute data directory outside the checkout. By default the scripts use `$HOME/.local/share/inkling2-volta` or the corresponding XDG data directory. Use a directory owned by your account. The server needs a short local path for its Unix socket.

## Choose the devices

Run these in a Bash shell. The UUIDs printed by your system stay on your machine.

```bash
nvidia-smi -L
nvidia-smi topo -m
```

Set `CUDA_VISIBLE_DEVICES` to the twelve full GPU UUIDs, comma-separated, with the four members of each group together. Group zero handles the input, group one keeps its dense matrices open for reading, and group two scores the output. A scheduler that has verified the physical card order can supply PCI bus ordinals. The scripts check the model, number, available memory and NVLink connections of the selected cards. They never stop another service or change hardware settings.

If the toolkit, data directory or loopback port needs to change, export `CUDA_HOME`, `INKLING_HOME` or `INKLING_PORT` respectively. Keep these settings in the same shell for every step.

## Install and check

From the root of the clone run `scripts/install.sh`. The individual steps are below. Use them to continue at the step that failed.

```bash
scripts/check.sh --hardware
scripts/build.sh
scripts/model.sh
scripts/test.sh
scripts/start.sh
scripts/check.sh
```

1. The hardware check requires an unused loopback port and idle cards.
2. The build creates a Python environment, builds the serving libraries and keeps the compiler logs in the data directory. `CORES` controls the number of simultaneous compiler jobs.
3. The downloader gets the tokenizer, chat format and public integration test, then the [model files](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-Inkling-2-Small-NVFP4-12x32GB-PP3xTP4). It verifies SHA-256 against [the release manifest](config/weights.sha256). If interrupted, rerun the command. A completed file with the wrong digest stops the download. Inspect or move that file before continuing. To verify a complete installation offline run `scripts/model.sh --verify`.
4. The local suite builds its test libraries, including deliberately broken variants. It covers the runner, conversation store, prompt handling, scheduling and HTTP behavior. The thread test uses ThreadSanitizer and requires permission to run a child with `setarch -R`. Research tests also need a GPU or reference tensors. In particular, `caching/tests/test_inkling2_store_cards.py` exercises intentionally faulty GPU kernels on a dedicated test card. We keep it separate from the installer's CPU tests. The live test in step six is essential.
5. `scripts/start.sh --dry` checks the file inventory and prints the memory plan without starting the server. A real start loads the cards and checks the model against the maker's test before opening the endpoint. The log is `run/server.log` under the data directory.
6. The live check reads the model list, asks for a streaming completion, checks its words against the reference and makes a separate chat request.

## Send a request

```bash
curl --fail-with-body "http://127.0.0.1:${INKLING_PORT:-18046}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-small","messages":[{"role":"user","content":"Explain in one sentence why the sky is usually blue."}],"temperature":0,"max_tokens":64,"reasoning_effort":"none"}'
```

The server also handles `/v1/completions` and `/v1/messages`. We implement the request forms in [the web server](models/inkling2/server/web.py). A compatible route does not imply every feature of an external API.

## Measure and stop

Use an otherwise idle server. `scripts/bench.sh` gets the published Title 28 text, checks its checksum and runs writing, cold reads, follow-ups, concurrent chats, work alongside an active chat and a return from host memory. Each invocation creates a fresh results directory. For the reading section alone use `scripts/bench.sh reads`. Use the full sequence for the published conditions.

Run `scripts/stop.sh` to release the cards. Pending answers have up to ten seconds to finish. Longer answers can be cut off. It checks the identity of the process recorded for this installation before sending a termination signal. After a failure, inspect the server log and the driver's error log before restarting. A driver fault warrants checking every card.

## Troubleshooting

If a library fails to build or load, find its name in [LLM-README.md](LLM-README.md). The guide lists the source files, required layout and checks for each kernel. If the download stops, inspect the named file and its checksum before resuming. If startup stops, read the first error in `run/server.log` under the data directory.

## Convert from the original checkpoint

Use a separate data directory. Run the hardware and build steps, then `scripts/convert.sh` in place of `scripts/model.sh`. Allow roughly 1 TB for the checkpoint, converted files, the converter's 150 GB reserve and working space. The script pins [btbtyler09's NVFP4 release](https://huggingface.co/btbtyler09/Inkling-2-Small-NVFP4/tree/b3ad9efcc3821a212aa3a87ee33fc96aa94465bf), cuts the base files on the CPU and checks them against the same manifest. It downloads the calibrated 8- and 9-bit files and the four ranking shards used by the measured build. Continue with the tests and startup.

For a separate experiment, `scripts/round.sh` takes a new absolute output directory. It reads the base pack on one visible GPU and collects input statistics one layer at a time. It needs the distribution copies of Python 3.12's argparse module, ISO currency codes and Git 2.4x release notes used by [the corpus program](tools/rounding/learn_text.py). The other input is Title 28. [The rounding program](tools/rounding/learn.py) compensates for earlier rounding errors before choosing the next weights. [The packer](models/inkling2/pack/lay.py) lays them out for the kernels and checks that the values open correctly.

This experiment does not overwrite the serving pack. Local corpus versions, device arithmetic and how the layers are grouped can change the bytes. We have not established that a fresh calibration reproduces the published SHA-256 digests. Use the published files to run the measured configuration.
