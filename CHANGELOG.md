# Release history

## January 1, 2027: a shorter front page

The front page says what the build is, how to run it and how fast it is. Everything else of it, in the same words, is in [docs/details.md](docs/details.md). Seven comments in the sources now point to [CREDITS.md](CREDITS.md#kernel-sources) for the server we studied. The engine is the same.

## December 29, 2026: several chats on code

The [measurements](docs/details.md#several-chats) now show one to four chats writing code: four chats of 127,642 tokens write 788.5 tokens per second together. The legal figures follow it. The head picture and the chart show the code figures. The engine is the same.

## December 28, 2026: new name

This build is now the **V100 Megaspeed Honeypot V-12**; the number is the number of cards. It was called Volta 12X AmPLIfy. GitHub and Hugging Face lead old links, clones and downloads to the new addresses. The code, the settings and the model files are the same.

## December 2026

We built a text server for Inkling 2 Small on three NVLink groups of four Tesla V100-SXM2 cards. This release includes the engine, CUDA kernels, model downloader and converter, calibration programs, local tests, live checks and HTTP benchmark.

We use the checkpoint's NVFP4 expert codes, calibrated 8- and 9-bit dense matrices, 8-bit global attention history and a separate ranking pass over candidate tokens. We added the drafter, overlapping work across stages and a host memory store for returning conversations.

[What worked](docs/what-worked.md) records the development measurements and the changes we set aside. The [details](docs/details.md#measurements) give the speeds and conditions we measured before the repairs. A load test stopped after 38 minutes. We changed how the drafter stores intermediate results so that a writer cannot overwrite them while a slower reader still needs them.
