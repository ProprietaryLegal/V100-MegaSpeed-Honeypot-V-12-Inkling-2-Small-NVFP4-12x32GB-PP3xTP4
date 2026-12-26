# Credits

We built the text server, split the model across three boards, wrote the serving and checking code, adapted the kernels to Inkling 2 Small, calibrated the dense matrices and measured the result.

## Model and reference

- [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Small) released Inkling 2 Small, its tokenizer and its draft model. The model license is Apache-2.0. The [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy) applies to this derivative.
- [btbtyler09](https://huggingface.co/btbtyler09/Inkling-2-Small-NVFP4/tree/b3ad9efcc3821a212aa3a87ee33fc96aa94465bf) published the NVFP4 checkpoint we start from. We rearrange the expert values for Volta and prepare the remaining text weights, including the 8- and 9-bit matrices, for this server.
- [Hugging Face Transformers](https://github.com/huggingface/transformers/blob/f49b28caecaa62d8ada68f639d06aad8b2aea7b6/tests/models/inkling2/test_modeling_inkling2.py) supplies the public integration test used at startup. We download the pinned test as data, check its digest and read its expected completion. The reference programs use the model implementation from that revision.
- [vLLM](https://github.com/vllm-project/vllm) provides the Apache-2.0 PyTorch filter in `models/inkling2/tests/vllm_filter.py`. We extracted two functions from the top-k and top-p sampler to check which tokens the server keeps.
- We used the method of [Frantar et al., GPTQ](https://arxiv.org/abs/2210.17323) to compensate for rounding errors in a row of weights. The implementation in `tools/rounding` is ours.

## Kernel sources

- The grouped Volta expert code and four-bit decoding in [vLLM](https://github.com/vllm-project/vllm) and [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) underlie our expert kernels. We changed the order of the bits and tiles, adapted the multiplies to this model and used a separate template to test the layout. See `decode/kernels/inkling2_experts`, `prefill/kernels/inkling2_read_experts`, `models/inkling2/pack/tiles.py` and `research/template-experts`. The Apache-2.0 headers and [MIT notice](LICENSES/MIT-v100-skinny.txt) are included.
- We studied [1CatAI's Apache-2.0 v1.6.1 code](https://github.com/1CatAI/1Cat-vLLM/tree/2e4c060) for attention, warp shuffles and draft steps on Volta. The source comments identify the particular operations. This server runs independently of vLLM.
- [NVIDIA CUDA](https://developer.nvidia.com/cuda-toolkit) and [PyTorch](https://pytorch.org/) provide the toolkit and tensor runtime. See [requirements.txt](requirements.txt) for the Python dependencies.

## Benchmark text

The [Government Publishing Office](https://www.govinfo.gov/content/pkg/USCODE-2023-title28/html/USCODE-2023-title28.htm) publishes Title 28 of the United States Code. The benchmark extracts the text from that edition and verifies its checksum before use.
