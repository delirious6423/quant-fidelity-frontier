---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
- vllm
- ci
- test-checkpoint
---

# reload-ci-DeepSeek-V4.1-Flash-L22E16

Small cut of [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)@`314113f8a7dadb388215396ba5fbee2c610a04d6` for vLLM weight-reload CI (`tests/model_executor/model_loader/test_reload_refit.py`). Not for inference quality.

Real tensor names, dtypes, quantization layout and values from the source; only layers/experts removed.

## Cut

- Layers kept: first 22
- MTP layers kept: 3
- Experts: 16 of 384 routed experts per MoE layer
- engram_vocab_size 16000000 -> 4096: each prime-sized hash table keeps its first rows (layout of EngramLayout)
- DSpark MTP routed experts 128 -> 16

Config changes vs. source:

- `text_config.compress_ratios`: per-layer list truncated/remapped to the kept layers (`[0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0]`)
- `text_config.dspark_n_routed_experts`: 128 -> 16
- `text_config.dspark_target_layer_ids`: per-layer list truncated/remapped to the kept layers (`[19, 20, 21]`)
- `text_config.engram_num_embeddings`: per-layer list truncated/remapped to the kept layers (`[100776, 105808]`)
- `text_config.engram_vocab_size`: 16000000 -> 4096
- `text_config.index_source_layer_ids`: per-layer list truncated/remapped to the kept layers (`[2, 8, 14, 20]`)
- `text_config.n_routed_experts`: 384 -> 16
- `text_config.num_hidden_layers`: 40 -> 22

`README.json` records the source revision and cut parameters.

## License

Distributed under the source model's license; `LICENSE` copied verbatim from deepseek-ai/DeepSeek-V4.1-Flash@`314113f8a7`.
