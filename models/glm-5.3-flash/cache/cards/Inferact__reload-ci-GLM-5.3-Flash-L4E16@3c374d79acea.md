---
license: mit
base_model: zai-org/GLM-5.3-Flash
tags:
- vllm
- ci
- test-checkpoint
---

# reload-ci-GLM-5.3-Flash-L4E16

Small cut of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)@`46a050bec13002ad29ee795c16e61cf4fa3c4a9c` for vLLM weight-reload CI (`tests/model_executor/model_loader/test_reload_refit.py`). Not for inference quality.

Real tensor names, dtypes, quantization layout and values from the source; only layers/experts removed.

## Cut

- Layers kept: first 4
- MTP layers kept: 1
- Experts: 16 of 288 routed experts per MoE layer

Config changes vs. source:

- `text_config.indexer_types`: per-layer list truncated/remapped to the kept layers (`["full", "full", "full", "full"]`)
- `text_config.layer_types`: per-layer list truncated/remapped to the kept layers (`["linear_attention", "linear_attention", "linear_attention", "deepseek_sparse_attention"]`)
- `text_config.linear_attn_config.full_attn_layers`: per-layer list truncated/remapped to the kept layers (`[3]`)
- `text_config.linear_attn_config.kda_layers`: per-layer list truncated/remapped to the kept layers (`[0, 1, 2]`)
- `text_config.mlp_layer_types`: per-layer list truncated/remapped to the kept layers (`["dense", "dense", "dense", "sparse"]`)
- `text_config.n_routed_experts`: 288 -> 16
- `text_config.num_hidden_layers`: 45 -> 4
- `quantization_config`: per-layer include/exclude lists pruned to the kept layers

`README.json` records the source revision and cut parameters.

## License

Distributed under the source model's license; `LICENSE` copied verbatim from zai-org/GLM-5.3-Flash@`46a050bec1`.
