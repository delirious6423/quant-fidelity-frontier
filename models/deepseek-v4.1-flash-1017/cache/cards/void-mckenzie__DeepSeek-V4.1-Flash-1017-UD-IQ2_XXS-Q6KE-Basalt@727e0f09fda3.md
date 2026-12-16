---
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- unsloth/DeepSeek-V4.1-Flash-1017-GGUF
base_model_relation: quantized
license: mit
tags:
- basalt
- moe
- deepseek
- iq2-xxs
- q6-k
library_name: basalt
---

# DeepSeek-V4.1-Flash-1017 UD-IQ2_XXS — Basalt pack (Q6_K engram)

Self-converted `.basalt` model file for [Basalt](https://github.com/jesdga95/basalt) (local inference on NVIDIA Blackwell, sm_120): Unsloth's **UD-IQ2_XXS** quantization of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) with the **Q6_K Engram table** (`Q6KE`) stamped in as shard 6 of 6, plus the vision projector and DSpark drafter.

| pack | Engram table | size | sha256 |
|---|---|---:|---|
| `DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-Q6KE.basalt` | Q6_K, 150.2 GiB | 313.1 GiB (336,159,163,025 B) | `441a0db95d16ea650de01ef975d2bd06d7f1469ab1860a3d620998b5ee2e694b` |

## What's inside

- **Experts:** UD-IQ2_XXS routed experts from Unsloth's GGUF, stored in the pack's `experts` section, layout v5 (384 experts per layer, 40 layers).
- **Engram:** `per_layer_token_embd.weight` in the `engram` section as 768,022,850 rows × 256 values of **Q6_K** (210 B/row, 161,284,798,500 B = 150.2 GiB). It is streamed from disk by default.
- **Dense / GGUF:** projections Q6_K/Q8_0, token embedding Q8_0, output head Q6_K; norms, hyper-connection weights, sinks and router biases in F32; compressor and indexer tensors in BF16.
- **Vision / drafter:** `mmproj-BF16.gguf` as `vision/mmproj` and the DSpark drafter as `dspark/gguf`.
- **Tokenizer:** byte-level BPE (`joyai-llm`) and chat template from the Unsloth 1017 GGUF.

## Provenance

Built from [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) `UD-IQ2_XXS` shards 1–5 with the `engram/` **Q6_K** table stamped as shard 6 of 6 (`set_split.py`), plus `mmproj-BF16.gguf` and the DSpark drafter.

## Running

```sh
basalt serve --model DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-Q6KE.basalt \
  --gpu 0,1 --gpu-mode peer --kv fp8 --max-context 614400 --max-running 2 --vision dynamic
```

- `--kv fp8` is DeepSeek's default in Basalt: FP8 window rows, FP4 compressed rows and index keys, rounded as the model's reference (`act_quant` / `fp4_act_quant`, 920 B/position). `--kv fp16` keeps the unrounded values (3,200 B/position).
- Native context 1,024–1,048,576; `--max-context 614400` with 2 slots. DeepSeek does not take `--resident-experts` or `--kv int8` (qwen4exp-only).
- DSpark drafts by default from the embedded drafter; `--vision dynamic` enables images on the OpenAI and Anthropic API surfaces.
- The newer 1214 pack is at [void-mckenzie/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-MXFP8E-Basalt](https://huggingface.co/void-mckenzie/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-MXFP8E-Basalt).

## License

MIT, inherited from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
