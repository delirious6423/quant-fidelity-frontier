---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: vllm
inference: false
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- compressed-tensors
- int4
- fp8
- gptq
- vllm
---

# Qwen3.8-27B-INT4-FP8-GPTQ-G64

English | [日本語](README.ja.md)

A mixed INT4/FP8 quantization of Qwen3.8-27B. It keeps the layer plan of
[InfiniCloud/Qwen3.8-27B-NVFP4-FP8-GPTQ](https://huggingface.co/InfiniCloud/Qwen3.8-27B-NVFP4-FP8-GPTQ) and replaces the NVFP4 layers
with weight-only INT4 (W4A16). vLLM's native NVFP4 kernels cover only
Blackwell-generation GPUs, so InfiniCloud quantized and validated this
checkpoint as a format whose 4-bit layers run on a dedicated kernel (Marlin) on
other NVIDIA GPUs as well. The only GPU used for validation was an RTX PRO 6000
Blackwell; start-up and speed on an H100 or other GPUs were not checked.

Serialized weights occupy **19.708 GiB** (18.917 GiB for the model plus
0.791 GiB for the BF16 MTP head); this is not the minimum inference VRAM
requirement. KV cache and runtime workspace require additional memory.

## Source and quantization

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
- Pinned revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Method: post-training GPTQ with llm-compressor 0.14.0.1 (activation ordering
  `weight` for the INT4 layers, default static for the FP8 layers). No
  distillation (QAD) was performed.
- Calibration: 512 UltraChat samples (`HuggingFaceH4/ultrachat_200k`), up to
  2048 tokens, text only, thinking disabled.
- The choice of 4-bit layers follows the main projections of
  [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD)'s
  `hf_quant_config.json`, except that `lm_head` is kept in BF16.

| Modules | Matrices | Weights | Input activations |
| --- | ---: | --- | --- |
| MLP gate/up/down, all 64 layers | 192 | INT4, symmetric, groups of 64 | not quantized |
| Gated DeltaNet in_proj_qkv/in_proj_z/out_proj, 38 middle layers | 114 | INT4, symmetric, groups of 64 | not quantized |
| Self-attention q/k/v/o, 16 layers | 64 | FP8 E4M3, per output channel | dynamic FP8, per token |
| Gated DeltaNet, layers 0, 1, 2, 4, 5, 57, 58, 60, 61, 62 | 30 | FP8 E4M3, per output channel | dynamic FP8, per token |

- INT4 is weight-only with one scale per group of 64; activations are not
  quantized.
- FP8 matches llm-compressor's `FP8_DYNAMIC`, a different format from the
  128x128 block scheme of [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
- `lm_head`, embeddings, the vision tower, the MTP head, norms and the Gated
  DeltaNet `in_proj_a`/`in_proj_b`/`conv1d`/`A_log`/`dt_bias` remain BF16.
- The 161 RMSNorm gain vectors differ from the source by at most
  0.0078125: llm-compressor holds `1 + weight` in BF16 during calibration
  and converts back. Calibration and evaluation used these values. The other
  638 retained tensors equal the source.

## Quality

Japanese MGSM, 250 questions, 0-shot, thinking disabled, temperature 0, maximum
1,024 generated tokens, 16 parallel requests. The last "答え: number" line is
scored; answers cut off at 1,024 tokens count as wrong. Each value is one pass,
run back to back on the same server. The BF16, official FP8 and NVFP4/FP8 rows
were measured on 2026-12-16, the rows of this checkpoint on 2026-12-17.

| Run | Checkpoint | KV cache | MTP | MGSM correct / 250 | Output tok/s, 16 parallel |
| --- | --- | --- | --- | --- | --- |
| BF16 | BF16 source | BF16 | off | 214 | not timed |
| FP8 | Qwen/Qwen3.8-27B-FP8 | BF16 | off | 213, 212 | 477.2, 510.5 |
| NVFP4-B | NVFP4/FP8 sibling | BF16 | off | 213, 213, 221 | 525.5, 536.9 |
| NVFP4-D | NVFP4/FP8 sibling | FP8 | 1 token | 211, 212 | 773.7, 641.0 |
| B | this checkpoint | BF16 | off | 220, 219 | 608.6, 595.3 |
| D | this checkpoint | FP8 | 1 token | 218, 216 | 854.9, 770.0 |

The same condition varies by a few questions from run to run (211 to 221
overall), so this number of questions cannot rank the rows. No clear
degradation from BF16 or the official FP8 checkpoint is visible, but one
arithmetic benchmark does not establish general quality equivalence. The prompt
and scoring are our own, so the values are not comparable with lm-eval or other
published results. tok/s comes from whole MGSM responses on Blackwell and does
not separate prefill from decode. In run D the MTP acceptance rate was 90.0%
(38,902 of 43,211 draft tokens).
See [methodology and limitations](evaluation/methodology.md).

## Usage and validation

Tested inference: vLLM 0.32.0, compressed-tensors 0.17.0, Transformers 5.16.1,
PyTorch 2.13.0, CUDA 13.0, driver 580.178.04, one RTX PRO 6000 Blackwell Max-Q 96GB.
vLLM selected `MarlinLinearKernel` for the INT4 layers and
`CutlassFP8ScaledMMLinearKernel` for the FP8 layers. Model loading took
19.17 GiB of GPU memory (20.04 GiB with MTP); under the same settings the
official FP8 checkpoint took 28.42 GiB and BF16 51.01 GiB.

```bash
bash reproduce/serve.sh InfiniCloud/Qwen3.8-27B-INT4-FP8-GPTQ-G64
```

Add `--kv-cache-dtype fp8` for an FP8 KV cache and
`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` for MTP
(run D). One text, one thinking and one single-image request were checked
([results](evaluation/smoke.json)).

GPUs other than Blackwell (H100, L4 and so on), ordinary Transformers model
loading, video input, function calling, long contexts, long-form Japanese
reasoning, RAG, and separate prefill/decode performance were not validated.
The precision of the Gated DeltaNet recurrent state is decided by vLLM; this
checkpoint does not affect it.

Numerical verification checked finite tensors, positive scales, retained
tensors equal to the source (except the norms above), the dequantization error
relative to the source weights (FP8: mean 3.33%, max 4.02%; INT4: mean 12.63%,
max 17.86%; both include GPTQ rounding) and chat-template token IDs equal to
the source. Quantizing twice with the same settings gave weight files with
identical SHA256. See [verification.json](verification.json), the
[release inventory](release-manifest.json) and the
[run manifest](quantization-manifest.json). The pinned settings and source are
in the [quantization reproduction instructions](reproduce/README.md).

## Changelog

- 2026-12-17: Initial release.

## License and attribution

Distributed under [Apache License 2.0](LICENSE), as declared by the source model card.
Qwen3.8-27B was developed by the Qwen team at Alibaba Cloud. See [NOTICE](NOTICE)
for changes and attribution, and the source model card for model details and
limitations.
