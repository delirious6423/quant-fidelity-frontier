---
license: apache-2.0
pipeline_tag: image-text-to-text
library_name: vllm
inference: false
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- compressed-tensors
- nvfp4
- fp8
- vllm
---

# Qwen3.8-27B-NVFP4-FP8-GPTQ

English | [日本語](README.ja.md)

A mixed NVFP4/FP8 quantization of Qwen3.8-27B. InfiniCloud quantized and validated
it because we wanted a tested, pre-quantized checkpoint for running with vLLM.
The MLPs and the middle Gated DeltaNet layers are NVFP4; self-attention and the
first and last Gated DeltaNet layers are FP8; `lm_head` stays BF16.

Serialized weights occupy **20.333 GiB** (19.542 GiB for the model plus
0.791 GiB for the BF16 MTP head); this is not the minimum inference VRAM
requirement. KV cache and runtime workspace require additional memory.

## Source and quantization

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
- Pinned revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Method: post-training GPTQ with llm-compressor 0.14.0.1 (default static
  activation ordering). No distillation (QAD) was performed.
- Calibration: 512 UltraChat samples (`HuggingFaceH4/ultrachat_200k`), up to
  2048 tokens, text only, thinking disabled.
- The bit allocation follows the main projections of
  [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD)'s
  `hf_quant_config.json`, except that `lm_head` is kept in BF16.

| Modules | Matrices | Weights | Input activations |
| --- | ---: | --- | --- |
| MLP gate/up/down, all 64 layers | 192 | NVFP4 | dynamic FP4 |
| Gated DeltaNet in_proj_qkv/in_proj_z/out_proj, 38 middle layers | 114 | NVFP4 | dynamic FP4 |
| Self-attention q/k/v/o, 16 layers | 64 | FP8 E4M3, per output channel | dynamic FP8, per token |
| Gated DeltaNet, layers 0, 1, 2, 4, 5, 57, 58, 60, 61, 62 | 30 | FP8 E4M3, per output channel | dynamic FP8, per token |

- NVFP4 is W4A4 with an FP8 E4M3 scale per block of 16 and an FP32 global scale.
  Modules that vLLM fuses into one layer (`in_proj_qkv` with `in_proj_z`,
  `gate_proj` with `up_proj`) share one global scale.
- FP8 is llm-compressor's `FP8_DYNAMIC`, a different format from the 128x128
  block scheme of [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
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
run back to back on the same server (B has three, one from a separate start).

| Run | Checkpoint | KV cache | MTP | MGSM correct / 250 | Output tok/s, 16 parallel |
| --- | --- | --- | --- | --- | --- |
| — | BF16 source | BF16 | off | 214 | not timed |
| A | Qwen/Qwen3.8-27B-FP8 | BF16 | off | 213, 212 | 477.2, 510.5 |
| B | this checkpoint | BF16 | off | 213, 213, 221 | 525.5, 536.9 |
| C | this checkpoint | FP8 | off | 212, 213 | 518.2, 480.4 |
| D | this checkpoint | FP8 | 1 token | 211, 212 | 773.7, 641.0 |

The same condition varies between 212 and 221 from run to run, so this number
of questions cannot rank the rows. No clear degradation from BF16 or the
official FP8 checkpoint is visible, but one arithmetic benchmark does not
establish general quality equivalence. The prompt and scoring are our own, so
the values are not comparable with lm-eval or other published results.
tok/s comes from whole MGSM responses and does not separate prefill from decode.
In run D the MTP acceptance rate was 90.1% (35,550 of 39,459 draft tokens).
See [methodology and limitations](evaluation/methodology.md).

## Usage and validation

Tested inference: vLLM 0.32.0, compressed-tensors 0.17.0, Transformers 5.16.1,
PyTorch 2.13.0, CUDA 13.0, driver 580.178.04, one RTX PRO 6000 Blackwell Max-Q 96GB.
vLLM loaded all 400 matrices with the schemes in the table above (204 W4A4 FP4
and 52 W8A8 FP8 layers after fusion) and reported no global-scale mismatch in
the fused layers. Model loading took 19.79 GiB of GPU memory (20.66 GiB with
MTP); under the same settings the official FP8 checkpoint took 28.42 GiB and
BF16 51.01 GiB.

```bash
bash reproduce/serve.sh InfiniCloud/Qwen3.8-27B-NVFP4-FP8-GPTQ
```

Add `--kv-cache-dtype fp8` for an FP8 KV cache and
`--speculative-config '{"method":"mtp","num_speculative_tokens":1}'` for MTP
(runs C and D). One text, one thinking and one single-image request were
checked ([results](evaluation/smoke.json)).

Other GPUs, ordinary Transformers model loading, video input, function calling,
long contexts, long-form Japanese reasoning, RAG, and separate prefill/decode
performance were not validated. The NVFP4 kernels were not checked outside
Blackwell. The precision of the Gated DeltaNet recurrent state is decided by
vLLM; this checkpoint does not affect it.

Numerical verification checked finite tensors, positive scales, retained
tensors equal to the source (except the norms above), the FP8 dequantization
error (relative, mean 3.33%, max 4.03%, including GPTQ rounding)
and chat-template token IDs equal to the source. The NVFP4 dequantization
error was not measured. See [verification.json](verification.json) and the
[release inventory](release-manifest.json). The target patterns in `config.json`
were rewritten after saving so that they also match vLLM's layer names (weights
unchanged; see `post_save_edits` in the [manifest](quantization-manifest.json)).
The pinned settings and source are in the
[quantization reproduction instructions](reproduce/README.md).

## Changelog

- 2026-12-17: Initial release.

## License and attribution

Distributed under [Apache License 2.0](LICENSE), as declared by the source model card.
Qwen3.8-27B was developed by the Qwen team at Alibaba Cloud. See [NOTICE](NOTICE)
for changes and attribution, and the source model card for model details and
limitations.
