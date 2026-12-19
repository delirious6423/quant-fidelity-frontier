---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
tags:
- qwen
- moe
- quantized
- compressed-tensors
- w4a8
- int8
- int4
- autoround
- vllm
- intel-xpu
- intel-arc
---

# Qwen3.8-Flash-Next-W4A8-AutoRound

A standard AutoRound W4A8 checkpoint of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) in compressed-tensors format: int4 routed experts, INT8 (W8A8) everywhere else that is quantized, per-token dynamic INT8 activations. Router, embeddings and vision tower stay BF16 as in the base. The PLE n-gram table ships as INT8 (52.5 GB), the one we serve. Produced with Lumnus' [AutoRound fork](https://github.com/Lumnus/auto-round), with the INT8 activation rounding in the tuning loop.

## Where it runs

A universal checkpoint, not tied to any one GPU: INT4/INT8 AutoRound weights in compressed-tensors format, for any GPU with INT8 and INT4 math: Intel, AMD, NVIDIA Ampere (RTX 3090) and newer. The engine has to read the INT8 PLE table (below). On Intel Arc Pro B70 the kit [Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) adds tuned presets.

## The INT8 PLE table

`ple_ngram_int8_rowscale.safetensors` (52.5 GB) is the only n-gram table in this version: the base's table at about half the size of the BF16 one (102.4 GB), with 0.66 % relative L2 error. Each row is its int8 values followed by one float32 scale (`x = q * scale`); the format, the builder and the loader are in [docs/ple-int8.md](https://github.com/Lumnus/b70-flash-next/blob/main/docs/ple-int8.md) and the `l35` branch of [Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35). Pass it with `--engram-config '{"cpu_offload":true,"int8_table_path":"<MODEL_PATH>/ple_ngram_int8_rowscale.safetensors"}'`; the kit presets already do. Our fork loads it on Intel GPUs. Stock vLLM has no loader for it on any GPU; to run it on NVIDIA or AMD, port the loader.

If your engine needs the BF16 table, use tag `v1`: the same quantized weights with the standard BF16 table, 176.6 GB. That table is also in the base, [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next); the INT8 one is built from it.

## Quick start

With [Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), from a local download:

```bash
vllm serve <MODEL_PATH> --trust-remote-code \
  --engram-config '{"cpu_offload":true,"int8_table_path":"<MODEL_PATH>/ple_ngram_int8_rowscale.safetensors"}'
```

On Intel Arc Pro B70, with the kit (4 cards or 2 cards, 262,144 context):

```bash
MODEL_PATH=<MODEL_PATH> VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 \
  l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8   # 2 cards: qfn2-l35d8d-8
```

## Results

4 x Arc Pro B70, kit engine `l35` (vLLM 0.35.0rc2 line), 4-card preset with the drafter below, thinking off.

| measure | result |
|---|---|
| MMLU (300-question subset) / TruthfulQA MC1 (200) | 0.913 / 0.890 |
| Decode, 1 stream, code / prose | 294.1 / 126.6 tok/s |
| Decode, 16 concurrent streams (2K prompts), aggregate | 898.4 tok/s |
| Prefill, 32K prompt, uncached | 7,529 tok/s |
| KV cache capacity | 1,003,328 tokens |

Quality rows were taken on an earlier build of the same engine line.

## Drafter

Speculative decoding with [Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8); the presets use it.

## Known limits

1. Stray Han characters can appear on non-Chinese prompts, as in the base; the kit presets mask them (`B70_CJK_MASK=1`).
2. The numbers above were measured on B70 with the kit engine.

Tags: `v2` has the INT8 PLE table (same as `main`), `v1` the BF16 one.

## License and attribution

Derivative of Qwen3.8-Flash-Next under the Qwen Community License 1.0; `LICENSE` is the base's, unchanged. Base model and tokenizer by the Qwen team; the quantized tensors are offered under the same license. Quantization with Lumnus' fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Lumnus is not affiliated with Qwen, Intel or the vLLM project.
