---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: rexl3
pipeline_tag: text-generation
tags:
- exl3
- rexl3
- quantized
- moe
---

# Qwen3.8-Flash-Next EXL3 3.67 bpw (SAGE-REXL3)

An EXL3-format quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision
`812d96e1`), made with the REXL3 quantizer for serving with [REXL3](https://github.com/REXL3/REXL3) on one NVIDIA DGX Spark
(GB10). Text only: the vision tower is not included.

## Pack

Widths are read from the safetensors headers of this pack (bits = last trellis dimension / 16).

| Group | Bits |
|---|---|
| Average over all quantized linears (including the MTP head) | 3.67 (3.674) |
| Routed experts, gate and up (tied per layer) | 4 in 16 layers, 3 in 32 |
| Routed experts, down | 5 in 12 layers, 4 in 36 |
| Shared experts | gate 6; up 6 (43 layers) or 5 (5); down 6 (12 layers) or 5 (36) |
| Full attention (12 layers) | q 5; k, v, o and indexer 6 |
| Linear attention (36 layers) | qkv, z and output projections 5 |
| Output head | 6 |
| MTP head | routed experts 3; attention, shared expert and input projections 6 |
| n-gram table (`ngram_embedding.safetensors`) | 8-bit rows, host-mapped by REXL3 |

- Token embeddings, norms and the small mixing tensors are carried from the source (bf16, or fp16 where the serving kernels
  read fp16). `mtp_hyper_connection_mixer_patch.safetensors` holds the MTP head's hyper-connection mixer tensors (fp16).
- 8 weight shards plus the two sidecars; 113.5 GB in all.
- Fingerprint (REXL3 `--print-fingerprints`): `sha256:62ecf4e03140257f7bfde6b691710a12dfdf6d45ffaa01c6a4f490d3304339cc`.

## Evaluation

Measured on one GB10 with REXL3 at commit `72f62f99`, serving this pack with the 16-slot default (DFlash2 draft
[r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw](https://huggingface.co/r0b0tlab/Qwen3.8-Flash-Next-DFlash2-EXL3-4.00bpw)).

| Metric | Value | Method |
|---|---|---|
| KL to the BF16 model | 0.0695 | 58 held-out rows of 2,048 tokens; REXL3 `prompt_logprobs` top-20 against the source model's fp32 logits |
| Decode, single stream | 58.5-58.6 tok/s | REXL3 GB10 baseline gate: median of 5 greedy 256-token samples, in each of 3 self-booted runs |
| Prefill | 1158-1162 tok/s at 131K tokens; 1112-1114 tok/s at 260K | same gate, one cold prompt of each length, 3 self-booted runs |
| Q200 gsm8k | 98.75% (79/80) | Q200 at xhigh effort, temperature 0; answers hand-read (the kit extractor alone reads 93.75%: four correct answers were misread, each recorded with the kit reading, the hand reading and the reason) |
| Q200 humaneval | 97.5% (39/40) | same run, kit grader |
| Q200 ifeval | 92.5% (37/40) | same run, kit grader |
| Q200 hard_reasoning | 95% (19/20) | same run, graded by an independent reviewer |
| Q200 BFCL v4 multi_turn_base hard20 | 50% (10/20) | same run, BFCL grader |

## Use

Served by REXL3's `qwen3.8-flash-next` runtime. The n-gram sidecar
and the MTP patch follow REXL3's Flash-Next loader; other EXL3 runtimes cannot load the pack as published.

## Licence and attribution

This repository is a modified version of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by
the Qwen team, distributed under the Qwen Community License 1.0. `LICENSE` is the source's licence text, copied unchanged;
its copyright and permission notice apply to this derivative, as do its conditions for large commercial services and for
Model-as-a-Service and AI Work Assistant use.

Modifications: the decoder and MTP linear weights were quantized to the EXL3 trellis format at the widths above, the
n-gram embedding table was re-encoded to 8-bit rows, and the shards were re-packed. The tokenizer, chat template and
processor files are carried over from the source, except `chat_template.jinja`, which drops the source's
`{% generation %}` assistant-mask markers (the rendered text is identical). `config.json` adds a `quantization_config`
block. `README.md` and the pack manifest are new. No weights were fine-tuned. The quantized weights approximate the
source weights; see the measured divergence above.

EXL3 is the weight format of [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp (MIT License).
