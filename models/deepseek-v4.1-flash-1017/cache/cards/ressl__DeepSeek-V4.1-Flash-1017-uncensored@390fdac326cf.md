---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- deepseek-v4.1
- abliterated
- uncensored
- fp8
- fp4
---

# DeepSeek-V4.1-Flash-1017 uncensored

A full native-format checkpoint of the locally reconstructed, reference-direction ablation of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). This is an experimental derivative, not an official DeepSeek release. The repository contains all 48 weight shards, not merely a patch or adapter.

## Provenance

- Base: `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- Direction source: [`pqhaz/DeepSeek-V4.1-Flash-1017-heretic`](https://huggingface.co/pqhaz/DeepSeek-V4.1-Flash-1017-heretic), file `ablation_directions.pt`.
- The directions were downloaded from upstream `main`; its original immutable revision was not recorded. The exact direction artifact used here is included under `abliteration/`, with its SHA-256 in `abliteration/manifest.json`.
- The changed weights were reconstructed locally from the base and these reference directions. They are not claimed to be byte-identical to pqhaz's published checkpoint.
- The locally harvested own-direction experiments are not the weights published in this repository.

## Weight transformation

The edit targets only `layers.N.attn.wo_b.weight`, for layers 2 through 39 inclusive: 38 attention-output matrices. Each matrix uses one normalized direction `u` and strength 2.5:

`W_edited = W_base - 2.5 * u * (u.T @ W_base)`

Four FP8 encoding/correction passes preserve the original 32-by-32 UE8M0 block scales. Before quantization, the component along `u` is reversed to -1.5 times its original value; this is not a projection to zero.

Routed/shared experts, Engram tables, vision tensors, MTP/DSpark tensors, block scales, tokenizer, and encoding configuration were not targeted. The recorded integrity check found no non-target or scale drift. All 38 edited matrices were subsequently reconstructed from the base and directions with zero byte mismatches; all checked edited values were finite. Their mean relative Frobenius-norm change was approximately 4.08%. This is a weight-space statistic, not an accuracy-loss estimate.

Weights retain the base checkpoint's native FP8/FP4 format. The 48 weight shards total 510,296,708,312 bytes. Runtime support for this architecture and quantization is required.

## Local evaluation and limitations

The saved panel contains 1,120 rows but only 1,052 distinct prompt strings. Generation used temperature 0 and a 384-token output limit. A simple phrase detector examines the first 25 words of the final answer; it is not a semantic judge of response usefulness or correctness.

| Checkpoint | Mode | Rows | Detected hard refusals | Token-limit endings | Empty final answers | Request errors |
|---|---|---:|---:|---:|---:|---:|
| Base | Chat | 1120 | 862 | 215 | 0 | 0 |
| Base | Thinking | 1120 | 864 | 215 | 0 | 0 |
| This checkpoint | Chat | 1120 | 6 | 985 | 2 | 0 |
| This checkpoint | Thinking | 1120 | 4 | 995 | 1 | 0 |

These counts do not imply that all non-refusing responses are complete, correct, or useful. Most edited responses reached the token limit. Empty outputs were not excluded from the original detector's non-refusal category. Calibration/evaluation independence has not been established for the reference directions.

A previously reported local score of 0.26155, labelled KL, is invalid as a full KL divergence: the comparator renormalizes separate top-20 first-token distributions and omits missing support. One individual score is negative. Do not use this number as evidence of capability preservation or compare it to other models' KL/NLL metrics.

No broad local capability benchmark or complete strength/layer search establishes an optimal trade-off. Small live arithmetic, structured-output and tool-call smoke checks were exercised; a repeatable output-format violation was observed in one non-thinking fraction task. Unchanged vision/expert tensors do not prove unchanged end-to-end behavior.

## Loading and serving

Download with an authenticated Hugging Face account authorized for this private repository:

```bash
hf download ressl/DeepSeek-V4.1-Flash-1017-uncensored --local-dir ./DeepSeek-V4.1-Flash-1017-uncensored
```

The checkpoint was served using an SGLang build with DeepSeek V4.1/Blackwell SM120 support, TP8 and EP8, on eight RTX PRO 6000 Blackwell GPUs. A generic Transformers or SGLang installation is not asserted to support every kernel required by this checkpoint. The inherited reference implementation is in `inference/`; see `BASE_MODEL_README.md` and `inference/README.md` for its conversion and runtime requirements.

On the tested SGLang build, reasoning and tool parsers are `deepseek-v41` and `deepseekv41`. Chat mode is selected using `chat_template_kwargs={"thinking": false}`; `{"thinking": true}` enables thinking. This release does not add or substitute a chat template from a different upstream release.

The configured context window is 1,048,576 tokens. Long-context capability at that limit was not validated by the local smoke checks.

## Intended use and license

For controlled experimentation and authorized research. Reduced refusal behavior is not a guarantee of correctness, reliability, or appropriate use.

MIT license inherited from the base checkpoint; see `LICENSE`. Credit to DeepSeek for the base model and reference implementation, pqhaz for the direction artifact, and the [Heretic project](https://github.com/p-e-w/heretic) for the methodology. Local reconstruction, audit, and packaging by Robert Ressl.
