---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: vllm
tags:
- awq
- compressed-tensors
- gemma4
- moe
---

# Gemma 4 26B-A4B IT, 4-bit AWQ

**Version 2, updated 30 December 2026** ([changelog](#changelog))

Google's [Gemma 4 26B-A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it) in 4 bits for vLLM, vision included. Attention and all experts are in
4 bits. The shared feed-forward layers and the output head stay in 16 bits. After AWQ we trained the scales and the clipping layer by layer against the
16-bit model. The file is 16.01 GiB, and it scored level with the usual 4-bit AWQ of this model on every test we graded.

## Measured

Both files in vLLM on one RTX 3090 (350 W), with the same requests, at the sampling Google recommends for Gemma 4.

| Test | This file (16.01 GiB) | Usual 4-bit AWQ (16.01 GiB) |
|---|---:|---:|
| Coding problems solved, of 582 | 566 | 560 |
| Grade-school maths, of 250 | 240 | 238 |
| Instructions with strict JSON, of 240 | 240 | 240 |
| Questions on 20,000 and 49,000-token documents, right of 280 | 210 | 205 |
| The same documents, answers that never ended, of 280 | 8 | 18 |
| Shopping answers that cite lines with marks such as ⟦#12⟧, all marks clean, of 318 | 318 | 312 |
| Blind-judged answers, 72 tasks, 0 to 100 | 74.8 | 77.7 |
| Translation into 12 languages and dialects, COMET-22, 2,400 passages | 82.70 | 82.66 |

| Speed, tokens a second (2,048 in, 256 out) | This file | Usual 4-bit AWQ |
|---|---:|---:|
| Writing, one request | 141 | 141 |
| Writing, eight at once | 553 | 553 |
| Reading the prompt | 9,116 | 8,916 |

With Google's draft model on, writing an answer with thinking: 229 tokens a second for one user, 171 each for four, 144 each for eight (854 in all).

## What's inside

- 4-bit weights in groups of 32 (symmetric) for attention and all experts.
- The shared feed-forward layers, output head, embeddings, expert router and vision tower in 16-bit.
- Calibrated on chat, code, reasoning, tool calls, long documents and text in 100 languages.
- Google's tokenizer and chat template, unchanged.

## Running it

vLLM 0.30 loads it as it is. On a 24 GB card this leaves 112,000 tokens of cache for all users together:

```bash
vllm serve Broadnet/gemma-4-26B-A4B-it-AWQ-4bit \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.94 \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

For more speed, add Google's own draft model. On a 24 GB card, limit it to 16 requests at once. That leaves
68,000 tokens of cache:

```bash
  --max-num-seqs 16 \
  --speculative-config '{"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 4}'
```

Google recommends temperature 1.0, top_p 0.95 and top_k 64. When you want JSON back, send a schema with the request.

## Licence

Apache 2.0, the same as Google's release.

## Changelog

| Version | Date | What changed |
|---|---|---|
| 2 | 30 December 2026 | The shared feed-forward layers and the output head are back in 16 bits, and the 4-bit parts are trained layer by layer. It copies unusual marks such as ⟦#12⟧ around a citation more exactly. |
| 1 | 25 December 2026 | First release, with those parts in 4 bits too. It writes faster, and it's still available under the tag `v1`. |
