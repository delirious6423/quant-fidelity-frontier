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

# Gemma 4 26B-A4B IT, 4-bit AWQ with a 4-bit output head

Google's [Gemma 4 26B-A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it) in 4 bits for vLLM, vision included. A usual 4-bit AWQ of this
model keeps the shared feed-forward layers and the output head in 16 bits. Here they are in 4 bits too, so the card reads about half as much
memory for each token: 2.17 GB instead of 4.00. One request on an RTX 3090 writes 201 tokens a second instead of 141, and the answers scored level.

## Measured

Both files in vLLM 0.32 on one RTX 3090 (350 W), with the same requests, at the sampling Google recommends for Gemma 4.

| Test | This file (15.68 GiB) | Usual 4-bit AWQ (16.01 GiB) |
|---|---:|---:|
| Coding problems solved, of 582 | 559 | 553 |
| Grade-school maths, of 250 | 240 | 242 |
| Instructions with strict JSON, of 240 | 240 | 240 |
| Questions on 49,000-token documents, right of 84 | 57 | 60 |
| The same documents, answers that never ended, of 84 | 4 | 6 |
| Blind-judged answers, 72 tasks, 0 to 100 | 75.3 | 75.2 |
| Translation into 12 languages and dialects, COMET-22, 2,400 passages | 82.54 | 82.66 |

| Speed, tokens a second (2,048 in, 256 out) | This file | Usual 4-bit AWQ |
|---|---:|---:|
| Writing, one request | 201 | 141 |
| Writing, eight at once | 657 | 558 |
| Reading the prompt | 8,962 | 9,016 |

With Google's draft model on, writing an answer with thinking: 254 tokens a second for one user, 177 each for four, 147 each for eight (969 in all).

## What's inside

- 4-bit weights in groups of 32 (symmetric) for attention, all experts, the shared feed-forward layers and the output head.
- Embeddings, the expert router and the vision tower in 16-bit.
- Calibrated on our own mix of chat, code, reasoning, tool calls, long documents and text in 100 languages.
- Google's tokenizer and chat template, unchanged.

## Running it

vLLM 0.32 loads it as it is. On a 24 GB card this leaves 117,000 tokens of cache for all users together:

```bash
vllm serve Broadnet/gemma-4-26B-A4B-it-AWQ-4bit \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.94 \
  --reasoning-parser gemma4 \
  --enable-auto-tool-choice --tool-call-parser gemma4
```

For more speed, add Google's own draft model. On a 24 GB card, limit it to 16 requests at once. That leaves
77,000 tokens of cache:

```bash
  --max-num-seqs 16 \
  --speculative-config '{"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant", "num_speculative_tokens": 4}'
```

Google recommends temperature 1.0, top_p 0.95 and top_k 64. When you want JSON back, send a schema with the request.

## Licence

Apache 2.0, the same as Google's release.
