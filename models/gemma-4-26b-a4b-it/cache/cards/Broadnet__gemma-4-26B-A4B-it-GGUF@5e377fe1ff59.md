---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- gemma4
- moe
---

# Gemma 4 26B-A4B IT, Q4_K_M GGUF

**Version 1, released 30 December 2026** ([changelog](#changelog))

Google's [Gemma 4 26B-A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it) in 4 bits for llama.cpp, vision included. We calibrated it on our own
text in 100 languages. The model is 15.78 GiB and the vision file adds 1.11 GiB. It scored level with the usual Q4_K_M of this model on every test we graded.

## Measured

Both files in llama.cpp on one RTX 3090 (350 W), with the same requests, at the sampling Google recommends for Gemma 4.

| Test | This file (15.78 GiB) | Usual Q4_K_M (15.78 GiB) |
|---|---:|---:|
| Coding problems solved, of 582 | 563 | 563 |
| Grade-school maths, of 250 | 240 | 243 |
| Instructions with strict JSON, of 240 | 240 | 240 |
| Questions on 20,000 and 49,000-token documents, right of 280 | 226 | 226 |
| The same documents, answers that never ended, of 280 | 12 | 17 |
| Shopping answers that cite lines with marks such as ⟦#12⟧, all marks clean, of 318 | 304 | 306 |
| Blind-judged answers, 72 tasks, 0 to 100 | 78.3 | 76.7 |
| Translation into 12 languages and dialects, COMET-22, 2,400 passages | 82.74 | 82.69 |

| Speed, tokens a second (2,048 in, 256 out) | This file | Usual Q4_K_M |
|---|---:|---:|
| Writing, one request | 134 | 134 |
| Writing, eight at once | 309 | 312 |
| Reading the prompt | 4,024 | 3,923 |

## What's inside

- Experts in 4 and 5 bits. Attention, the shared feed-forward layers and the embeddings in 8 bits. Each tensor has the format it has in Unsloth's Q4_K_M.
- The importance matrix is our own, from chat, code, reasoning, tool calls, long documents and text in 100 languages.
- `mmproj-BF16.gguf` is the vision tower in 16-bit.
- Google's tokenizer and chat template, unchanged.

## Running it

A recent llama.cpp loads it as it is and fetches the vision file by itself. On a 24 GB card this gives eight users 131,072 tokens of cache together:

```bash
llama-server -hf Broadnet/gemma-4-26B-A4B-it-GGUF:Q4_K_M \
  -ngl 99 -fa on -c 131072 -np 8 --kv-unified --jinja \
  -b 2048 -ub 2048 --image-min-tokens 1000 --image-max-tokens 1120
```

Google recommends temperature 1.0, top_p 0.95 and top_k 64. When you want JSON back, send a schema with the request.

## Licence

Apache 2.0, the same as Google's release.

## Changelog

| Version | Date | What changed |
|---|---|---|
| 1 | 30 December 2026 | First release. |
