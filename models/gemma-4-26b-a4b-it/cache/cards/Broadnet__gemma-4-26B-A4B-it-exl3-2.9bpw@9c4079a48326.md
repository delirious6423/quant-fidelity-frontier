---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- exl3
- gemma4
- moe
---

# Gemma 4 26B-A4B IT, EXL3 2.9 bits

**Version 2, updated 30 December 2026** ([changelog](#changelog))

Google's [Gemma 4 26B-A4B IT](https://huggingface.co/google/gemma-4-26B-A4B-it) at 2.9 bits per weight, vision included. The whole model is
11.45 GiB, about 4.5 GiB smaller than a 4-bit AWQ of the same model, and it scored level with that AWQ or better on every test we graded.

## Measured

We ran both files through the same tests on the same kind of card (RTX 3090), at the sampling Google recommends for Gemma 4.

| Test | This file (11.45 GiB) | 4-bit AWQ (16.01 GiB) |
|---|---:|---:|
| Coding problems solved, of 582 | 561 | 560 |
| Grade-school maths, of 250 | 240 | 238 |
| Instructions with strict JSON, of 240 | 240 | 240 |
| Questions on 20,000 and 49,000-token documents, of 280 | 234 | 205 |
| Blind-judged answers, 72 tasks, 0 to 100 | 80.0 | 78.6 |
| Translation into 12 languages and dialects, COMET-22, 2,400 passages | 82.87 | 82.59 |

Speed on one RTX 3090 (350 W), 2,048 tokens in and 256 out: 123 tokens a second for one request, 538 for eight at once, and 5,130 tokens a second
reading the prompt. With 131,072 tokens of cache for all users together, the server took 15.5 GiB of the card's memory.

## What's inside

- 2.9 bits per weight on average, with the output layer and the vision tower at 6 bits and the embeddings in 16-bit.
- Calibrated on 500 rows of 2,048 tokens: chat, code, reasoning, tool calls, long documents, web pages and text in 100 languages.
- Google's tokenizer and chat template, unchanged.

## Running it

The file runs in ExLlamaV3 1.7.5 or newer, and in TabbyAPI, which gives it an OpenAI-compatible server.

In TabbyAPI's `models` folder:

```bash
hf download Broadnet/gemma-4-26B-A4B-it-exl3-2.9bpw --local-dir gemma-4-26B-A4B-it-exl3-2.9bpw
```

```yaml
# TabbyAPI config.yml
model:
  model_dir: models
  model_name: gemma-4-26B-A4B-it-exl3-2.9bpw
  max_seq_len: 65536
  cache_size: 131072
  max_batch_size: 8
  vision: true
  reasoning: true
  tool_format: auto
```

Google recommends temperature 1.0, top_p 0.95 and top_k 64. When you want JSON back, send a schema with the request.

## Licence

Apache 2.0, the same as Google's release.

## Changelog

| Version | Date | What changed |
|---|---|---|
| 2 | 30 December 2026 | Calibrated on more rows, at the same size and speed. It copies unusual marks such as ⟦#12⟧ around a citation more exactly. |
| 1 | 24 December 2026 | First release. It's still available under the tag `v1`. |
