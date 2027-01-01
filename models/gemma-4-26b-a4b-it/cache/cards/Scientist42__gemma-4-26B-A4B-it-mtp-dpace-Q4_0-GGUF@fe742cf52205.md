---
base_model:
- google/gemma-4-26B-A4B-it
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
tags:
- gguf
- speculative-decoding
- mtp
- d-pace
- gemma4
- llama.cpp
- lossless
---

# Gemma-4-26B-A4B-it MTP D-PACE Speculative Drafter (Q4_0 GGUF)

> **Newer release recommended:** See [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF) for the updated `262K`-context drop-in drafter with a balanced `65,536`-row multilingual vocabulary map (cuts German OOV draft misses from `15.23%` to `2.73%` at `+0 MiB` extra VRAM, `rooflab drafter-audit --strict` PASS). This repository is kept online for reproducibility of earlier benchmarks.

A **100% lossless** Multi-Token Prediction (`MTP`) speculative decoding draft model (`Q4_0` GGUF, `241 MiB`) fine-tuned via GKD + AngelSpec D-PACE (`rho=0.5`, LoRA `r=16`, merged back into Q4_0 with zero runtime overhead) against frozen `google/gemma-4-26B-A4B-it`.

## Highlights

- **Target Model:** `google/gemma-4-26B-A4B-it` (frozen, `0.00%` target drift; `llama.cpp` rejection sampling guarantees bit-identical greedy outputs)
- **Architecture:** `gemma4-assistant` (`4` MTP layers, `Q4_0`, `241 MiB`)
- **Training Data:** Public streaming datasets only across code, German prose, JSON agent, long-context RAG, and STEM splits. Zero personal or private data.
- **Toolkit & Verification:** Built and audited with [rooflab](https://github.com/scientist42-lab/rooflab)

## Held-Out OOD Acceptance Length (`E[tau]`)

All 5 unseen domains improved cleanly with zero regressions (`mean OOD E[tau]: 2.5191 -> 2.8455`, **`+0.3263`**):

| Unseen Domain | Base QAT MTP `E[tau]` | Tuned D-PACE `E[tau]` | Delta | Gate |
| :--- | ---: | ---: | ---: | :--- |
| `long_ctx_rag` | `2.3822` | **`2.9518`** | `+0.5696` | `PASS` |
| `code_refactor` | `2.5302` | **`2.9100`** | `+0.3798` | `PASS` |
| `json_agent` | `4.2330` | **`4.5919`** | `+0.3589` | `PASS` |
| `de_prose` | `1.7998` | **`1.9920`** | `+0.1922` | `PASS` |
| `stem_science` | `1.6505` | **`1.7817`** | `+0.1312` | `PASS` |
| **Mean (5 Domains)** | **`2.5191`** | **`2.8455`** | **`+0.3263`** | **`PASS_EXPORT_APPROVED`** |

## Quick Start (`llama.cpp`)

```bash
hf download Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF \
  mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf --local-dir ./drafters

llama-server \
  -m ./gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md ./drafters/mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf \
  --draft-max 3 \
  -fa on
```

## License & Attribution

- Derived from `google/gemma-4-26B-A4B-it` assistant weights and released under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0) (matching the upstream base model).
- See `sha256_manifest.json` for cryptographic file hashes.

## Support Open Compute

If this lossless drafter saves you GPU hours or energy, you can support independent open-source research and compute on [Ko-fi (ko-fi.com/scientist42)](https://ko-fi.com/scientist42).
