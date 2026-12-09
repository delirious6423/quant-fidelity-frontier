---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
  - RedHatAI/Qwen3.8-27B-speculator.dflash2
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
tags:
  - llama.cpp
  - gguf
  - speculative-decoding
  - draft-model
  - dflash2
  - qwen3
  - qwen3.8
  - redhatai
  - sliding-window
---

<!-- oneiron-release-pictures header -->
![The Oneiron header: the logo, the word oneiron, the emblem of neon and this release's name, Qwen3.8-27B-DFlash2-RedHatAI-GGUF.](pictures/header.webp)
<!-- /oneiron-release-pictures -->

# Qwen3.8-27B DFlash2-RedHatAI draft (GGUF)

<!-- oneiron-release-pictures middle-1 -->
![Overview of Qwen3.8-27B DFlash2-RedHatAI (GGUF): parallel block drafting with a 5-layer 2048-token sliding window lifts single-user decoding from 47.62 tok/s to 126.66 tok/s (2.651x vs plain, 2.550x vs ngram-mod) inside 18624 MiB peak VRAM on RTX 4090.](pictures/middle-1.webp)
<!-- /oneiron-release-pictures -->

GGUF conversions of `RedHatAI/Qwen3.8-27B-speculator.dflash2` (`block_size=8`) for `Qwen/Qwen3.8-27B` in upstream `llama.cpp`, licensed `apache-2.0`. Load the draft beside `Qwen3.8-27B-UD-Q4_K_M.gguf` with `-md` and `--spec-type draft-dflash2`; no patches or client changes are needed.

It is aimed at single-GPU local inference (RTX 4090 / 24 GB VRAM or smaller cards for 1.7B) on single-user coding, math, reasoning, and chat workloads. All 5 draft layers use a 2048-token sliding window, keeping draft KV memory bounded on long prompts.

## Held-out benchmark (RTX 4090, upstream `llama.cpp`)

Measured in run `NE-084-qwen38-27b-redhatai-mtbench80-v3` on question.jsonl (80 untouched prompts across 8 balanced categories, greedy decoding, single user, `-c 4096`, `q8_0` KV cache). Arms ran in category-balanced four-block `A/B/B/A` order on the same server build with two cold-start plain baselines (A/A spread: `2.12%`).

| Arm | Weighted tok/s | vs Plain (bootstrap CI) | vs `ngram-mod` | Live acc. len | Large-margin div |
|---|---:|---:|---:|---:|---:|
| Plain target (two cold runs) | 47.62 | baseline | — | — | — |
| `ngram-mod` | 49.51 | 1.040x | baseline | — | — |
| Unsloth MTP | 100.59 | 2.112x | — | 3.11 | — |
| IncoAI DFlash2 | 125.62 | 2.638x | — | 3.99 | — |
| **RedHatAI DFlash2 Q4_K_M** | **126.66** | **2.651x [2.543, 2.771]** | **2.550x** | **4.09** | **0** |
| RedHatAI DFlash2 Q8_0 | 122.00 | 2.554x [2.445, 2.676] | 2.456x | 4.09 | 0 |

### Breakdown by category

Per-category results for `RedHatAI DFlash2 Q4_K_M`:

| Category | vs Plain | Live acc. len |
|---|---:|---:|
| coding | 2.426x | 3.71 |
| extraction | 3.247x | 5.02 |
| humanities | 2.197x | 3.36 |
| math | 3.276x | 5.11 |
| reasoning | 2.899x | 4.68 |
| roleplay | 2.525x | 3.88 |
| stem | 2.377x | 3.62 |
| writing | 2.692x | 4.12 |

Peak VRAM with `Qwen3.8-27B-UD-Q4_K_M` target, winning draft, and `q8_0` KV cache (`-c 4096`): `18624 MiB`.

## Run it

<!-- oneiron-release-pictures middle-2 -->
![Worked extraction example showing Qwen3.8-27B checking a parallel RedHatAI DFlash2 Q4_K_M burst in one forward pass, catching a wrong city guess and writing the exact token (0 divergences above 0.50 logit margin across 80 held-out prompts).](pictures/middle-2.webp)
<!-- /oneiron-release-pictures -->

Requires `llama.cpp` `b12377` or newer (`--spec-type draft-dflash2`).

```bash
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir .
hf download oneiron-dev/Qwen3.8-27B-DFlash2-RedHatAI-GGUF \
  qwen3.8-27b-dflash2-redhatai-Q4_K_M.gguf --local-dir .

llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  -md qwen3.8-27b-dflash2-redhatai-Q4_K_M.gguf \
  -ngl 99 -ngld 99 -c 4096 -np 1 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --spec-draft-p-min 0 --port 18080
```

For non-greedy sampling, add `--spec-draft-sampling probabilistic`.

## Files

- `qwen3.8-27b-dflash2-redhatai-Q4_K_M.gguf` (1,172,501,376 bytes, SHA-256 `2b683c922e0a11574733e1ea9750382799a9d285baa139b3f65a1969749932a3`): `Q4_K_M` conversion of `RedHatAI/Qwen3.8-27B-speculator.dflash2` (`apache-2.0`; shares target embeddings and `lm_head`).
- `qwen3.8-27b-dflash2-redhatai-Q8_0.gguf` (2,112,123,776 bytes, SHA-256 `2c8ec6e6a4847d8015aa4ec8f32ff191952ee62efbc100d3335f158ca4876ebd`): `Q8_0` conversion of `RedHatAI/Qwen3.8-27B-speculator.dflash2` (`apache-2.0`; shares target embeddings and `lm_head`).

## Limits

<!-- oneiron-release-pictures middle-3 -->
![Held-out measurements and limits on RTX 4090: RedHatAI DFlash2 Q4_K_M reaches 126.66 tok/s (2.651x vs plain, up to 3.276x on math) in 18624 MiB peak VRAM with a 2048-token sliding window, plus concurrency and greedy near-tie limits.](pictures/middle-3.webp)
<!-- /oneiron-release-pictures -->

- **High concurrency:** For two to four concurrent slots pass `-kvu --cache-ram 0 --no-cache-idle-slots --spec-draft-n-max 4`. Under heavy batching, plain batched decode is faster.
- **Greedy near-ties:** Multi-row verification can flip near-tie argmaxes in quantized matmuls. Every differing prompt in the held-out run was replayed sequentially on the plain target and confirmed to have `0` divergences with logit margin above `0.50`.

Converted, verified, and measured by [Oneiron](https://oneiron.dev) (`oneiron-dev`).

## Agent session data
The agent research sessions behind this release (plans, experiments, measured results) can be licensed. Contact: contact@oneiron.dev

<!-- oneiron-release-pictures footer -->
![The Oneiron footer: the emblem of neon and the Oneiron logo; made by neon, an Oneiron open-models company, with the address huggingface.co/oneiron-dev/Qwen3.8-27B-DFlash2-RedHatAI-GGUF.](pictures/footer.webp)
<!-- /oneiron-release-pictures -->
