---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
  - incoai/Qwen3.8-27B-DFlash2
  - nace-ai/Qwen3.8-27B-DFlash2-Kapitsa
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
  - kapitsa
---

<!-- oneiron-release-pictures header -->
![The Oneiron header: the logo, the word oneiron, the emblem of neon and this release's name, Qwen3.8-27B-DFlash2-Kapitsa-GGUF.](pictures/header.webp)
<!-- /oneiron-release-pictures -->

# Qwen3.8-27B DFlash2-Kapitsa draft (GGUF)

<!-- oneiron-release-pictures middle-1 -->
![Overview of Qwen3.8-27B DFlash2-Kapitsa (GGUF): parallel block drafting speeds single-user decoding from 47.96 tok/s to 129.67 tok/s (2.698x vs plain, 2.416x vs ngram-mod) inside 20682 MiB peak VRAM on RTX 4090.](pictures/middle-1.webp)
<!-- /oneiron-release-pictures -->

GGUF conversions of `nace-ai/Qwen3.8-27B-DFlash2-Kapitsa` (`block_size=16`) for `Qwen/Qwen3.8-27B` in upstream `llama.cpp`, licensed `apache-2.0`. Load the draft beside `Qwen3.8-27B-UD-Q4_K_M.gguf` with `-md` and `--spec-type draft-dflash2`; no patches or client changes are needed.

It is aimed at single-GPU local inference (RTX 4090 / 24 GB VRAM or smaller cards for 2B targets) on single-user coding, math, reasoning, and chat workloads.

## Held-out benchmark (RTX 4090, upstream `llama.cpp`)

Measured in run `NE-080-qwen38-27b-kapitsa-mtbench80-v3` on question.jsonl (80 untouched prompts across 8 balanced categories, greedy decoding, single user, `-c 4096`, `q8_0` KV cache). Arms ran in category-balanced four-block `A/B/B/A` order on the same server build with two cold-start plain baselines (A/A spread: `1.96%`).

| Arm | Weighted tok/s | vs Plain (bootstrap CI) | vs `ngram-mod` | Live acc. len | Large-margin div |
|---|---:|---:|---:|---:|---:|
| Plain target (two cold runs) | 47.96 | baseline | — | — | — |
| `ngram-mod` | 53.57 | 1.117x | baseline | — | — |
| Unsloth MTP | 103.97 | 2.168x | — | 3.11 | — |
| IncoAI DFlash2 | 125.46 | 2.616x | — | 3.99 | — |
| Kapitsa DFlash2 Q4_K_M (short draft) | 126.08 | 2.621x [2.495, 2.759] | 2.346x | 3.91 | 0 |
| Kapitsa DFlash2 Q4_K_M | 128.80 | 2.680x [2.521, 2.861] | 2.400x | 4.35 | 0 |
| **Kapitsa DFlash2 Q8_0** | **129.67** | **2.698x [2.544, 2.875]** | **2.416x** | **4.36** | **0** |

### Breakdown by category

Per-category results for `Kapitsa DFlash2 Q8_0`:

| Category | vs Plain | Live acc. len |
|---|---:|---:|
| coding | 2.564x | 4.11 |
| extraction | 3.631x | 5.91 |
| humanities | 2.128x | 3.40 |
| math | 3.638x | 5.95 |
| reasoning | 3.183x | 5.32 |
| roleplay | 2.455x | 3.96 |
| stem | 2.208x | 3.55 |
| writing | 2.672x | 4.27 |

Peak VRAM with `Qwen3.8-27B-UD-Q4_K_M` target, winning draft, and `q8_0` KV cache (`-c 4096`): `20682 MiB`.

## Run it

<!-- oneiron-release-pictures middle-2 -->
![Worked extraction example showing Qwen3.8-27B checking a parallel Kapitsa DFlash2 Q8_0 burst in one pass, catching a wrong city guess and writing the exact token (0 divergences above 0.50 logit margin across 80 prompts).](pictures/middle-2.webp)
<!-- /oneiron-release-pictures -->

Requires `llama.cpp` `b12377` or newer (`--spec-type draft-dflash2`).

```bash
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir .
hf download oneiron-dev/Qwen3.8-27B-DFlash2-Kapitsa-GGUF \
  qwen3.8-27b-dflash2-kapitsa-Q8_0.gguf --local-dir .

llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  -md qwen3.8-27b-dflash2-kapitsa-Q8_0.gguf \
  -ngl 99 -ngld 99 -c 4096 -np 1 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  --spec-draft-p-min 0 --port 18080
```

For non-greedy sampling, add `--spec-draft-sampling probabilistic`.

## Files

- `qwen3.8-27b-dflash2-kapitsa-Q8_0.gguf` (2,056,412,992 bytes, SHA-256 `ce9da3cd751abf6f151f6ca947348bbd8f6c598a0292a4f25db3441f68a87ed4`): `Q8_0` conversion of `nace-ai/Qwen3.8-27B-DFlash2-Kapitsa` (`apache-2.0`; shares target embeddings and `lm_head`).
- `qwen3.8-27b-dflash2-kapitsa-Q4_K_M.gguf` (1,143,004,992 bytes, SHA-256 `32302cdcef03dd2a96b4ca9d21a5ded1b7701deb0a1ad2f1f1f55eb95650d47a`): `Q4_K_M` conversion of `nace-ai/Qwen3.8-27B-DFlash2-Kapitsa` (`apache-2.0`; shares target embeddings and `lm_head`).

## Limits

<!-- oneiron-release-pictures middle-3 -->
![Held-out measurements and limits on RTX 4090: Kapitsa DFlash2 Q8_0 reaches 129.67 tok/s (2.698x vs plain, up to 3.638x on math) in 20682 MiB peak VRAM, with concurrency, greedy near-tie, and task-fit limits.](pictures/middle-3.webp)
<!-- /oneiron-release-pictures -->

- **High concurrency:** For two to four concurrent slots pass `-kvu --cache-ram 0 --no-cache-idle-slots --spec-draft-n-max 4`. Under heavy batching, plain batched decode is faster.
- **Greedy near-ties:** Multi-row verification can flip near-tie argmaxes in quantized matmuls. Every differing prompt in the held-out run was replayed sequentially on the plain target and confirmed to have `0` divergences with logit margin above `0.50`.

Converted, verified, and measured by [Oneiron](https://oneiron.dev) (`oneiron-dev`).

## Agent session data
The agent research sessions behind this release (plans, experiments, measured results) can be licensed. Contact: contact@oneiron.dev

<!-- oneiron-release-pictures footer -->
![The Oneiron footer: the emblem of neon and the Oneiron logo; made by neon, an Oneiron open-models company, with the address huggingface.co/oneiron-dev/Qwen3.8-27B-DFlash2-Kapitsa-GGUF.](pictures/footer.webp)
<!-- /oneiron-release-pictures -->
