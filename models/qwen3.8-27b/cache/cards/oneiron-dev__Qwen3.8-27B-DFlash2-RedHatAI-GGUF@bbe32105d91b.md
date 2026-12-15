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
  - qwen3.8
---

<!-- oneiron-release-pictures header -->
![The Oneiron header: the logo, the word oneiron, the emblem of neon and this release's name, Qwen3.8-27B-DFlash2-RedHatAI-GGUF, with its line: VocaTrim d2t-98K speeds Qwen3.8-27B RedHatAI to 156.80 tok/s (3.101x vs plain) on 4090.](pictures/header.webp)
<!-- /oneiron-release-pictures -->

# Qwen3.8-27B DFlash2-RedHatAI draft (GGUF, v2 VocaTrim)

<!-- oneiron-release-pictures middle-1 -->
![Overview of Qwen3.8-27B DFlash2-RedHatAI (GGUF, v2 VocaTrim): Q4_0-mix with a 98304-token d2t Q4_0 head and 2048-token sliding window speeds single-user decoding from 50.56 to 156.80 tok/s (3.101x vs plain, 1.029x vs v1) inside 19126 MiB peak VRAM on RTX 4090.](pictures/middle-1.webp)
<!-- /oneiron-release-pictures -->

GGUF builds of the `RedHatAI/Qwen3.8-27B-speculator.dflash2` speculative draft model (bounded 2048-token sliding-window attention) for `Qwen/Qwen3.8-27B` in upstream `llama.cpp`, licensed `apache-2.0`.

What changed in v2: added `qwen38-27b-redhatai-dflash2-q4mix-d2t96k-hQ4_0.gguf`, a `Q4_0-mix` body (`Q8_0` selector and causal convolution projections) paired with a stock `llama.cpp` `98304`-token `d2t` trimmed `Q4_0` draft head. On held-out MT-Bench 80, it reaches `156.80 tok/s` (`3.101x` over plain `Qwen3.8-27B-UD-Q4_K_M`, `1.029x` over the full-vocabulary `Q4_K_M` v1 draft) in `19126 MiB` peak VRAM on one RTX 4090.

Load either file beside `Qwen3.8-27B-UD-Q4_K_M.gguf` with `-md` and `--spec-type draft-dflash2`; no engine patches or client changes are needed.

## Held-out benchmark (RTX 4090, upstream `llama.cpp`)

Measured in run `NE-327-qwen38-27b-redhatai-vocatrim-d2t-r2` on `question.jsonl` (80 untouched MT-Bench prompts across 8 balanced categories, greedy decoding, single user, `--spec-draft-n-max 7`, `q8_0` KV cache). Arms ran in category-balanced four-block `A/B/B/A` order with two cold-start plain baselines (A/A spread: `0.16%`).

| Arm | Weighted tok/s | vs Plain (bootstrap CI) | vs v1 `Q4_K_M` | Live acc. len | ms / step | Peak VRAM (MiB) | Large-margin div |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain target (two cold runs) | 50.56 | baseline | — | — | 19.78 | — | — |
| Full-vocab `Q4_K_M` (v1) | 152.39 | 3.014x [2.866, 3.177] | baseline | 4.32 | 28.37 | 18616 | 0 |
| `Q4_0-mix` + `d2t-64K` `Q4_0` head | 153.12 | 3.028x [2.876, 3.198] | 1.005x | 4.19 | 27.35 | 18972 | 0 |
| **`Q4_0-mix` + `d2t-98K` `Q4_0` head (v2)** | **156.80** | **3.101x [2.950, 3.269]** | **1.029x** | **4.30** | **27.40** | **19126** | **0** |

### Breakdown by category (`Q4_0-mix` + `d2t-98K` `Q4_0` head)

| Category | vs Plain | Live acc. len | ms / step |
|---|---:|---:|---:|
| coding | 3.506x | 4.87 | 27.45 |
| extraction | 4.134x | 5.78 | 27.67 |
| humanities | 2.490x | 3.44 | 27.29 |
| math | 4.045x | 5.63 | 27.51 |
| reasoning | 3.323x | 4.61 | 27.44 |
| roleplay | 2.533x | 3.50 | 27.30 |
| stem | 3.077x | 4.26 | 27.37 |
| writing | 2.609x | 3.61 | 27.33 |

### Non-greedy sampling (`T=1.0`, `top_p=0.95`, `top_k=20`, 16 prompts)

- Plain target: `50.62 tok/s`
- Probabilistic draft (`--spec-draft-sampling probabilistic`): `144.98 tok/s` (`2.864x`, `3.97` live acc. len)
- Greedy draft (`--spec-draft-sampling greedy`): `141.01 tok/s` (`2.786x`, `3.85` live acc. len)

## Run it

<!-- oneiron-release-pictures middle-2 -->
![Worked extraction example showing Qwen3.8-27B checking a parallel RedHatAI v2 Q4_0-mix d2t-98K burst in one forward pass, catching a wrong city guess and writing the exact token (50.56 to 156.80 tok/s 80-prompt avg).](pictures/middle-2.webp)
<!-- /oneiron-release-pictures -->

Requires `llama.cpp` with `--spec-type draft-dflash2`.

```bash
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir .
hf download oneiron-dev/Qwen3.8-27B-DFlash2-RedHatAI-GGUF \
  qwen38-27b-redhatai-dflash2-q4mix-d2t96k-hQ4_0.gguf --local-dir .

llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  -md qwen38-27b-redhatai-dflash2-q4mix-d2t96k-hQ4_0.gguf \
  -ngl 99 -ngld 99 -c 4096 -np 1 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --spec-draft-p-min 0 --port 18080
```

For non-greedy sampling, add `--spec-draft-sampling probabilistic`.

## Files

- `qwen38-27b-redhatai-dflash2-q4mix-d2t96k-hQ4_0.gguf` (1,504,736,160 bytes, SHA-256 `ff8b133b9e05a07ca914c5ed0fff9dac956c96e91b5c227979cbf1f33ea06f6d`): `Q4_0-mix` body with a `98304`-token `d2t` `Q4_0` draft head (fastest).
- `qwen38-27b-redhatai-dflash2-Q4_K_M.gguf` (1,172,501,312 bytes, SHA-256 `6bc8b27f3f88aa8c3c978afabdc246fd7b1bfa346365b26e40efa1aa8427367f`): full-vocabulary `Q4_K_M` draft sharing the target `lm_head` (lowest VRAM at `18616 MiB`).

## Limits

<!-- oneiron-release-pictures middle-3 -->
![Held-out measurements and limits on RTX 4090: RedHatAI v2 Q4_0-mix d2t-98K reaches 156.80 tok/s (3.101x vs plain, 1.029x vs v1, up to 4.134x on extraction) in 19126 MiB peak VRAM with 0.16% A/A spread, plus concurrency and greedy near-tie limits.](pictures/middle-3.webp)
<!-- /oneiron-release-pictures -->

- **Reduced-vocabulary `d2t` head:** The `98304`-token draft head only proposes tokens inside its kept table; the full target verifies every step so the output distribution stays exact, and rare tokens outside the table fall back to target verification. The full-vocabulary `Q4_K_M` file stays in this repo alongside it.
- **Memory trade-off:** The embedded `Q4_0` draft head adds roughly `510 MiB` of VRAM over the target-shared `Q4_K_M` draft (`19126 MiB` vs `18616 MiB` peak); pick the full-vocabulary `Q4_K_M` file if VRAM is tight.
- **High concurrency:** Under heavy parallel batching, plain batched decode is faster than speculative decoding.
- **Greedy near-ties:** Multi-row verification can flip near-tie argmaxes in quantized matmuls. On 32 replayed differing prompts for each arm, max logit margin was `0.1481` (`0` divergences above `0.50`).

Converted, verified, and measured by [Oneiron](https://oneiron.dev) (`oneiron-dev`).

## Agent session data
The agent research sessions behind this release (plans, experiments, measured results) can be licensed. Contact: contact@oneiron.dev

<!-- oneiron-release-pictures footer -->
![The Oneiron footer: the emblem of neon and the Oneiron logo; made by neon, an Oneiron open-models company, with the address huggingface.co/oneiron-dev/Qwen3.8-27B-DFlash2-RedHatAI-GGUF.](pictures/footer.webp)
<!-- /oneiron-release-pictures -->
