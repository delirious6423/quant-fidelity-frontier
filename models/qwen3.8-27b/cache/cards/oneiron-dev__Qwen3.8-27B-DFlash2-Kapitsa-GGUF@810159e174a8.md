---
license: apache-2.0
base_model:
  - Qwen/Qwen3.8-27B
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
  - qwen3.8
---

<!-- oneiron-release-pictures header -->
![The Oneiron header: the logo, the word oneiron, the emblem of neon and this release's name, Qwen3.8-27B-DFlash2-Kapitsa-GGUF, with its line: VocaTrim d2t-98K speeds Qwen3.8-27B Kapitsa to 142.64 tok/s (2.879x vs plain) on 4090.](pictures/header.webp)
<!-- /oneiron-release-pictures -->

# Qwen3.8-27B DFlash2-Kapitsa draft (GGUF, v2 VocaTrim)

<!-- oneiron-release-pictures middle-1 -->
![Overview of Qwen3.8-27B DFlash2-Kapitsa v2 VocaTrim (GGUF): Q4_0-mix with a 98304-token d2t Q4_0 head speeds single-user decoding from 49.55 to 142.64 tok/s (2.879x vs plain) inside 20316 MiB peak VRAM on RTX 4090.](pictures/middle-1.webp)
<!-- /oneiron-release-pictures -->

GGUF builds of the `nace-ai/Qwen3.8-27B-DFlash2-Kapitsa` speculative draft model for `Qwen/Qwen3.8-27B` in upstream `llama.cpp`, licensed `apache-2.0`.

What changed in v2: added `qwen38-27b-kapitsa-dflash2-q4mix-d2t96k-hQ4_0.gguf`, a `Q4_0-mix` body (`Q8_0` selector and causal convolution projections) paired with a stock `llama.cpp` `98304`-token `d2t` trimmed `Q4_0` draft head. On held-out MT-Bench 80, it reaches `142.64 tok/s` (`2.879x` over plain `Qwen3.8-27B-UD-Q4_K_M`, `1.030x` over the full-vocabulary `Q8_0` v1 draft) while cutting file size from `2,056,412,992` bytes to `1,475,239,840` bytes and peak VRAM from `20674 MiB` to `20316 MiB`.

Load either file beside `Qwen3.8-27B-UD-Q4_K_M.gguf` with `-md` and `--spec-type draft-dflash2`; no engine patches or client changes are needed.

## Held-out benchmark (RTX 4090, upstream `llama.cpp`)

Measured in run `NE-326-qwen38-27b-kapitsa-vocatrim-d2t-r5` on `question.jsonl` (80 untouched MT-Bench prompts across 8 balanced categories, greedy decoding, single user, `--spec-draft-n-max 15`, `q8_0` KV cache). Arms ran in category-balanced four-block `A/B/B/A` order with two cold-start plain baselines (A/A spread: `0.10%`).

| Arm | Weighted tok/s | vs Plain (bootstrap CI) | vs v1 `Q8_0` | Live acc. len | ms / step | Peak VRAM (MiB) | Large-margin div |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain target (two cold runs) | 49.55 | baseline | — | — | 20.18 | — | — |
| Full-vocab `Q8_0` (v1) | 138.50 | 2.795x [2.603, 3.017] | baseline | 4.71 | 33.97 | 20674 | 0 |
| `Q8_0` + `d2t-98K` `Q8_0` head | 139.92 | 2.824x [2.630, 3.049] | 1.010x | 4.68 | 33.42 | 21376 | 0 |
| **`Q4_0-mix` + `d2t-98K` `Q4_0` head (v2)** | **142.64** | **2.879x [2.688, 3.099]** | **1.030x** | **4.63** | **32.47** | **20316** | **0** |

### Breakdown by category (`Q4_0-mix` + `d2t-98K` `Q4_0` head)

| Category | vs Plain | Live acc. len | ms / step |
|---|---:|---:|---:|
| coding | 3.386x | 5.51 | 32.82 |
| extraction | 4.476x | 7.34 | 33.09 |
| humanities | 2.143x | 3.43 | 32.27 |
| math | 4.480x | 7.34 | 33.03 |
| reasoning | 3.250x | 5.24 | 32.52 |
| roleplay | 2.172x | 3.46 | 32.15 |
| stem | 2.734x | 4.38 | 32.36 |
| writing | 2.289x | 3.66 | 32.26 |

### Non-greedy sampling (`T=1.0`, `top_p=0.95`, `top_k=20`, 16 prompts)

- Plain target: `49.79 tok/s`
- Greedy draft (`--spec-draft-sampling greedy`): `124.88 tok/s` (`2.508x`, `3.94` live acc. len)
- Probabilistic draft (`--spec-draft-sampling probabilistic`): `123.89 tok/s` (`2.488x`, `3.97` live acc. len)

## Run it

<!-- oneiron-release-pictures middle-2 -->
![Worked extraction example showing Qwen3.8-27B checking a parallel Kapitsa v2 d2t-98K draft burst in one pass, catching a wrong city guess and writing the exact token (0 divergences above 0.50 logit margin across 80 prompts).](pictures/middle-2.webp)
<!-- /oneiron-release-pictures -->

Requires `llama.cpp` with `--spec-type draft-dflash2`.

```bash
hf download unsloth/Qwen3.8-27B-GGUF \
  Qwen3.8-27B-UD-Q4_K_M.gguf --local-dir .
hf download oneiron-dev/Qwen3.8-27B-DFlash2-Kapitsa-GGUF \
  qwen38-27b-kapitsa-dflash2-q4mix-d2t96k-hQ4_0.gguf --local-dir .

llama-server -m Qwen3.8-27B-UD-Q4_K_M.gguf \
  -md qwen38-27b-kapitsa-dflash2-q4mix-d2t96k-hQ4_0.gguf \
  -ngl 99 -ngld 99 -c 4096 -np 1 -fa on \
  --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  --spec-draft-p-min 0 --port 18080
```

For non-greedy sampling, add `--spec-draft-sampling probabilistic`.

## Files

- `qwen38-27b-kapitsa-dflash2-q4mix-d2t96k-hQ4_0.gguf` (1,475,239,840 bytes, SHA-256 `43c9e3956dd4c5f78f5eac57bd5f8643928c021194bd70d652a663544f43f502`): `Q4_0-mix` body with a `98304`-token `d2t` `Q4_0` draft head (fastest and smallest).
- `qwen38-27b-kapitsa-dflash2-Q8_0.gguf` (2,056,412,992 bytes, SHA-256 `917e850ccfd71c3dc0fc6a09f9622c4ce339eabdb542864cf4f22e0f58568431`): full-vocabulary `Q8_0` draft sharing the target `lm_head`.

## Limits

<!-- oneiron-release-pictures middle-3 -->
![Held-out measurements and limits on RTX 4090: Kapitsa v2 Q4_0-mix d2t-98K reaches 142.64 tok/s (2.879x vs plain, up to 4.480x on math) in 20316 MiB peak VRAM with 0.10% A/A spread and 0 large-margin divergences across 32 replayed prompts.](pictures/middle-3.webp)
<!-- /oneiron-release-pictures -->

- **Reduced-vocabulary `d2t` head:** The `98304`-token draft head only proposes tokens inside its kept table; the full target verifies every step so the output distribution stays exact, and rare tokens outside the table fall back to target verification. The full-vocabulary `Q8_0` file stays in this repo alongside it.
- **Memory and long context:** Loading a draft uses extra VRAM alongside the 27B target (`20316 MiB` peak); if you need longer context on a 24 GiB card, drop `-md` or prefer the smaller sliding-window RedHatAI draft.
- **High concurrency:** Under heavy parallel batching, plain batched decode is faster than speculative decoding.
- **Greedy near-ties:** Multi-row verification can flip near-tie argmaxes in quantized matmuls. On 32 replayed differing prompts for each arm, max logit margin was `0.1659` (`0` divergences above `0.50`).

Converted, verified, and measured by [Oneiron](https://oneiron.dev) (`oneiron-dev`).

## Agent session data
The agent research sessions behind this release (plans, experiments, measured results) can be licensed. Contact: contact@oneiron.dev

<!-- oneiron-release-pictures footer -->
![The Oneiron footer: the emblem of neon and the Oneiron logo; made by neon, an Oneiron open-models company, with the address huggingface.co/oneiron-dev/Qwen3.8-27B-DFlash2-Kapitsa-GGUF.](pictures/footer.webp)
<!-- /oneiron-release-pictures -->
