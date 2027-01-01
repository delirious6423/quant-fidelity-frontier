---
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: mlx-vlm
pipeline_tag: text-generation
tags:
  - mlx
  - mlx-vlm
  - omlx
  - oq4e
  - gemma4
  - gemma-4-26b-a4b
  - apple-silicon
  - coding
  - agentic
  - moe
  - mtp
  - lora
  - model-soup
  - orpo
  - sft
  - 4-bit
  - en
  - de
license: apache-2.0
---

# KraftsCoder-26B-A4B-v0.3-oQ4e-mtp

**KraftsCoder v0.3** is a coding and agentic-execution tuned **Gemma 4 26B-A4B** (`Gemma4ForConditionalGeneration`, MoE) model quantized to **oQ4e** (4-bit mixed-precision affine, `group_size=64` with higher-precision sensitive layers) for **Apple Silicon / oMLX**, bundled with a **Jundot MTP head** (`model-mtp.safetensors`, 801 MiB / 839.4 MB, 48 tensors) for fast speculative decoding.

## Composition & Training Recipe

This release is the **`v0.3.6-soup`** winner from a 10-build systematic evaluation sweep:

- **Base model:** `google/gemma-4-26B-A4B-it` (BF16)
- **Model Soup (FP32 linear weight merge):**
  - **`0.65` × `v0.3.2-s0175`**: Dense LoRA (`r=32`, effective merge scale `0.35`), trained with SFT (`1,762` examples) + ORPO (`581` preference pairs) using **native Gemma 4 thought tags** (`<|channel>thought\n...\n<channel|>`).
  - **`0.35` × `v0.3.5-moe`**: Expert-LoRA (`361.6M` trainable params — `r=8` across 90 `LoRASwitchLinear` MoE expert modules + `r=32` dense attention/MLP).
- **Quantization:** `oQ4e` via `oMLX` (4-bit affine, `group_size=64`, sensitive embeddings/layers preserved at 5–8 bit).
- **Speculative Decoding Head:** `Jundot` MTP head attached as `model-mtp.safetensors` (`801 MiB`, 48 tensors).

### Key Technical Notes

- **Native thought format:** Gemma 4's `chat_template.jinja` uses `<|channel>thought\n...\n<channel|>`, not `<think>...</think>`. Using native tags eliminates premature cutoffs and keeps thinking budgets clean.
- **MTP vs. DFlash2:** A separate DFlash2 distillation study on Gemma 4 26B-A4B (`v4`, 280k on-policy target tokens, `embed_scale=53.066` & logit-shift fixes) reached `40.2–48.3%` accept rate (`95.7 / 88.1 / 59.4 / 51.3 tok/s`). The transplanted **Jundot MTP head** significantly outperformed DFlash2 at **`84.7–86.8%` accept rate** (`125.9 / 111.1 / 92.3 / 69.1 tok/s`, measured on `v0.3.2` with the identical MTP head). Therefore, this release ships with **MTP enabled and no DFlash2 drafter**.

## Recommended oMLX Runtime Settings

| Setting | Value | Notes |
| :--- | :--- | :--- |
| `mtp_enabled` | `true` | Uses bundled `model-mtp.safetensors` |
| `dflash_enabled` | `false` | MTP is faster on Gemma 4 26B-A4B |
| `thinking_budget_enabled` | `true` | Prevents rare runaway thought loops |
| `thinking_budget_tokens` | `4096` | Cuts `DT-32` runtime by `~54%` with no loss in pass rate |
| `temperature` / `top_p` / `top_k` | `1.0` / `0.95` / `64` | Gemma 4 default sampling |

## Benchmark Results

Measured locally on Apple Silicon (`oMLX`, MTP enabled):

### Agentic End-to-End (`AE-01..05`, Thinking Mode)

| Model | Pass Rate | Total Wall Time | Speedup vs. Base |
| :--- | :---: | ---: | :---: |
| `google/gemma-4-26B-A4B-it` (oQ4e + MTP) | 4/5 (`AE-05` timeout) | `403.0 s` | 1.00× |
| `KraftsCoder-26B-A4B-v0.3.2-s0175-oQ4e` | 5/5 | `172.9 s` | 2.33× |
| **`KraftsCoder-26B-A4B-v0.3-oQ4e-mtp` (`v0.3.6-soup`)** | **5/5** | **`131.1 s`** | **3.07× (`−67.5%`)** |

Per-task wall times for `v0.3.6-soup`: `AE-01`: `22.1s`, `AE-02`: `22.9s`, `AE-03`: `31.8s`, `AE-04`: `12.5s`, `AE-05`: `41.8s` (all `PASS`).

### Deterministic German Praxis Suite (`DT-32`)

| Model | Mode | Pass Rate | Wall Time |
| :--- | :--- | :---: | ---: |
| `google/gemma-4-26B-A4B-it` (oQ4e + MTP) | thinking (unbounded) | 25/32 | `13m43s` |
| `KraftsCoder-26B-A4B-v0.3.2-s0175-oQ4e` | thinking (`tb=4096`) | 25/32 | `10m29s` |
| **`KraftsCoder-26B-A4B-v0.3-oQ4e-mtp` (`v0.3.6-soup`)** | **thinking (`tb=4096`)** | **25/32** | **`10m13s`** |
| **`KraftsCoder-26B-A4B-v0.3-oQ4e-mtp` (`v0.3.6-soup`)** | **no-thinking** | **25/32** | **`3m39s`** |

Notable deterministic gains over Base `Gemma 4 26B` (`thinking`, `tb=4096`):
- `DT-02` (Refactoring): `FAIL (2/3)` → **`PASS (3/3)`**
- `DT-10` (JSON-Schema & Escaping): `FAIL (0/1, 76.3s)` → **`PASS (1/1, 26.2s)`**
- `DT-05` (SEARCH/REPLACE): `59.7s` → **`29.7s`** (`2/2 PASS`)
- `DT-07` (Log-Parser & ReDoS): `88.7s` → **`41.1s`** (`1/1 PASS`)

Remaining `DT-32` fails (thinking, `tb=4096`): `DT-01` (2/3), `DT-03` (0/1), `DT-14` (2/5), `DT-17` (0/1), `DT-23` (3/4), `DT-25` (4/5), `DT-29` (2/3).

> **Note:** Full `oMLX 8/8` (`32k` context) accuracy suite has not yet been completed for v0.3 under `batch_size=1` and is therefore not reported here.

### Decoding Speed (`Jundot` MTP, `oMLX`, single-stream)

Measured on `v0.3.2-s0175-oQ4e` (same `Jundot`-MTP head used in `v0.3.6-soup`):

| Prompt Tokens | TTFT | Generation Speed (`TG`) | E2E |
| ---: | ---: | ---: | ---: |
| `1,481` | `110.9 ms` | `125.9 tok/s` | `4.18 s` |
| `8,682` | `133.1 ms` | `111.1 tok/s` | `4.74 s` |
| `34,602` | `260.0 ms` | `92.3 tok/s` | `5.81 s` |
| `64,842` | `22,583.9 ms` | `69.1 tok/s` | `30.00 s` |

## Lineage & Credits

- Base model: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- MTP head (`model-mtp.safetensors`): **Jundot** (Gemma 4 26B-A4B MTP head)
- Quantization & runtime: **oMLX** (`oQ4e`)
- Fine-tuning & evaluation pipeline: **KraftsCoder v0.3** (`pepebe`)
