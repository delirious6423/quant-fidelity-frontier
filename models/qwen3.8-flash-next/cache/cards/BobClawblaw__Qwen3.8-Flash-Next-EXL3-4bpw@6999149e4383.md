---
base_model: Qwen/Qwen3.8-Flash-Next
license: other
license_name: qwen-community-1.0
license_link: LICENSE
tags:
  - exl3
  - tensorfold
  - metal4
  - qwen4
  - apple-silicon
  - 4bit
  - moe
  - vision
library_name: tensorfold
thumbnail: https://huggingface.co/BobClawblaw/Qwen3.8-Flash-Next-EXL3-4bpw/resolve/main/social-card.png
---

# Qwen3.8-Flash-Next (EXL3 4.0 bpw, Metal 4 NAX)

![Qwen3.8-Flash-Next-EXL3-4bpw](social-card.png)

> **Mirrors:** Recipes, live telemetry, and cloneable Git repositories are also hosted at [recipes.c21r.com](https://recipes.c21r.com/) in addition to GitHub (use the `recipes.c21r.com` mirror links if GitHub is unavailable).

Full-Hessian EXL3 (`4.0 bpw`, `mul1` codebook, TensorFold EXL3 quantizer v3) quantization of the official [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) checkpoint, engineered to run natively at **1M (`1,048,576`) context** on a single **256 GB Apple M5 Ultra** with **Metal 4 NAX**, **Q8 backbone**, **disk-mapped FP8 PLE**, **vision**, and **DFlash2 speculative drafting** (`incoai/Qwen3.8-Flash-Next-DFlash2`).

- **Live Telemetry & Qualification Dossier**: [`recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5`](https://recipes.c21r.com/target/qwen38-flashnext-exl3-4bpw-v3-m5/20261214-132018-quick/) | [10-Question Logic Gate (Before/After + CoT)](https://recipes.c21r.com/logic/qwen38-flashnext-exl3-4bpw-v3-m5/)
- **Recipe, scripts & full evidence**: [`BobClawblaw/qwen38-flashnext-exl3-4bpw-m5-ultra`](https://github.com/BobClawblaw/qwen38-flashnext-exl3-4bpw-m5-ultra) ([mirror](https://recipes.c21r.com/recipe/qwen38-flashnext-exl3-4bpw-m5-ultra/))
- **Engine**: [`BobClawblaw/TensorFold`](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen38-exl3-metal4-decode) ([mirror](https://recipes.c21r.com/BobClawblaw/TensorFold/)) ([TensorFold PR #8049](https://github.com/ashhart/TensorFold/pull/8049), rebased onto upstream `main` `1ce28b96`, commits `1696ad43` / `1e41bfb3`)
- **Recommended drafter**: [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)

## Quantization Details

- **Base model**: `Qwen/Qwen3.8-Flash-Next` (48 layers: 36 GDN linear + 12 QSA sparse attention, 512 routed experts, top-10, `hidden_size=2560`, `moe_intermediate_size=640`, native vision tower, 20M-entry FP8 PLE table)
- **Routed experts (`experts-L00..L47.safetensors`)**: EXL3 `4.0 bpw` (`mul1`, `halves=8`), calibrated with TensorFold EXL3 v3 quantizer (`--exact`, `--per-group-g`, `--intra-tile-weights`, `--block-actorder`, `--swiglu-balance`, `--adaptive-eb`, `--lam-gu-eye 0.02`, `--dn-suh-alpha 0.10`, 48x1024 mixed calibration)
- **Preserved verbatim BF16**: Backbone (`backbone-bf16-01/02.safetensors`), MTP head (`mtp-bf16.safetensors`), vision tower (`vision-bf16.safetensors`)
- **Preserved FP8 PLE**: `ple-fp8-01..08.safetensors` (`51.2 GB`, disk-mapped and warmed into macOS page cache at boot)
- **Total on disk**: `~119 GiB` (`~73 GB` GPU weights + `51.2 GB` PLE)
- **1M context config**: `text_config.max_position_embeddings` is set to `1048576` (up from `262144`). Native RoPE geometry (`rope_theta = 10,000,000`, `partial_rotary_factor = 0.25`, `rope_type = "default"`) generalizes cleanly to 1M without YaRN; verified at **12/12 (100%)** multi-depth 3-needle NIAH recall across `358k`, `418k`, `611k`, and `997k` tokens.

## Verified Results (1x 256 GB Apple M5 Ultra, `--context 1048576`, DFlash2 ON, Rebased `1ce28b96` + `1e41bfb3` / `1696ad43`)

| Check | Result |
|---|---|
| **10-Question Logic Gate (Thinking Off / Thinking On)** | **10/10 (100.0%)** (`154.4 tok/s`) / **10/10 (100.0%)** (`127.3 tok/s`, 0 leaks) |
| **GSM8K-50 (Thinking Off)** | **49/50 (98.0%)** (`166.1 tok/s`, 0 cut) |
| **MMLU (57 subjects, Thinking Off)** | **49/57 (86.0%)** (`121.3 tok/s`) |
| **Speculative Decoding (DFlash2 vs Plain)** | **`144.1`** vs `81.0 tok/s` (**`1.78x`**, up to **`174.9 tok/s`** structured / **`2.16x`**), **4/4 EXACT greedy parity** (`3.25 tok/round`) |
| **Built-in Vision Check (6 cases)** | **6/6 (100.0%)** (`98.2 tok/s`) |
| **Structured Output / Tools / Sampling / Turns** | **18/18** structured (`12/12` drafted == plain), **5/5** tools, **9/9** seeded sampling, **4/4** Hermes agentic (`90.2%` warm cache) |
| **Cold Prefill (`4K / 8K / 16K / 32K`)** | **`3,383.3`** / **`3,246.1`** / **`3,150.8`** / **`3,064.9 tok/s`** |
| **RULER `c=1` @ 1M context (fresh / after)** | Code **`183.0` / `184.7`** / List **`169.1` / `173.2`** / Structured **`145.6` / `142.9`** / Prose **`120.2` / `111.0 tok/s`** (`0.06-0.17s` TTFT) |
| **Multi-depth 3-needle NIAH (`358k / 418k / 611k / 997k`)** | **12/12 (100%)** (`127.5 tok/s` decode at `418k`) |
| **Live 48k cached multi-turn (`thinking=True`, `effort=low`)** | **`0.099-0.155s` TTFT**, **`112-206.7 tok/s`** decode |

## Quick Serve (TensorFold Metal 4)

```bash
# Optional: pre-warm the 51.2 GB FP8 PLE shards into macOS page cache
(cat /path/to/Qwen3.8-Flash-Next-EXL3-4bpw/ple-fp8-*.safetensors > /dev/null &)

TF_METAL4=1 TF_QWEN4_Q8_BACKBONE=1 TF_PLE_READAHEAD=0 \
tensorfold-native serve \
  /path/to/Qwen3.8-Flash-Next-EXL3-4bpw \
  --drafter /path/to/Qwen3.8-Flash-Next-DFlash2 \
  --name Qwen3.8-Flash-Next-EXL3-4bpw \
  --host 0.0.0.0 --port 8888 \
  --parallel 1 --context 1048576 --max-tokens 32768 \
  --no-thinking --temperature 0.7 --top-p 0.95 --top-k 20 \
  --loop-guard --prompt-cache-gib 12 --keep-warm 86400 \
  --vision --vision-urls --vision-image-tokens 4096 --vision-max-images 4
```
