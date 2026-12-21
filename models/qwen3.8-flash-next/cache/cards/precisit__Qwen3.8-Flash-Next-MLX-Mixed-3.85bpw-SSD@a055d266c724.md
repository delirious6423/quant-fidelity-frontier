---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
  - mlx-vlm
  - apple-silicon
  - qwen4_exp
  - qwen3.8
  - qwen3.8-flash-next
  - moe
  - mixture-of-experts
  - multimodal
  - vision
  - quantization
  - mixed-precision
  - reasoning
  - tool-calling
  - long-context
  - mtp
  - segkgb
  - ple-storage
  - ssd-offload
---

# Qwen3.8 Flash Next MLX Mixed 3.85bpw SSD

[![Bit allocation of model](https://og.tensorlens.dev/latest/og-v1/precisit/Qwen3.8-Flash-Next-MLX-Mixed-3.85bpw-SSD.png)](https://tensorlens.dev/precisit/Qwen3.8-Flash-Next-MLX-Mixed-3.85bpw-SSD)

A sensitivity-allocated mixed-precision MLX quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `812d96e10a0dd82b69d749e68693698cf6c36daa`, **180B total parameters / 335.28 GiB BF16**) for Apple Silicon, **including the untouched BF16 vision tower** (images + text), **all 512 routed experts per layer (zero expert pruning)**, **MTP head weights**, and **bit-exact NVMe SSD-PLE (`group_size=32`) n-gram streaming support**.

**64 GB Mac SSD-PLE Breakthrough Tier** — runs the complete 180B multimodal model (512/512 experts, zero pruning, untouched BF16 vision tower) live on a stock **64 GB Mac** (~50.9 GiB load RAM / 51.75 GiB @ 1.6k ctx, 32.1 tok/s on M5 Pro) while still statistically beating 105.5 GiB uniform 4-bit on true BF16 KL (-6.98%, p=0.0011) and HumanEval+ (95.0% vs 93.3%).

| | |
|---|---|
| Quantization | Mixed-precision affine allocated by full-BF16 O(1-layer) `SegKGB` directly on the 335.28 GiB BF16 checkpoint in `18.05 GiB` peak RAM (multi-axis EN + Code + Math minimax RDO, decision-margin weighting β = 1.0, zero manual floors) |
| Bit-width mix (722 LM units) | `2@128`: 5, `2@64`: 4, `3@128`: 67, `3@64`: 18, `4@128`: 4, `4@32`: 128, `4@64`: 1, `5@64`: 97, `6@64`: 213, `8@32`: 88, `8@64`: 97 |
| N-gram PLE table (128 shards, width 160) | Uniform `4@32` (`29.80 GiB`), bit-exact `ple_storage` NVMe SSD streaming verified (`max_abs_diff = 0.0`) |
| Kept unquantized (BF16) | Entire vision tower (333 tensors, 446.6M params, 0.836 GiB, byte-exact to Qwen); MoE routers & shared-expert gates, hyper-connection block-inject weights, DeltaNet `in_proj_a`/`in_proj_b`, sparse-attention indexer, norms and conv1d; n-gram hash buffers stay I64 |
| Payload | 86,833,831,448 bytes (80.87 GiB), 17 shards |
| Effective size | **3.859 bits/parameter** over all 179,999,981,459 checkpoint parameters (scales, biases, BF16 vision tower, and MTP included) |
| Load mode | **NVMe SSD-PLE streaming enabled by default** (`4@32` n-gram table, `29.80 GiB` streamed from NVMe SSD via `ple-store.json`, **~49.76 GiB** load RAM — **live-verified on a stock 64 GB Mac mini (M5 Pro, 56 GiB wired cap)** at **50.90 GiB** load RAM / **51.75 GiB** peak @ 1.6k context (**32.1 tok/s** decode, **754.6 tok/s** prefill, **8/8 vision probes PASS**)). Resident config (`config.resident.json` + `model.safetensors.index.resident.json`) is also included. |
| Included | Language model (48 layers × 512 experts, 0 pruned), untied `lm_head`, 128-shard n-gram PLE table, untouched BF16 vision tower + image/video processor configs, MTP head weights (`4@64`; dropped by `mlx-vlm` on load), and self-contained `ple-store.json` |

## Why Full-BF16 O(1-layer) SegKGB Helps So Much on Qwen3.8-Flash-Next (180B)

Full-BF16 second-order KL-Fisher sensitivity measurement directly on the 335.28 GiB BF16 checkpoint (`18.05 GiB` peak RAM via O(1-layer) streaming) across all 722 quantizable language-model tensors revealed the same extreme structural sensitivity spread seen in `Qwen4-35B-A3B`:
- The tiny always-active compute spine (`~5.0B` params, `< 2.8%` of total parameters) — especially 4-stream **`hyper_connection`**, **`self_attn`**, **`shared_expert`**, **`lm_head`**, and **`linear_attn`** — dominates quantization error.
- Meanwhile, the **`51.20B`-parameter n-gram PLE table** (`28.4%` of total parameters, `95.37 GiB` BF16) is far less sensitive per byte AND can be streamed bit-identically from NVMe SSD at `group_size=32` (`row_width=160`), freeing `24–30 GiB` of unified memory with zero quality degradation!
- Reallocating bits away from low-sensitivity tensors to protect the always-active spine at `5–8` bits delivers dramatically lower KL divergence against the true 335.3 GiB BF16 model than uniform `4@32` — even when fitting the entire 180B multimodal model onto a **64 GB Mac**!

## Running It

Requires `mlx-vlm` with `qwen4_exp` + `ple_storage` support (load-tested at commit `bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1` with `mlx 0.32.5`):

```sh
pip install "mlx-vlm @ git+https://github.com/Blaizzy/mlx-vlm@bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1"
# Required on macOS for 128-shard mmap SSD-PLE streaming (384 handles > default 256):
ulimit -n 4096
python -m mlx_vlm.generate --model precisit/Qwen3.8-Flash-Next-MLX-Mixed-3.85bpw-SSD \
  --image photo.jpg --prompt "Describe this image." --max-tokens 512
```

### Switching between SSD-PLE (default) and Resident RAM

This repository ships with NVMe SSD-PLE streaming **enabled by default** (`config.json` + `model.safetensors.index.json` + `ple-store.json`), keeping peak RAM around **~50–52 GiB** so the full 180B multimodal model runs comfortably on a **64 GB Mac** with zero expert pruning and untouched BF16 vision.

If you are on a 96–128+ GB Mac and prefer to load the `29.80 GiB` n-gram table into RAM instead, swap the included resident files locally:
```sh
cp config.resident.json config.json
cp model.safetensors.index.resident.json model.safetensors.index.json
```

## Measurements (Apples-to-Apples vs `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` & True 335.3 GiB Full-BF16)

All KL divergence, held-out PPL, and capability benchmarks were run on the **exact same 32,768-token true 335.3 GiB BF16 teacher**, identical prompts, `mlx 0.32.5`, `mlx-vlm bb224121`, greedy decoding (`reasoning_effort=low`, `max_tokens=2048`).

| Metric | True Full-BF16 (335.3 GiB) | `mlx-community/4bit-mtp` (`4@32`, 105.5 GiB) | **This Model** | Delta vs `mlx-community/4bit-mtp` |
|---|---:|---:|---:|---|
| **True `KL(p_BF16 \|\| q)`** (32,768 held-out tok) | `0.00000` | `0.21730` | **`0.20214`** | **`-6.98%`** (`p=0.0011`, `37/64` wins) |
| **Top-1 BF16 Agreement** | `100.00%` | `84.42%` | **`85.67%`** | **`+1.24 pp`** |
| **Held-Out EN PPL** (8.2k tok) | `2.732` | `3.176` | **`3.022`** | **`-0.154`** |
| **Held-Out SV PPL** (8.2k tok) | `5.352` | `5.675` | **`5.713`** | **`+0.038`** |
| **Held-Out Code PPL** (8.2k tok) | `3.378` | `3.696` | **`3.559`** | **`-0.136`** |
| **Held-Out Recent-2026 PPL** (8.2k tok) | `4.105` | `4.414` | **`4.244`** | **`-0.170`** |
| **GSM8K** (`n=60`, greedy, low effort) | — | `59/60` (`98.3%`) | **`59/60` (`98.3%`)** | `+0.00 pp` |
| **HumanEval+** (`n=60`, seed=0, pass@1) | — | `56/60` (`93.3%`) | **`57/60` (`95.0%`)** | `+1.67 pp` |
| **MMLU-Pro** (`n=154`, frozen gate) | — | `125/154` (`81.2%`) | **`119/154` (`77.3%`)** | `-3.90 pp` |
| **Standalone RAM (M5-Pro-64, 64 GB Mac, SSD-PLE)** | — | *OOM (`107.5 GiB`)* | **`50.90 / 51.75 GiB`** | **Fits 64 GB Mac (`56 GiB` cap)!** |
| **Standalone RAM (M5-Max-128, 128 GB Mac, SSD-PLE)** | — | `107.5 / 115.4 GiB` | **`49.76 / 51.74 GiB`** | **`-55.0 GiB` less RAM!** |
| **Speed (M5-Max-128 / M5-Pro-64)** | — | `1,389 / 55.4 tok/s` (`M5-Max-128`) | **`1466 / 46.4 tok/s`** (`M5-Max-128`) · **`755 / 32.1 tok/s`** (`M5-Pro-64`) | Zero SSD-PLE penalty |
| **Vision Probe** (8 synthetic images, greedy) | — | — | **`8/8`** (`333/333` BF16 weights byte-exact) | Sanity check only |

### Speed & Known Limitations

- **Decode throughput vs uniform 4-bit:** Protecting the always-active compute spine at `5–8` bits increases active weight reads per decode token vs uniform `4@32`, trading ≈11–16% single-stream decode speed on M5 Max (`≈46–49 tok/s` vs `55.4 tok/s`) for dramatically lower BF16 KL divergence — while achieving faster prefill (`≈1,462–1,466` vs `1,389 tok/s`) and far lower memory usage.
- **macOS file descriptor limit for SSD-PLE:** When SSD-PLE streaming is enabled, `mlx-vlm` mmaps 384 tensors across 128 n-gram shards; run `ulimit -n 4096` in your shell before loading.
- **Vision & Video:** The 8-item synthetic image probe verifies pixels flow through the processor and untouched BF16 vision tower (`8/8`); video input was not tested.

## How It Was Made

1. Full-BF16 O(1-layer) `SegKGB` sensitivity measured directly on the 335.28 GiB BF16 `Qwen/Qwen3.8-Flash-Next` checkpoint in `18.05 GiB` peak RAM across disjoint EN, Code, and Math calibration slices (`sub4_ple32_13` ladder supporting `width=160` n-gram shards at `g=32`), solved via zero-floor multi-axis minimax RDO.
2. Converted, quantized (with all 333 vision tensors excluded by construction and kept BF16), and packaged as `mlx-vlm-bb224121` with `smt 0.2.0` (`--verify` full byte-level re-derivation on every tensor).
3. Verified with `qwen4moe_levels_receipt.py` (all quantized consumer modules instantiated at exact policy levels), `qwen4moe_vl_receipt.py` (`333/333` vision weights byte-identical + `8/8` image probe), and `qwen4moe_ple_storage_check.py` (bit-exact `max_abs_diff = 0.0` resident vs SSD-PLE logits).

`package-manifest.json` has local build paths replaced by `$WORKDIR`; no other bytes differ.

## Feedback & Maintenance

Maintained by Precisit. Please report issues or questions in this repository's Community tab.

## License

Qwen Community License 1.0, matching the upstream `Qwen/Qwen3.8-Flash-Next` license (`LICENSE` included unmodified).
