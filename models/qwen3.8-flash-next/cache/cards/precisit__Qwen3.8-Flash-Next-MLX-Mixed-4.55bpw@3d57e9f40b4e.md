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
---

# Qwen3.8 Flash Next MLX Mixed 4.55bpw

[![Bit allocation of model](https://og.tensorlens.dev/latest/og-v1/precisit/Qwen3.8-Flash-Next-MLX-Mixed-4.55bpw.png)](https://tensorlens.dev/precisit/Qwen3.8-Flash-Next-MLX-Mixed-4.55bpw)

A sensitivity-allocated mixed-precision MLX quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `812d96e10a0dd82b69d749e68693698cf6c36daa`, **180B total parameters / 335.28 GiB BF16**) for Apple Silicon, **including the untouched BF16 vision tower** (images + text), **all 512 routed experts per layer (zero expert pruning)**, **MTP head weights**, and **bit-exact NVMe SSD-PLE (`group_size=32`) n-gram streaming support**.

**128 GB Mac Flagship / 96 GB Mac SSD-PLE Tier** — cuts true 335.3 GiB BF16 KL divergence by **-63.79%** (2.76× lower, 64/64 sequence wins) vs uniform 4-bit while using 10.1 GiB less disk (95.37 GiB) and up to 43.3 GiB less peak RAM with the included 1-command SSD-PLE toggle.

| | |
|---|---|
| Quantization | Mixed-precision affine allocated by full-BF16 O(1-layer) `SegKGB` directly on the 335.28 GiB BF16 checkpoint in `18.05 GiB` peak RAM (multi-axis EN + Code + Math minimax RDO, decision-margin weighting β = 1.0, zero manual floors) |
| Bit-width mix (722 LM units) | `3@128`: 1, `3@32`: 128, `4@128`: 37, `4@32`: 2, `4@64`: 35, `5@64`: 22, `6@64`: 67, `8@32`: 182, `8@64`: 248 |
| N-gram PLE table (128 shards, width 160) | Uniform `3@32` (`23.84 GiB`), bit-exact `ple_storage` NVMe SSD streaming verified (`max_abs_diff = 0.0`) |
| Kept unquantized (BF16) | Entire vision tower (333 tensors, 446.6M params, 0.836 GiB, byte-exact to Qwen); MoE routers & shared-expert gates, hyper-connection block-inject weights, DeltaNet `in_proj_a`/`in_proj_b`, sparse-attention indexer, norms and conv1d; n-gram hash buffers stay I64 |
| Payload | 102,403,065,024 bytes (95.37 GiB), 20 shards |
| Effective size | **4.551 bits/parameter** over all 179,999,981,459 checkpoint parameters (scales, biases, BF16 vision tower, and MTP included) |
| Load mode | **Resident by default** (**95.07 GiB** load RAM / **95.99 GiB** @ 1.6k ctx + vision — designed for **128 GB Macs**), with **1-command bit-exact NVMe SSD-PLE toggle** (`3@32` n-gram table, `23.84 GiB` via included `ple-store.json` → drops RAM to **71.09 GiB** load / **72.15 GiB** @ 1.6k ctx + vision for **96 GB Macs**!). |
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
python -m mlx_vlm.generate --model precisit/Qwen3.8-Flash-Next-MLX-Mixed-4.55bpw \
  --image photo.jpg --prompt "Describe this image." --max-tokens 512
```

### Optional: Enable NVMe SSD-PLE Streaming (Fits 96 GB Macs — Saves ~23.8 GiB RAM!)

All 128 n-gram PLE shards use uniform `3@32` affine quantization (`row_width=160`, divisible by `group_size=32`), natively supported by `mlx-vlm`'s `QuantizedMMapNGramEmbedding` and verified **bit-identical** (`max_abs_diff = 0.0` across all 248,320-vocab logits) to resident loading.

To stream the `23.84 GiB` n-gram table directly from NVMe SSD (dropping load RAM from **95.07 GiB → 71.09 GiB**):
```sh
# Inside your local downloaded model directory:
cp config.ssd-ple.json config.json
cp model.safetensors.index.ssd-ple.json model.safetensors.index.json
# Required on macOS (128 shards open 384 mmap handles > default ulimit -n 256):
ulimit -n 4096
```

## Measurements (Apples-to-Apples vs `mlx-community/Qwen3.8-Flash-Next-4bit-mtp` & True 335.3 GiB Full-BF16)

All KL divergence, held-out PPL, and capability benchmarks were run on the **exact same 32,768-token true 335.3 GiB BF16 teacher**, identical prompts, `mlx 0.32.5`, `mlx-vlm bb224121`, greedy decoding (`reasoning_effort=low`, `max_tokens=2048`).

| Metric | True Full-BF16 (335.3 GiB) | `mlx-community/4bit-mtp` (`4@32`, 105.5 GiB) | **This Model** | Delta vs `mlx-community/4bit-mtp` |
|---|---:|---:|---:|---|
| **True `KL(p_BF16 \|\| q)`** (32,768 held-out tok) | `0.00000` | `0.21730` | **`0.07868`** | **`-63.79%`** (`p=0.0001`, `64/64` wins) |
| **Top-1 BF16 Agreement** | `100.00%` | `84.42%` | **`91.18%`** | **`+6.75 pp`** |
| **Held-Out EN PPL** (8.2k tok) | `2.732` | `3.176` | **`2.863`** | **`-0.314`** |
| **Held-Out SV PPL** (8.2k tok) | `5.352` | `5.675` | **`5.367`** | **`-0.307`** |
| **Held-Out Code PPL** (8.2k tok) | `3.378` | `3.696` | **`3.446`** | **`-0.250`** |
| **Held-Out Recent-2026 PPL** (8.2k tok) | `4.105` | `4.414` | **`4.173`** | **`-0.241`** |
| **GSM8K** (`n=60`, greedy, low effort) | — | `59/60` (`98.3%`) | **`59/60` (`98.3%`)** | `+0.00 pp` |
| **HumanEval+** (`n=60`, seed=0, pass@1) | — | `56/60` (`93.3%`) | **`56/60` (`93.3%`)** | `+0.00 pp` |
| **MMLU-Pro** (`n=154`, frozen gate) | — | `125/154` (`81.2%`) | **`127/154` (`82.5%`)** | `+1.30 pp` |
| **Standalone RAM (M5-Max-128 Resident: load / 1.6k+vis)** | — | `107.5 / 115.4 GiB` | **`95.07 / 95.99 GiB`** | **`-19.4 GiB` less peak RAM** |
| **Standalone RAM (SSD-PLE Toggle for 96 GB Mac: load / 1.6k+vis)** | — | *not enabled* | **`71.09 / 72.15 GiB`** | **`-43.3 GiB` less peak RAM!** |
| **Speed on M5-Max-128 (Resident / SSD-PLE)** | — | `1,389 / 55.4 tok/s` | **`1410 / 49.0`** (res) · **`1462 / 49.2 tok/s`** (SSD) | Faster prefill, zero SSD penalty |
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
