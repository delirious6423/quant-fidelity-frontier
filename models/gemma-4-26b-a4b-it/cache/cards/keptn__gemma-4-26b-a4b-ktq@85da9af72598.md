---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: radiance
tags:
  - radiance
  - ktq
  - ktq-v1
  - exl3
  - exl3-v3
  - quantized
  - rdna4
  - rocm
  - dflash
  - speculative-decoding
  - gemma4
  - moe
  - vision
  - video
---

# Gemma 4 26B-A4B KTQ-v1 (BF16 Vision+Video + DFlash Bundled)

**KTQ-v1 (Knapsack Trellis Quant)** weights for `google/gemma-4-26B-A4B-it` (`Gemma4ForConditionalGeneration`, 30 layers, 128 routed experts / top-8 active, 5:1 sliding/global `K=V` hybrid attention, 262,144 native context), built for **AMD RDNA 4 (`RX 9070 16 GiB` / `Radeon AI PRO R9700 32 GiB`)** on [Radiance](https://codeberg.org/StillDeadcode/radiance) with [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq).

Every container is complete out of the box:
- **100% BF16 Vision + Video tower** (`image_token_id` + `video_token_id`, recommended with `vision-tower-placement: ram` to save `1.08 GiB` VRAM).
- **Bundled DFlash block drafter** (`z-lab/gemma-4-26B-A4B-it-DFlash`, `i8`, depth 15, `2.3x - 2.6x` decode speedup) with BF16 `token_embd.weight` and `i8` `output.weight`.
- **17-level `1/8`-step asymmetric MoE DP allocation** (`K6.0` dense/attention trunk across all tiers, `K2.5 - K5.5` routed experts with down-projection priority).

## Recommended Picks

All quality numbers use full-vocabulary `kl-mtb4` (`42,283` positions, `262,144` vocab) against the `fp32` reference; `Delta vs BF16` compares directly against measured unquantized **Radiance BF16** (`0.00126` KL, `99.17%` Top-1 in `bf16` KV).

| Pick | File | Size | Rec. KV | Delta KL vs BF16 | Top-1 | Decode (300 W) |
|---|---|---:|---|---:|---:|---:|
| **Standard for 1x 16 GB (RX 9070, full 262k)** | [`gemma4-26b-a4b-ktq-v1-m325-dflash.rad`](https://huggingface.co/keptn/gemma-4-26b-a4b-ktq/blob/main/gemma4-26b-a4b-ktq-v1-m325-dflash.rad) | `15.04 GiB` | `i8` | `+0.01566` (same KV) | `96.62%` | `236.5 t/s` (`TP1`) |
| **Standard for 1x 24 GB** | [`gemma4-26b-a4b-ktq-v1-m425-dflash.rad`](https://huggingface.co/keptn/gemma-4-26b-a4b-ktq/blob/main/gemma4-26b-a4b-ktq-v1-m425-dflash.rad) | `17.94 GiB` | `bf16` | `+0.00418` | `98.08%` | `TP1 (not benched)` |
| **Recommended Standard for 1x 32 GB (R9700)** | [`gemma4-26b-a4b-ktq-v1-m475-dflash.rad`](https://huggingface.co/keptn/gemma-4-26b-a4b-ktq/blob/main/gemma4-26b-a4b-ktq-v1-m475-dflash.rad) | `19.39 GiB` | `bf16` | `+0.00256` | `98.45%` | `230.1 t/s` (`TP1`) / `374.3 t/s` (`TP2`) |
| **Most Accurate (1x 32 GB / 2x 16 GB / 2x 32 GB)** | [`gemma4-26b-a4b-ktq-v1-m500-dflash.rad`](https://huggingface.co/keptn/gemma-4-26b-a4b-ktq/blob/main/gemma4-26b-a4b-ktq-v1-m500-dflash.rad) | `20.12 GiB` | `bf16` | `+0.00209` | `98.60%` | `362.0 t/s` (`TP2`) |

*(Also available in this repo: `m312` at `14.68 GiB` for extra multi-sequence KV headroom on `1x 16 GB`. See the full table below.)*

**Tip on KV cache dtype:** On 24 GB, 32 GB, and multi-card setups, keep `kv-cache-dtype: bf16`. Because Gemma 4 26B-A4B uses 5:1 sliding window attention plus `K=V` global attention, a single 32 GB card holds `281,200` tokens of `bf16` KV with `m475` + DFlash ON (`vision-tower-placement: ram`), while cutting KL by `21%` and running faster than `i8` KV in BetterBench (`230.1` vs `225.3 t/s`, `PP 64k 5,113` vs `5,004 t/s`). Use `kv-cache-dtype: i8` on `1x 16 GB` (`m325` / `m312`) or when maximizing concurrent 262k sessions.

## Quick Start

1. Download the desired `.rad` file from `keptn/gemma-4-26b-a4b-ktq` (for example `hf download keptn/gemma-4-26b-a4b-ktq gemma4-26b-a4b-ktq-v1-m475-dflash.rad`).
2. Install the matching **radiance-ktq** plugin bundle and use the maintained serving config directly from our repo:
   - Serving configs & examples: [codeberg.org/keptn42/radiance-ktq/examples](https://codeberg.org/keptn42/radiance-ktq/src/branch/main/examples)
   - Plugin releases & setup guide: [codeberg.org/keptn42/radiance-ktq/releases](https://codeberg.org/keptn42/radiance-ktq/releases)

<details>
<summary>Full KLD ladder & all available files</summary>

### All Published Files & Live VRAM Budget (`Radiance 2.7.0` + `ktq-2.7.0-r0.6.3`, DFlash ON, `vision-tower-placement: ram`)

| Tier | File | Exp bpw | Exact `.rad` | Target Hardware | Live Static VRAM / Card | Recipe |
|---|---|---:|---:|---|---:|---|
| `m500` | `gemma4-26b-a4b-ktq-v1-m500-dflash.rad` | `5.000` | `20.12 GiB` | `1x 32 GB` / `2x 16 GB` / `2x 32 GB` | `18.50 GiB` (`TP1`) / `8.89 GiB` (`TP2`) | [`m500`](recipes/gemma4-26b-a4b-ktq-v1-m500-dflash.recipe) |
| `m475` | `gemma4-26b-a4b-ktq-v1-m475-dflash.rad` | `4.750` | `19.39 GiB` | `1x 32 GB` / `2x 32 GB` | `17.78 GiB` (`TP1`) / `8.53 GiB` (`TP2`) | [`m475`](recipes/gemma4-26b-a4b-ktq-v1-m475-dflash.recipe) |
| `m425` | `gemma4-26b-a4b-ktq-v1-m425-dflash.rad` | `4.250` | `17.94 GiB` | `1x 24 GB` / `1x 32 GB` | `16.33 GiB` (`TP1`) | [`m425`](recipes/gemma4-26b-a4b-ktq-v1-m425-dflash.recipe) |
| `m325` | `gemma4-26b-a4b-ktq-v1-m325-dflash.rad` | `3.250` | `15.04 GiB` | `1x 16 GB` (`RX 9070`, `vis+emb=ram`) | `12.57 GiB` (`TP1`, `emb=ram`) | [`m325`](recipes/gemma4-26b-a4b-ktq-v1-m325-dflash.recipe) |
| `m312` | `gemma4-26b-a4b-ktq-v1-m312-dflash.rad` | `3.125` | `14.68 GiB` | `1x 16 GB` multi-seq (`vis+emb=ram`) | `12.23 GiB` (`TP1`, `emb=ram`) | [`m312`](recipes/gemma4-26b-a4b-ktq-v1-m312-dflash.recipe) |

### Full-Vocabulary KLD Ladder (`kl-mtb4`, `42,283` Positions, `262,144` Vocab, `fp32` Reference PPL `3.1305`)

Measured on RDNA 4 (`R9700`) with `Radiance 2.7.0` + `ktq-2.7.0-r0.6.3`. Sorted descending from measured unquantized `Radiance BF16` (`bf16` KV `0.00126`, `i8` KV `0.00237`). Full CSV: [`measurements/kl.csv`](measurements/kl.csv).

| Model / Tier | Exact `.rad` | KV | KL Mean | Delta vs BF16 (`bf16` KV) | Delta vs BF16 (same KV) | KL Median | KL p99 | KL p99.9 | KL Max | Top-1 | Delta Top-1 (same KV) | PPL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Radiance BF16` (TP2, unquantized) | `52.15 GiB` | `bf16` | `0.00126` | `+0.00000` | `+0.00000` | `0.000011` | `0.0184` | `0.0864` | `1.08` | `99.17%` | `+0.00 pp` | `3.1312` |
| `Radiance BF16` (TP2, unquantized) | `52.15 GiB` | `i8` | `0.00237` | `+0.00111` | `+0.00000` | `0.000025` | `0.0347` | `0.1291` | `1.43` | `98.83%` | `+0.00 pp` | `3.1310` |
| `ktq-v1-m500-dflash` | `20.12 GiB` | `bf16` | `0.00335` | `+0.00209` | `+0.00209` | `0.000033` | `0.0471` | `0.2071` | `3.01` | `98.60%` | `-0.57 pp` | `3.1230` |
| `ktq-v1-m475-dflash` | `19.39 GiB` | `bf16` | `0.00382` | `+0.00256` | `+0.00256` | `0.000039` | `0.0558` | `0.2406` | `1.50` | `98.45%` | `-0.72 pp` | `3.1247` |
| `ktq-v1-m500-dflash` | `20.12 GiB` | `i8` | `0.00429` | `+0.00303` | `+0.00192` | `0.000045` | `0.0608` | `0.2461` | `3.01` | `98.38%` | `-0.45 pp` | `3.1257` |
| `ktq-v1-m475-dflash` | `19.39 GiB` | `i8` | `0.00483` | `+0.00357` | `+0.00246` | `0.000050` | `0.0700` | `0.2913` | `2.96` | `98.17%` | `-0.66 pp` | `3.1229` |
| `ktq-v1-m425-dflash` | `17.94 GiB` | `bf16` | `0.00545` | `+0.00418` | `+0.00418` | `0.000058` | `0.0811` | `0.3061` | `2.06` | `98.08%` | `-1.09 pp` | `3.1271` |
| `ktq-v1-m425-dflash` | `17.94 GiB` | `i8` | `0.00615` | `+0.00489` | `+0.00378` | `0.000066` | `0.0941` | `0.3224` | `1.67` | `97.95%` | `-0.88 pp` | `3.1155` |
| `ktq-v1-m325-dflash` | `15.04 GiB` | `bf16` | `0.01707` | `+0.01581` | `+0.01581` | `0.000191` | `0.2439` | `0.9311` | `7.03` | `96.77%` | `-2.40 pp` | `3.0801` |
| `ktq-v1-m325-dflash` | `15.04 GiB` | `i8` | `0.01804` | `+0.01678` | `+0.01566` | `0.000200` | `0.2584` | `0.9794` | `4.12` | `96.62%` | `-2.21 pp` | `3.0630` |
| `ktq-v1-m312-dflash` | `14.68 GiB` | `bf16` | `0.02037` | `+0.01911` | `+0.01911` | `0.000229` | `0.2961` | `1.1151` | `8.73` | `96.46%` | `-2.71 pp` | `3.0782` |
| `ktq-v1-m312-dflash` | `14.68 GiB` | `i8` | `0.02091` | `+0.01965` | `+0.01854` | `0.000235` | `0.3099` | `1.1150` | `7.87` | `96.36%` | `-2.47 pp` | `3.0714` |

</details>

<details>
<summary>Full speed & release gate benchmarks (BetterBench 300 W, c1..c8 + Vision/Video/200k Needle)</summary>

### BetterBench 0.6.1 (`300 W`, `Radiance 2.7.0` + `ktq-2.7.0-r0.6.3`, `max-num-seqs: 8`, `prefix-cache-mib: 0`, DFlash ON, `vision-tower-placement: ram`)

Full CSV: [`measurements/betterbench_300w.csv`](measurements/betterbench_300w.csv).

| Tier | Hardware | KV | VRAM Wts / Card | Combined (`b=1`) | Code | Math | JSON | File Edit | Prose | `c=1` | `c=2` | `c=4` | `c=8` | PP `2k` | PP `64k` (`48k` tok) | DFlash Pos-0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ktq-v1-m325-dflash` | `1x R9700 32 GB` (`300 W`) | `i8` | `12.57 GiB` | `236.5 t/s` | `264.3` | `317.9` | `470.0` | `287.1` | `107.0` | `190.9` | `276.9` | `371.3` | `487.9` | `7,925 t/s` | `5,015 t/s` | `70.62%` |
| `ktq-v1-m475-dflash` | `1x R9700 32 GB` (`300 W`) | `bf16` | `17.78 GiB` | `230.1 t/s` | `260.3` | `297.9` | `448.5` | `260.1` | `101.9` | `181.7` | `263.0` | `352.8` | `457.9` | `7,851 t/s` | `5,113 t/s` | `70.43%` |
| `ktq-v1-m475-dflash` | `1x R9700 32 GB` (`300 W`) | `i8` | `16.92 GiB` | `225.3 t/s` | `253.8` | `303.1` | `449.0` | `257.6` | `103.3` | `177.2` | `263.5` | `357.1` | `458.8` | `7,838 t/s` | `5,004 t/s` | `69.99%` |
| `ktq-v1-m475-dflash` | `2x R9700 32 GB` (`300 W`) | `bf16` | `8.53 GiB` | `374.3 t/s` | `415.5` | `497.9` | `790.9` | `410.1` | `161.9` | `289.6` | `431.2` | `531.3` | `678.1` | `10,303 t/s` | `7,587 t/s` | `70.16%` |
| `ktq-v1-m500-dflash` | `2x R9700 32 GB` (`300 W`) | `bf16` | `8.89 GiB` | `362.0 t/s` | `417.7` | `483.6` | `688.4` | `416.3` | `167.2` | `289.5` | `425.0` | `528.5` | `670.8` | `10,262 t/s` | `7,571 t/s` | `70.71%` |

### Release Gate Summary (`230 W`, `bf16` KV, `vision-tower-placement: ram`)

- **`m475` TP1 (`1x R9700`, `262,144` ctx):** `10/10` passed (`200,063`-token needles at 10% / 50% / 90%, image recognition, 3-frame temporal video order, thinking ON/OFF, OpenAI tool calls, system role, DFlash ON `262.6 t/s` vs OFF `115.6 t/s` = `2.27x`).
- **`m500` TP2 (`2x R9700`, `262,144` ctx):** `10/10` passed (`64,057`-token needles at 10% / 50% / 90%, image + 3-frame video, thinking, tool calls, DFlash ON `416.1 t/s` vs OFF `160.7 t/s` = `2.59x`).

</details>

## Verification & Integrity

Checksums for all `.rad` files are provided in [`SHA256SUMS`](SHA256SUMS). Every container passed a post-conversion binary nonzero audit across `output.weight`, `token_embd.weight`, and `dflash.draft_head.weight` plus live full-vocabulary KLD and multimodal/speculative verification. Credits and acknowledgments: [codeberg.org/keptn42/radiance-ktq#credits-and-acknowledgments](https://codeberg.org/keptn42/radiance-ktq#credits-and-acknowledgments).
