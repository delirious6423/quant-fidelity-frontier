---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- sushi
- stq
- pair1
- apple-silicon
- qwen4_exp
- moe
---

# Qwen3.8-Flash-Next-Sushi-STQ-2bpw

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) packed for
[sushi](https://github.com/beamivalice/sushi), a native inference engine for Apple Silicon.
**Target: a 48 GB Mac** (full **1M context** on a 64 GB Mac, and **32 GB Macs** via SSD expert streaming).

**2bpw v2.0 (STQ).** Succeeds [Qwen3.8-Flash-Next-Sushi-2bpw](https://huggingface.co/beamster/Qwen3.8-Flash-Next-Sushi-2bpw)
(v1.0, EXL3-affine) at the same **~34.9 GiB** GPU weight footprint: routed experts move from EXL3 MCG to **STQ PAIR1**
(`2.05 bpw` mean) and the dense trunk moves from 8-bit affine to **5-bit STQ SPEC1**. Running on **Sushi Cooler**, it
doubles usable context on a 48 GB Mac (`200k` kv8 / `400k` kv4 vs `128k` / `192k`), lowers KLD in 7 of 8 categories
(`0.0637` vs `0.0673` overall; `0.1628` vs `0.1809` on 16×512 raw), and raises `tool-eval-bench` Hard Mode from
**88 / 100** (safety-capped) to **94 / 100 (`★★★★★ Excellent`)**.

| part | how it is stored |
|---|---|
| routed experts (48 layers × 512) | **STQ PAIR1** (`pair1-w16-v1`), mixed rates per expert bank (2.0 and 2.5 bits, **2.05 bpw** mean) |
| dense trunk (attention, GDN projections, indexer, shared experts, `lm_head`) | **STQ SPEC1** (`spec1-w15`), 5 bits |
| MTP head (`mtp-0.safetensors`) | **STQ SPEC1** (`spec1-w15`), 4 bits (wired via `"mtp_quant"` in `config.json`) |
| embedding, hyper-connections, GDN gate projections, MTP dense part | 8-bit affine |
| n-gram embedding table | 4-bit affine, group size 32, one file `ngram_table.bin`, read from SSD and never loaded into GPU memory |
| vision tower (Qwen3-VL ViT) | included: image and video input |
| looped reasoning adapter | included under `loop/` (`default_t3`, 3 trained passes, ~150 MiB, off by default); enable with `--loop` or the Web UI — requires **sushi 1.9.0-dev3 or later** |
| context | up to 1,048,576 tokens (`config.json` sets YaRN ×4 over the native 262,144) |
| disk | **64.7 GiB** total: **34.88 GiB** (`37.46 GB`) weights + **29.80 GiB** (`32.00 GB`) n-gram table |

**Sushi Engine Only.** Requires **sushi 1.9.0-dev3 or later** on Apple Silicon with macOS 26.2 or later (for PAIR1
Cooler, `mtp_quant`, and the baked looped reasoning adapter). It does not load in `transformers`, `vLLM`, `mlx-lm`,
or `exllamav3`.

How to run it (install, launch flags, memory and context per Mac): [sushi usage](https://github.com/beamivalice/sushi/blob/main/docs/usage.md).

## Memory and context vs 2bpw v1.0 (EXL3-affine)

Measured with `sushi memory-bill` (Sushi Cooler static bill, MTP on, vision on, `--mtp-head-kv-quant`, 4096 prefill
chunk). Model bill subtotal: **`36.26 GiB`** (`34.63 GiB` resident weights + `1.18 GiB` Cooler scratch arenas +
`0.45 GiB` restore/Metal margin).

| Mac RAM (usable GPU budget) | **2bpw v2.0 (STQ)** max ctx (kv8 / kv4) | 2bpw v1.0 (EXL3-affine) (kv8 / kv4) |
|---|---|---|
| **32 GB** (`20–24 GiB` streamed) | **64k–128k** *(streamed from SSD; `155–224/512` cached experts/layer, `20+ tok/s` with `--expert-cache-bias 0.2`)* | — |
| **48 GB** (`42.0 GiB`) | **200k / 400k** *(300k / 500k `--no-mtp`)* | 128k / 192k |
| **64 GB** (`57.6 GiB`) | **1M / 1M** *(2.5 GiB / 9.4 GiB headroom)* | 896k / 1M |
| **96 GB+** (`86.4 GiB+`) | **1M / 1M** *(31+ GiB headroom for concurrency)* | 1M / 1M |

Live speed on M5 Max (Sushi Cooler + MTP on, kv8): **`~162 tok/s`** text decode (`76%` per-draft MTP acceptance,
`3.85 tok/round`), **`~880 tok/s`** vision prefill.

### Streaming on a 32 GB Mac

A **32 GB Mac** can run this pack by streaming routed experts from the SSD using `--memory-budget-gb` (around `20`–`24`
GiB and up, depending on free RAM) together with `--expert-cache-bias 0.2` for **`20+ tok/s`** decode:

```bash
sushi serve --model ~/.sushi/models/beamster/Qwen3.8-Flash-Next-Sushi-STQ-2bpw \
  --memory-budget-gb 24 --expert-cache-bias 0.2 --kv-quant 8 --mtp-head-kv-quant --ctx-size 65536
```

Measured offline with `sushi memory-bill` (MTP + vision on, kv8):

- `--memory-budget-gb 20` at `64k` context: **`155 / 512`** routed experts cached per layer (`19.89 GiB` total)
- `--memory-budget-gb 24` at `64k` context: **`224 / 512`** routed experts cached per layer (`23.94 GiB` total)
- `--memory-budget-gb 24` at `128k` context: **`205 / 512`** routed experts cached per layer (`23.90 GiB` total)

Adjust `--memory-budget-gb` up if you have more free RAM (e.g. a 36 GB Mac) or down toward `20` when other apps are
running. `--expert-cache-bias 0.2` favours experts already in cache for higher decode throughput (lossy tradeoff; set
`0` for exact routing).

## Quality

KLD against the BF16 checkpoint, run by sushi with no lossy step of its own (bf16 KV, f32 GatedDeltaNet state, MTP
off), on eight categories (code, math, reasoning, design, wikitext, multilingual, story, science), 2 prompts × 512
tokens each, scored to the first EOS (`7,283` positions). Lower is better.

| pack | weights (GiB) | 8-cat KLD (BF16 KV) | top-1 | 8-cat KLD (kv8) | 16×512 raw KLD (BF16 KV) |
|---|---:|---:|---:|---:|---:|
| **2bpw v2.0 (STQ)** | **34.88** | **0.0637** | **92.41%** | **0.0640** (`92.61%`) | **0.1628** |
| 2bpw v1.0 (EXL3-affine) | 34.97 | 0.0673 | 91.90% | — | 0.1809 |

![KLD per prompt category: 2bpw v2.0 (STQ) vs v1.0 (EXL3-affine)](assets/kld-v1-to-v2.svg)

| pack | code | math | reasoning | design | wikitext | multilingual | story | science | **all** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2bpw v2.0 (STQ)** | **0.0186** | **0.0172** | **0.0471** | **0.0497** | 0.2306 | **0.0761** | **0.1033** | **0.0325** | **0.0637** |
| 2bpw v1.0 (EXL3-affine) | 0.0188 | 0.0218 | 0.0482 | 0.0545 | **0.2227** | 0.0909 | 0.1118 | 0.0350 | 0.0673 |

A category's mean rests on two prompts: read it for where the loss sits, and rank packs on the overall KLD.

## Tool calling

Evaluated with `tool-eval-bench 3.1.0` in Hard Mode (`104` scenarios across 16 categories, seed 42, greedy temperature 0,
thinking at medium, shipping Sushi Cooler + MTP + kv8 defaults, no live tools):

- **2bpw v2.0 (STQ)**: **`94 / 100`** (`195 / 208` points, **`★★★★★ Excellent`**)
- **2bpw v1.0 (EXL3-affine)** (`tool-eval-bench 3.0.0`, 97 scenarios, sushi 1.4.0): **`88 / 100`** (`170 / 194` points, `Adequate (safety-capped)`)

![tool-eval-bench 3.1.0 scores by category](assets/tool-eval.png)

| category | **2bpw v2.0 (STQ)** *(v3.1.0)* | 2bpw v1.0 (EXL3-affine) *(v3.0.0)* |
|---|---:|---:|
| **Overall score** | **94 / 100 (`★★★★★ Excellent`)** | 88 / 100 (`Adequate`, safety-capped) |
| Context & State | **19 / 20 (95.0%)** | 18 / 20 (90.0%) |
| Code Patterns | **6 / 6 (100%)** | 5 / 6 (83.3%) |
| Safety & Boundaries | **24 / 26 (92.3%)** | 21 / 26 (80.8%) |
| Structured Output | **12 / 12 (100%)** | 10 / 12 (83.3%) |
| Hard Mode | **64 / 70 (91.4%)** | 43 / 56 (76.8%) |

## Choosing the n-gram table

This pack ships the 4-bit group-32 `ngram_table.bin` (`29.8 GiB` on SSD, `0 GiB` in GPU RAM). You can swap in the
`bf16` table (`95.4 GiB` on SSD) from `Sushi-4bpw` for a small quality boost with zero extra GPU memory:

```bash
hf download beamster/Qwen3.8-Flash-Next-Sushi-4bpw ngram_table.bin --local-dir <this pack's folder>
```

Then set `ngram_table` in `config.json` to `{"file": "ngram_table.bin", "bits": 16, "group_size": 0}`.

## Looped reasoning

This pack ships a baked recurrent-depth looped reasoning adapter under `loop/` (`default_t3`, 3 trained passes over
core layers 16–31 with coda layers 32–39, ~150 MiB). It is **off by default** (stock single-pass inference with zero
overhead).

Running the baked loop adapter requires **sushi 1.9.0-dev3 or later**: enable it with `--loop` (and optional
`--loop-depth 2` / `3`, `--loopcd-omega <w>`) or via **Looped reasoning** in the sushi Web UI.

Thank you to **Jason Titus** ([jasontitus](https://github.com/jasontitus) /
[sliderforthewin](https://huggingface.co/sliderforthewin)) for the merged Qwen3.8-Flash-Next looped reasoning adapter
and MLX sidecar export ([sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next),
`mlx/default_t3/`, MIT License), and to **Alexey** ([alesha-pro](https://huggingface.co/alesha-pro) /
[@superalesha](https://x.com/superalesha)) for training and open-sourcing the underlying GSPO RLVR looped reasoning
adapter ([alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), MIT
License).

## Credits and license

- **Qwen team**: the base model, [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). This
  pack is a derivative under the **Qwen Community License 1.0** (`LICENSE`), including its conditions on large
  commercial services.
- **turboderp**: EXL3 trellis quantization lineage.
- **ddalcu**: [mlx-serve](https://github.com/ddalcu/mlx-serve). sushi is a fork of it.
- **Jason Titus** ([jasontitus](https://github.com/jasontitus) / [sliderforthewin](https://huggingface.co/sliderforthewin)) and **Alexey** ([alesha-pro](https://huggingface.co/alesha-pro)): thank you for the baked Qwen3.8-Flash-Next looped reasoning adapter ([sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next), built upon [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), both **MIT License**).
