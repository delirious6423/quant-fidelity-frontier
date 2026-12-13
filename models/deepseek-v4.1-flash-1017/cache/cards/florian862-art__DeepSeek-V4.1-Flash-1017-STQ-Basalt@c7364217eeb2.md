---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
library_name: basalt
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- basalt
- deepseek_v41
- moe
- multimodal
- quantized
- stq
- pair1
- trellis
---

# DeepSeek-V4.1-Flash-1017 STQ (`PAIR1`) Packs for Basalt

> [!IMPORTANT]
> **Engine compatibility (Basalt `v0.7.2+`):** All `.basalt` packs in this repository store routed experts in the **STQ `PAIR1` v8 per-expert** binary layout (`pair1-w16-v1`), natively supported in **[Basalt v0.7.2+](https://github.com/jesdga95/basalt/releases/tag/v0.7.3)** (merged via [PR #1793](https://github.com/jesdga95/basalt/pull/1793)). Older Basalt builds (`<= v0.7.1`) cannot load these files.

Unofficial community **STQ `PAIR1`** packs of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`40` layers, `384` routed experts/layer, `1M` native context, vision + DSpark) for [Basalt](https://github.com/jesdga95/basalt) (NVIDIA Blackwell CUDA + AVX2/AVX-512).

This repository hosts two distinct families of DeepSeek-V4.1 STQ `PAIR1` packs (clearly distinguished in the table and provenance section below):

- **Direct from-scratch quantization from `deepseek-ai/DeepSeek-V4.1-Flash-1017`:**
  - **`STQ-2.750bpw`** *(reference-quality tier)* is quantized **directly from the official [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) MXFP4 expert weights** into native Basalt STQ `PAIR1` v8 using 132K-token Hessian calibration (`99.9%` expert coverage), Full-LDLQ with sequential SwiGLU error compensation, and Loop-Core/Coda-weighted bitrate allocation (`n40/d42`, `n46/d48`, `n54/d56`, avg `2.7500 bpw`). *(Does not use upstream Sushi expert weights.)*
- **Lossless Basalt repacks of upstream Sushi STQ experts:**
  - **`STQ-1.75bpw-Q8Trunk`** and **`STQ-FullLoopCoda`** losslessly repack calibrated **STQ `PAIR1`** trellis-quantized routed experts created and open-sourced by **Theinruj Toranavikrai (`beamivalice` / [beamster on Hugging Face](https://huggingface.co/beamster))** in [beamivalice/sushi](https://github.com/beamivalice/sushi) (zero requantization, canonical BF16 router order `0..383`).

All three packs share the same high-precision **Unsloth Dynamic V3.1** non-expert backbone (`Q8_0` attention/shared experts/embeddings, `Q6_K` output head, `F32` norms/routers/sinks, `Q5_K` Engram table) and **Basalt's** self-contained `.basalt` v2 packaging (`Q8_0` DSpark speculative drafter, `BF16` vision projector, tokenizer).

> [!NOTE]
> **Looking for Apple Silicon / macOS packs?** Head straight to **[beamster's Hugging Face page](https://huggingface.co/beamster)** ([Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) & [Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw)) and run them natively with [beamivalice/sushi](https://github.com/beamivalice/sushi). See [Why Upstream Sushi Packs Cannot Run Directly on Basalt](#why-upstream-sushi-packs-cannot-run-directly-on-basalt) below for the exact technical differences.

---

## Pack Overview & Side-by-Side Comparison

All quality and speed figures were measured on **`2× RTX 5070 Ti 16 GiB` + `Intel Core Ultra 7 270K Plus` + `192 GiB DDR5`** (`--gpu 1,0 --gpu-mode split --kv fp8 --draft-experts 32 --pool-workers 20 --vram-reserve-mib 256 --split-peer-fetch 8`, Basalt `r19-stq`, DSpark on for throughput). KLD-100 was measured with `basalt-bench --kld 100` (`T=1`, `100` WikiText-2 chunks, `25,500` scored rows against the BF16 reference `PPL 2.7314` by [@giveen](https://github.com/giveen)).

| Pack (`.basalt`) | Profile | Active RAM+VRAM | Disk (incl. `Q5_K` Engram) | Experts Avg bpw | **KLD-100 Mean ↓** | **KLD-100 p99 ↓** | **PPL (`±SE`) ↓** *(BF16 `2.7314`)* | **Same Top-1 ↑** | **`pp16384` ↑** | **Stock `tg struct` / `conv` / `prose` ↑** | **Looped `T=2` (`r5a-000250`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `UD-IQ2_XXS` *(Ref. `r15`)* | Unsloth Dynamic V3.1 | `161.4 GiB` (`0%` spill) | `292 GiB` | `~2.65` | `0.2408` | `2.53` | — | `85.50%` | `1,875 t/s` | `93 / 56.5 / 54.6 t/s` | `43.2 t/s` |
| `UD-Q2_K_XL` *(Ref. `r15`)* | Unsloth (`18.3 GiB` spill @ 192G) | `~193.0 GiB` | — | — | `0.1496` | — | `2.7380 ± 0.0341` | `88.58%` | `1,712 t/s` | `83.2 / 44.5 / 46.2 t/s` | — |
| **[`STQ-1.75bpw-Q8Trunk`](#1-deepseek-v41-flash-1017-stq-175bpw-q8trunkbasalt-speed--compact-ram)** | **Speed & 128–192 GiB RAM** *(Sushi repack, `L00–L39` `1.75 bpw`)* | **`121.0 GiB`** (`0%` spill) | `254.09 GiB` | `1.750` | **`0.21532`** *(−10.6% vs. IQ2)* | `2.5906` | `2.8691 ± 0.0364` (`ln +0.04920`) | `86.23%` | **`1,979 t/s`** | **`134.9 / 59.8–62.1 / 59.7–60.2 t/s`** | **`48.6 t/s`** (`LCB30: 21/30`, `57.2 t/s` mean) |
| **[`STQ-FullLoopCoda`](#2-deepseek-v41-flash-1017-stq-fullloopcodabasalt-quality--looping-optimized-hybrid)** | **Quality & Looped-Reasoning Hybrid** *(Sushi repack, `L00–L23` `1.75` + `L24–L39` `2.7 bpw`)* | **`145.6 GiB`** (`0%` spill) | `278.73 GiB` | `2.139` | **`0.15183`** *(−37.0% vs. IQ2, −29.5% vs. 1.75)* | **`1.7908`** *(−30.9% vs. 1.75)* | **`2.7332 ± 0.0343`** (`ln +0.00067`) | **`88.56%`** | `1,563–1,588 t/s` | **`111.2 / 56.7 / 51.4–52.5 t/s`** | **`42.8 t/s`** (`LCB30: 20/30`, `49.8 t/s` mean, `TAIL 2.18%`, `T=3` stable) |
| **[`STQ-2.750bpw`](#3-deepseek-v41-flash-1017-stq-2750bpwbasalt-reference-quality-full-ldlq)** | **Reference Quality (Direct DeepSeek Quant)** *(Full-LDLQ `L00–L39` `2.750 bpw`, Loop-Core/Coda-weighted)* | **`184.3 GiB`** (`0%` spill*) | `317.37 GiB` | `2.750` | **`0.12507`** *(−48.1% vs. IQ2, −17.6% vs. FullLoopCoda, −16.4% vs. Q2_K_XL)* | **`1.5009`** *(−40.7% vs. IQ2, −16.2% vs. FullLoopCoda)* | **`2.6828 ± 0.0333`** (`ln −0.01796`) | **`89.62%`** *(+1.06 pp vs. FullLoopCoda)* | `751 t/s`* | **`80.9 / 34.0 / 40.5 t/s`**\* (`accept 98.1% / 72.7% / 57.2%`) | Compatible (`L24–L39` `1.20–1.25×` weighted) |

*\*`STQ-2.750bpw` was benchmarked on `192 GiB RAM + 2× 16 GiB VRAM` with `--resident-budget-gib 155` to keep safe host-RAM headroom (loads in `42–46 s` from NVMe, `0.0%` file spill in steady state). For completely unconstrained RAM headroom (`0%` spill at arbitrary context), `256 GiB` system RAM or `192 GiB RAM + 2× 24–32 GiB VRAM` is recommended.*

> [!TIP]
> **Community Support & Custom Pack Requests:** If these packs save you RAM/VRAM or speed up your local setup, leaving a ♥ Like at the top helps others discover them!
> All quantizations, calibrations & benchmarks are built in my spare time on a home `2× RTX 5070 Ti 16 GB` workstation (15–20 h per 600B+ run). Looking for a **custom bpw target, specific VRAM/RAM fit, or a pack for another model/fine-tune**? Requests are welcome — tips or compute/hardware sponsorship help prioritize GPU time: **[Ko-fi](https://ko-fi.com/florian862art)** · `florian862@gmx.com`.

### Which Pack Should You Choose?

1. **Choose `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` (`121.0 GiB` active)** if you want **maximum speed** (**`134.9 t/s`** `tg struct`, **`1,979 t/s`** `pp16384`, `69/48` VRAM expert slots/layer) or are running on **`128–192 GiB` system RAM**. It saves **`40.4 GiB`** active RAM compared to `UD-IQ2_XXS` while still delivering **−10.6% lower KLD-100** (`0.21532` vs. `0.2408`) and **+0.73 pp** higher Top-1 agreement (`86.23%`), and loads in ~`32 s`.
2. **Choose `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` (`145.6 GiB` active)** if you have **`192 GiB` RAM** (or `128 GiB RAM + 2× 32 GiB VRAM`) and want the **best speed/quality sweetspot + rock-solid recurrent looped reasoning (`T=2` and `T=3`)**:
   - **Why `FullLoopCoda` is specifically optimized for looping:** In DeepSeek-V4.1 recurrent looped reasoning, the **12-layer Loop Core (`L24–L35`)** runs multiple times per token before passing into the **4-layer Coda / Readout (`L36–L39`)**, causing low-bit quantization errors in those upper layers to compound across passes. `FullLoopCoda` keeps `L00–L23` compact (`1.75 bpw`) and upgrades **100% of `L24–L39` (`6,144` experts)** to the larger **`2.7 bpw` (`3.5 / 3.0 / 2.5 bpw`)** STQ `PAIR1` experts from `beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw`.
   - **Measured payoff:** Cuts `KLD-100` by **−37.0%** vs. `UD-IQ2_XXS` (**−29.5%** vs. `1.75bpw`), cuts `p99` tail error by **−30.9%** (`2.5906 → 1.7908`), achieves virtually **BF16-identical Perplexity (`2.7332` vs. `2.7314`, `Δ = +0.067%`)** — matching `UD-Q2_K_XL` (`~193 GiB` active) with **`47.4 GiB` less RAM** (`0%` spill) and **+33.7% faster `tg struct` (`111.2` vs. `83.2 t/s`)** — and keeps recurrent `T=2` and `T=3` loops cleaner (`TAIL = 2.18%` vs. `2.65%`, drift-free even at `T=3`).
3. **Choose `DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt` (`184.3 GiB` active)** if you have **`256 GiB` RAM** (or `192 GiB RAM` with `--resident-budget-gib 155` / `2× 24–32 GiB VRAM`) and want **maximum reference quality** across all 40 layers:
   - **Measured payoff:** Delivers **`KLD-100 = 0.12507`** (**−48.1%** vs. `UD-IQ2_XXS`, **−17.6%** vs. `FullLoopCoda`, **−16.4%** vs. `UD-Q2_K_XL` while using `8.7 GiB` *less* active RAM than `UD-Q2_K_XL`), cuts `p99` tail error to **`1.5009`**, and raises **Same Top-1 agreement to `89.62%`** (`+1.06 pp` over `FullLoopCoda`, `+1.04 pp` over `UD-Q2_K_XL`).

---

## Detailed Pack Specifications & Benchmarks

### 1. `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` (Speed & Compact RAM)

- **Routed Experts (`111.38 GiB`, `15,360` experts, avg `1.750 bpw`, `experts.layout` v8):** All 40 layers `L00–L39` from [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) (Rev. 2.0, `pair1-w16-v1`, 4-group `2.5 / 2.0 / 1.625 / 1.5 bpw`).
- **Footprint:** `121.0 GiB` active (RAM+VRAM, loads in `32 s`, `0%` spill on `128–192 GiB` RAM), `254.09 GiB` (`272,827,984,796` bytes) on NVMe.
- **KLD-100 (`25,500` rows vs. BF16 `2.7314`):** `PPL = 2.8691 ± 0.0364` (`ln +0.04920`) · `KLD mean = 0.21532` · `median = 0.03044` · `p99 = 2.5906` · `max = 13.9552` · `same top-1 = 86.23%` · `mean |dlogp| = 0.27974`.
- **Stock `T=1` Throughput (`2× RTX 5070 Ti 16 GiB`, Split Mode, `w=20, spf=8, dexp=32`):**
  - `pp16384`: **`1,979 t/s`**
  - `tg struct`: **`134.9 t/s`** (`accept 97.8%`, `dl 5.41`, `w=6 p50 = 40.66 ms`)
  - `tg conv`: **`59.8–62.1 t/s`** (`verify med 30.50 ms`)
  - `tg prose`: **`59.7–60.2 t/s`** (`verify med 26.45 ms`)
  - VRAM expert slots: **`69 / 48`** per layer (`83.7%` GPU-1 VRAM hit), `0%` spill.
- **Looped `T=2` Reference (`r5a-000250`, `ω=0.25`, `262K` context):**
  - Deterministic CLI (`800 tok`, `--greedy`): **`48.6 t/s`** (`67.97 ms/w`, `1.13 s` short-prompt TTFT, `60` GPU-1 / `75` Loop-Core VRAM slots).
  - LiveCodeBench v6 (30-problem overnight suite, `48K` budget, `temp=0.7`): **`21 / 30` (`70.0%`)** strict (`21 / 29 = 72.4%` excl. broken `abc392_f`), `8/8` LeetCode, `6/6` Medium, `4/4` Easy, **`57.2 t/s`** mean (`TAIL = 2.65%`, `0` weird chars, `2/2` agentic tool-use).

### 2. `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` (Quality & Looping-Optimized Hybrid)

- **Routed Experts (`136.01 GiB`, `15,360` experts, avg `2.1393 bpw`, `experts.layout` v8):**
  - `L00–L23` (`24 × 384 = 9,216` experts, `63.82 GiB`): [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) (Rev. 2.0, `2.5 / 2.0 / 1.625 / 1.5 bpw`).
  - `L24–L35` (`12 × 384 = 4,608` experts, `55.12 GiB` — **Recurrent Loop Core**) & `L36–L39` (`4 × 384 = 1,536` experts, `17.07 GiB` — **Coda / Readout**): [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw) (`3.5 / 3.0 / 2.5 bpw`).
- **Footprint:** `145.6 GiB` active (RAM+VRAM, `0%` spill on `192 GiB RAM + 2× 16 GiB` or `128 GiB RAM + 2× 32 GiB`), `278.73 GiB` (`299,279,363,057` bytes) on NVMe.
- **KLD-100 (`25,500` rows vs. BF16 `2.7314`):** `PPL = 2.7332 ± 0.0343` (`ln +0.00067`) · `KLD mean = 0.15183` · `median = 0.02022` · `p99 = 1.7908` · `max = 9.5692` · `same top-1 = 88.56%` · `mean |dlogp| = 0.21064`.
- **Stock `T=1` Throughput (`2× RTX 5070 Ti 16 GiB`, Split Mode, `w=20, spf=8, dexp=32`):**
  - `pp16384`: **`1,563–1,588 t/s`**
  - `tg struct`: **`111.2 t/s`** (`accept 98.4%`, `dl 5.36`, `w=6 p50 = 50.16 ms`)
  - `tg conv`: **`56.7 t/s`** (`accept 72.5%`, `dl 1.89`, `verify med 37.05 ms`)
  - `tg prose`: **`51.4–52.5 t/s`** (`verify med 29.27 ms`)
  - VRAM expert slots: **`48 / 45`** per layer, `0%` spill.
- **Looped `T=2` Reference (`r5a-000250`, `ω=0.25`, `262K` context):**
  - Deterministic CLI (`800 tok`, `--greedy`): **`42.8 t/s`** (`18.69 s`, `1.41 s` short-prompt TTFT, `47/42` VRAM slots, `53` in Loop-Core `L24–L35`).
  - LiveCodeBench v6 (30-problem overnight suite, `48K` budget, `temp=0.7`): **`20 / 30` (`66.7%`)** strict (`20 / 29 = 69.0%` excl. broken `abc392_f`), `8/8` LeetCode, `6/6` Medium, `4/4` Easy, **`49.8 t/s`** mean (**`TAIL = 2.18%`**, `0` weird chars, `2/2` agentic tool-use; remains drift-free even at `T=3`).

### 3. `DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt` (Reference Quality, Full-LDLQ)

- **Routed Experts (`174.66 GiB`, `15,360` experts, avg `2.7500 bpw`, `experts.layout` v8):**
  - Quantized directly from official [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) MXFP4 expert weights into STQ `PAIR1` (`pair1-w16-v1`) in canonical BF16 router order (`0..383`).
  - **Calibration & Optimizer:** `132K`-token mixed prose & code Hessian calibration (`99.9%` expert coverage, only `17 / 15,360` zero-hit experts), dimension-matched Bayesian Hessian shrinkage (`5120` for `gate/up`, `2304` for `down`), Full-LDLQ + sequential SwiGLU error compensation (`down` calibrated on quantized `SiLU(gate(x)) * up(x)` activations), and Loop-Core/Coda layer-weighted DP rate allocation (`L00–L03: 1.05`, `L04–L23: 1.00`, `L24–L37: 1.20`, `L38–L39: 1.25`).
  - **3-Class Asymmetric Rate Plan:** `n40 / d42` (`2.500 / 2.625 bpw`, `9,446` experts) · `n46 / d48` (`2.875 / 3.000 bpw`, `3,950` experts) · `n54 / d56` (`3.375 / 3.500 bpw`, `1,964` experts) — giving `down` projections `+0.125 bpw` extra precision across every tier.
- **Footprint:** `184.3 GiB` active (RAM+VRAM, loads in `42–46 s` from NVMe; `48 / 31` VRAM expert slots/layer, `0.0%` file spill on `192 GiB RAM + 2× 16 GiB` with `--resident-budget-gib 155`; `256 GiB` RAM or `2× 24–32 GiB` VRAM recommended for unconstrained headroom), `317.37 GiB` (`340,773,612,134` bytes) on NVMe.
- **KLD-100 (`25,500` rows vs. BF16 `2.7314`):** `PPL = 2.6828 ± 0.0333` (`ln −0.01796`) · **`KLD mean = 0.12507`** · **`median = 0.01584`** · **`p99 = 1.5009`** · `max = 12.4366` · **`same top-1 = 89.62%`** · `mean |dlogp| = 0.18166`.
- **Stock `T=1` Throughput (`2× RTX 5070 Ti 16 GiB`, Split Mode, `w=20, dexp=32, --resident-budget-gib 155`):**
  - `pp16384`: **`751 t/s`**
  - `tg struct`: **`80.9 t/s`** (`accept 98.1%`, `dl 5.30`)
  - `tg conv`: **`34.0 t/s`** (`accept 72.7%`, `dl 1.62`)
  - `tg prose`: **`40.5 t/s`** (`accept 57.2%`, `dl 1.11`)
  - VRAM expert slots: **`48 / 31`** per layer (`50.3–53.0%` VRAM hit in greedy decode), `0.0%` file spill.

### Optional Looped Reasoning Compatibility

**None of the `.basalt` files bundle a loop adapter** — all three run standard single-pass (`T=1`) inference by default. All packs pair cleanly with external MIT-licensed DeepSeek-V4.1 looped reasoning adapters published separately by **Jason Titus** ([jasontitus](https://github.com/jasontitus) / [sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash), e.g. `r5a-000250` or `v41-000060`) when running Basalt with Loop-Adapter support ([PR #1427](https://github.com/jesdga95/basalt/pull/1427)).

---

## Download & Quickstart

```bash
# Compact / maximum-speed pack (121.0 GiB active, 254.09 GiB disk)
hf download florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt \
  DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt --local-dir models

# Quality & looping-optimized hybrid pack (145.6 GiB active, 278.73 GiB disk)
hf download florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt \
  DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt --local-dir models

# Reference-quality Full-LDLQ pack (184.3 GiB active, 317.37 GiB disk)
hf download florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt \
  DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt --local-dir models
```

```bash
# Example dual-GPU split serve (requires Basalt v0.7.2+: https://github.com/jesdga95/basalt/releases/tag/v0.7.3)
bin/basalt serve models/DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt \
  --gpu 1,0 --gpu-mode split --kv fp8 --vision dynamic --draft-experts 32

# On 192 GiB RAM + 2x 16 GiB VRAM with STQ-2.750bpw, add --resident-budget-gib 155 for host-RAM headroom:
bin/basalt serve models/DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt \
  --gpu 1,0 --gpu-mode split --kv fp8 --vision dynamic --draft-experts 32 --resident-budget-gib 155
```

---

## Why Upstream Sushi Packs Cannot Run Directly on Basalt

For **`STQ-1.75bpw-Q8Trunk`** and **`STQ-FullLoopCoda`**, the calibrated STQ `PAIR1` routed expert weights originate from **[beamster's Hugging Face releases](https://huggingface.co/beamster)** ([DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) and [DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw)), which are built for **[sushi](https://github.com/beamivalice/sushi)** on Apple Silicon / macOS *(whereas **`STQ-2.750bpw`** is freshly quantized directly from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) into native Basalt v8 format)*. Those upstream Sushi packs **cannot be loaded directly by Basalt** for four technical reasons:

1. **Container & binary layout:** Sushi packs are multi-shard `.safetensors` directories with `config.json`, whereas Basalt loads a single self-contained `.basalt` v2 binary container (`meta`, `experts.layout` v8 per-expert table, `dense`, `gguf`, `engram`, `dspark/gguf`, `vision/mmproj`, `tokenizer/*`).
2. **Trunk, DSpark & Engram formats (`SPEC1` vs. native Basalt GGUF):** Sushi quantizes attention, shared experts, `lm_head`, and DSpark in its Metal `SPEC1` codec (plus 4-bit affine embeddings and a `189 GiB` raw FP8 Engram table). Basalt runs its CUDA/Blackwell backbone in native GGUF (`Q8_0` attention/shared/embeddings/DSpark, `Q6_K` `lm_head`) with a compact `125.89 GiB` `Q5_K` NVMe-mapped Engram table.
3. **Bitrate-grouped expert order vs. canonical BF16 router order:** Sushi groups and permutes each layer's `384` routed experts by bitrate tier (`g0..g3`) together with permuted routers. These Basalt packs restore all `15,360` experts back to the base model's **canonical BF16 router order (`0..383`)** (verified `router_min_cos = 0.9999995`, `router_max_bias_abs = 0.0`) so Basalt's standard routers, DSpark drafter, and VRAM residency profiles match bit-for-bit.
4. **Attention sink convention (`1.75bpw` Rev. 2.0):** Sushi's `1.75bpw` Rev. 2.0 pack stores a Sushi-specific `+0.50` offset in `attn_sink`, whereas Basalt expects the original DeepSeek checkpoint convention preserved in the `Q8_0`/`F32` GGUF backbone.

Because only the STQ `PAIR1` routed expert payloads are transplanted (with zero requantization) into Basalt's native container and backbone, NVIDIA Blackwell / Linux users get STQ `PAIR1` compression and accuracy natively in Basalt, while Apple Silicon users should continue using [beamster's official packs](https://huggingface.co/beamster) directly in Sushi.

---

## Component Provenance & Bitrate Distribution

`1.75bpw-Q8Trunk` and `FullLoopCoda` losslessly repack upstream MIT-licensed STQ `PAIR1` experts from `beamster` with zero requantization. `STQ-2.750bpw` quantizes all `15,360` routed experts from scratch directly from official `deepseek-ai/DeepSeek-V4.1-Flash-1017` MXFP4 weights using 132K-token Hessian calibration (Full-LDLQ + sequential SwiGLU). All non-expert sections (`dense`, `gguf`, `engram`, `dspark/gguf`, `vision/mmproj`, `tokenizer/*`) are copied byte-identically across all three packs:

| Component | Format / Bitrate | Size | Upstream Source |
|---|---|---:|---|
| Routed experts (`1.75bpw-Q8Trunk`: `L00–L39`, `15,360` exp.) | STQ `PAIR1` (`pair1-w16-v1`, 4-group `2.5 / 2.0 / 1.625 / 1.5 bpw`) | `111.38 GiB` | [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) (Rev. 2.0, MIT) |
| Routed experts (`FullLoopCoda`: `L00–L23` `9,216` exp. + `L24–L39` `6,144` exp.) | STQ `PAIR1` (`pair1-w16-v1`: `L00–L23` `1.75bpw` + `L24–L39` `3.5 / 3.0 / 2.5 bpw`) | `136.01 GiB` | [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) (Rev. 2.0) + [beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw) (MIT) |
| Routed experts (`STQ-2.750bpw`: `L00–L39`, `15,360` exp.) | STQ `PAIR1` (`pair1-w16-v1`, 3-class `n40/d42`, `n46/d48`, `n54/d56`, avg `2.7500 bpw`, Full-LDLQ + Sequential SwiGLU) | `174.66 GiB` | Freshly quantized from [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT) |
| Attention, shared experts, token embeddings, output head (`gguf`) | `Q8_0` (attention, shared experts, embeddings), `Q6_K` (`lm_head`), `F32` (norms/routers/sinks) | `7.90 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-Q2_K_XL` Dynamic V3.1, MIT) |
| Dense resident weights & index (`dense`, `dense.index`) | `F32` / `BF16` | `0.56 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) / [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (MIT) |
| Engram table (`engram`, NVMe-mapped) | `Q5_K` (`768,022,850` rows) | `125.89 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`UD-Q2_K_XL` Shard 7, MIT) |
| DSpark speculative drafter (`dspark/gguf`) | `Q8_0` (3-stage DSpark) | `7.43 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) via [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (MIT) |
| Vision projector (`vision/mmproj`) | `BF16` (`--vision dynamic`) | `0.91 GiB` | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) via [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (MIT) |
| Tokenizer & chat template (`tokenizer/*`) | Original | `4.4 MiB` | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) via [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (MIT) |

### Per-Expert STQ `PAIR1` Bitrate Distribution (`15,360` Routed Experts per Pack)

| Rate (`gate`/`up` / `down`) | `bpw` | `STQ-1.75bpw-Q8Trunk` (`1.750` avg) | `STQ-FullLoopCoda` (`2.1393` avg) | `STQ-2.750bpw` (`2.7500` avg) |
|---|---:|---:|---:|---:|
| `n24 / d24` | `1.500` | `7,680` | `5,507` | `0` |
| `n26 / d26` | `1.625` | `3,189` | `1,873` | `0` |
| `n32 / d26` | `2.000 / 1.625` | `1` | `1` | `0` |
| `n32 / d32` | `2.000` | `2,098` | `993` | `0` |
| `n40 / d40` | `2.500` | `2,392` | `4,331` | `0` |
| `n40 / d42` | `2.500 / 2.625` | `0` | `0` | `9,446` |
| `n46 / d48` | `2.875 / 3.000` | `0` | `0` | `3,950` |
| `n48 / d48` | `3.000` | `0` | `1,105` | `0` |
| `n54 / d56` | `3.375 / 3.500` | `0` | `0` | `1,964` |
| `n56 / d56` | `3.500` | `0` | `1,550` | `0` |

---

## Integrity

| File | Exact Size (Bytes) | Size (GiB) | SHA-256 |
|---|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` | `272,827,984,796` | `254.09 GiB` | `b1e1f89e66c363870c1a0c1340960f7c6827eab2953d2b82eeebc3d9f6590058` |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` | `299,279,363,057` | `278.73 GiB` | `d89d24607de500e940c3e46eff2832e125b18f49d680ba81136a94856ea96345` |
| `DeepSeek-V4.1-Flash-1017-STQ-2.750bpw.basalt` | `340,773,612,134` | `317.37 GiB` | `46d601e435c3ca93b403fe4aa0331d24e944eefca6d129c7402915b8d9351bc7` |

---

## Credits & License

- **DeepSeek-AI:** Original base model and weights — [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (**MIT License**, `Copyright (c) 2023 DeepSeek`).
- **Theinruj Toranavikrai ([beamivalice](https://github.com/beamivalice) / [beamster](https://huggingface.co/beamster)):** Creator of [sushi](https://github.com/beamivalice/sushi) (MIT, `Copyright (c) 2026 Theinruj Toranavikrai` & `David Dalcu`), the STQ (`PAIR1` / `SPEC1`) trellis quantization format, and both calibrated DeepSeek-V4.1 STQ expert quantizations ([1.75bpw Rev. 2.0](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw) & [2.7bpw](https://huggingface.co/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw), **MIT License**). Trellis coding builds on [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT).
- **Unsloth:** [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) Dynamic V3.1 `UD-Q2_K_XL` backbone weights, `Q5_K` Engram table, DSpark drafter, and vision projector (**MIT License**).
- **jesdga / Basalt:** [jesdga95/basalt](https://github.com/jesdga95/basalt) (fork of [Niko1221/Strata](https://github.com/Niko1221/Strata), **MIT License**) and [jesdga/DeepSeek-V4.1-Flash-1017-Basalt](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) (**MIT License**).
- **Jason Titus (`jasontitus` / `sliderforthewin`):** External MIT-licensed DeepSeek-V4.1 looped reasoning adapters ([sliderforthewin/Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash), not bundled in any file).

All model packs in this repository are distributed under the **[MIT License](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/LICENSE)** (verbatim copy of DeepSeek's MIT License included as [LICENSE](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/LICENSE); detailed upstream provenance and repack/quantization modifications are documented in [NOTICE](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt/blob/main/NOTICE)). These are **unofficial community packs** and are not affiliated with or endorsed by DeepSeek, beamster / Sushi, Unsloth, or Basalt.
