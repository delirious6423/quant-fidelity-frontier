---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - deepseek
  - deepseek-v4.1-flash
  - kurhah
  - tarkh
  - tkex
  - tvq
  - moe
  - cuda
  - quantization
  - speculative-decoding
  - dspark
language:
  - en
  - zh
  - fr
  - code
pipeline_tag: text-generation
---

<p align="center">
  <img src="./assets/kurhah_ds41_hero_banner.svg" alt="Kurhah v2 — DeepSeek-V4.1-Flash-1214 TKEX0001 v2 Hero Banner" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/kurhah-v2"><img src="https://img.shields.io/badge/Engine-Kurhah_v2_(v0.1.0)-111111?style=for-the-badge&logo=github&logoColor=white" alt="Kurhah v2 Engine" /></a>
  <a href="https://github.com/RubenTorney/kurhah-v2/releases"><img src="https://img.shields.io/badge/Release-v0.1.0_DeepSeek_Only-18181B?style=for-the-badge" alt="Release v0.1.0" /></a>
  <a href="https://github.com/RubenTorney/tarkh"><img src="https://img.shields.io/badge/Mobile_&_Pi_5-Tarkh_v2.2-27272A?style=for-the-badge" alt="Tarkh v2.2" /></a>
  <a href="#4-pillar-unassailable-benchmarks-2-rtx-3090"><img src="https://img.shields.io/badge/MATH--500-77%25_(+6_pts_vs_Unsloth)-2D6A4F?style=for-the-badge" alt="MATH-500 77%" /></a>
</p>

# DeepSeek-V4.1-Flash-1214 — Kurhah `TKEX0001 v2` Quants (`139.5 GiB` & `174.3 GiB`)

> **By [Ruben Torney](https://rubentorney.com)** · Built natively for [**`RubenTorney/kurhah-v2`**](https://github.com/RubenTorney/kurhah-v2) (`DeepSeek-V4.1-Flash-1214` C++20/CUDA inference engine, dual-GPU S2 split, native multi-shard `io_uring` `O_DIRECT` streaming, lossless `DSpark-5 Q8_0` speculative decoding).

These are **`TKEX0001 v2` Permuted-RHT TVQ** routed-expert quantizations of **`DeepSeek-V4.1-Flash-1214`** (`40` layers, `384` routed experts per layer = `15,360` experts, `top-6` routing) engineered specifically for consumer multi-GPU and single-GPU workstations (`2× RTX 3090`, `2× RTX 4090`, `1× RTX 3090/4090/5090`, `RTX Pro 6000`).

Across **`476` real end-to-end deterministic tasks per model (`1,428` total evaluations on `2× RTX 3090`, `temp=0.0`)**, **both Kurhah quants (`438/476 = 92.02%`) beat `Unsloth UD-IQ3_XXS` (`436/476 = 91.60%`, `208.9 GiB`)** while cutting routed-expert size by **`-34.6` to `-69.4 GiB`** and accelerating live decode by **`1.4×` to `2.55×`** (up to **`59.74 tok/s` peak**!).

---

## Which Quant Should You Choose? (Hardware Targets)

| Quantization Variant | Path in Repo | Routed Experts Size (Shards) | Target Hardware | `2× RTX 3090` Speed (avg / peak) | Quality Highlight |
|---|---|---:|---|---:|---|
| **`TKEX_139G_HQ+`** *(Recommended Daily Driver)* | `HQ_plus_139g/` | **`139.52 GiB`** (`4` native shards, `~35 GiB` ea, **zero `cat`**) | **2× RTX 3090 / 4090 (`48 GB` VRAM) + `128 GB` RAM** *(also great on `1× 24–32 GB` GPU + NVMe)* | **`39.95–44.43 tok/s`** (**`59.74` pk**, **`2.55×`** vs Unsloth) | **`77/100` MATH-500 (+6 pts!)**, **`98.0%` GSM8K**, `96.34%` HumanEval, **`-56.4%` PCIe** |
| **`TKEX_174G_XL`** *(Max Precision Leader)* | `XL_174g/` | **`174.32 GiB`** (`5` native shards, `~35 GiB` ea, **zero `cat`**) | **2× RTX 3090 / 4090 / 1× RTX Pro 6000 (`96 GB`) + `128–192 GB` RAM** | **`26.93–29.25 tok/s`** (**`41.73` pk**, **`1.68×`** vs Unsloth) | **Beats `GGUF Q3_K_S (225 GiB)` on 40L Code/Math/JSON KL**, exact **`10/12`** P4 tie w/ Unsloth, **`98.0%` GSM8K (`0` losses)** |
| **Companion Routing Profile** *(Required)* | `deepseek41-flash-1214-native.chrp` | `61 KiB` | All GPUs | — | Native `1214` expert-heat profile for optimal VRAM pre-pinning |
| **Companion `DSpark-5 Q8_0`** *(Optional)* | `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` | `7.5 GiB` | `>= 48 GB` VRAM (`2× 3090`, `96 GB` GPU) | **`+12–20%`** extra decode (`36.5` avg / `38.0` pk on P4) | Lossless MTP speculative draft head (`ds_dspark.cu` `Q8_0` CUDA kernel) |

> **Zero Concatenation Required (`native multi-shard TKEX0001 v2`)**: Pass the first file (`tarkh_ds41_HQ_plus_139g.tkex` or `tarkh_ds41_XL_174g.tkex`) directly to `--tarkh-experts`. `kurhah-serve` automatically discovers and opens `.shard1`, `.shard2`, … via `io_uring` `O_DIRECT` with **zero `cat` step and zero duplicated disk space**.
>
> **How the Hybrid Base GGUF Works**: `DeepSeek-V4.1-Flash-1214` separates its dense layers (`8.52 GiB`) and NVMe-mmap'd Engram N-gram table (`150.2 GiB`) from its `15,360` routed experts. Point `kurhah-serve` at **any** existing `DeepSeek-V4.1-Flash-1214` GGUF base (e.g., `UD-IQ1_S`, `UD-IQ2_XXS`, `UD-IQ3_XXS`, or official base + `--engram-file`) and pass `--tarkh-experts <file.tkex>`. `kurhah-serve` completely ignores the GGUF's routed experts and loads 100% of routed experts from your `TKEX0001 v2` shards.

---

## 4-Pillar Unassailable Benchmarks (`2× RTX 3090`)

<p align="center">
  <img src="./assets/kurhah_ds41_4pillar_quality_speed.svg" alt="Kurhah 4-Pillar Quality & Speed Duel vs Unsloth UD-IQ3_XXS" width="100%" />
</p>

### Pillar 2 — Live End-to-End Quality & Speed (`476` Real Tasks / Model · `temp=0.0`)

Every model was evaluated on the **exact same `2× RTX 3090` engine** (`kurhah-serve --ds-split-gpu 20 --stage-rows 5 --disk-ring 192 --ram-headroom-gib 3`), with byte-identical `DeepSeek-V4.1-Flash-1214` token IDs, `temp=0.0`, `top_p=1.0`, `enable_thinking=False`:

| Model Variant (Routed Experts) | VRAM Slots (`2×3090`) | `HumanEval-164` (Acc \| avg/pk `tg`) | `GSM8K-200` (Acc \| avg/pk `tg`) | `MATH-500-100` (Acc \| avg/pk `tg`) | `P4-12` (Acc \| avg/pk `tg` \| PCIe) | **Aggregate `476` Tasks** |
|---|---:|---:|---:|---:|---:|---:|
| **`Kurhah TKEX_139G_HQ+`** (`139.52 GiB`) | **`3,830`** (`+53%`) | `158/164` (`96.34%`) \| **`42.19` / `55.32 t/s`** | **`196/200` (`98.0%`)** \| **`39.95` / `48.40 t/s`** | **`77/100` (`77.0%`)** \| **`44.43` / `59.74 t/s`** | `7/12` \| **`32.56` / `36.93 t/s`** \| **`380 MB/t`** | **`438/476` (`92.02%`)** |
| **`Kurhah TKEX_174G_XL`** (`174.32 GiB`) | **`3,032`** (`+21%`) | `158/164` (`96.34%`) \| **`26.93` / `38.17 t/s`** | **`196/200` (`98.0%`)** \| **`27.59` / `34.29 t/s`** | **`74/100` (`74.0%`)** \| **`29.25` / `41.73 t/s`** | **`10/12`** \| **`19.95` / `25.89 t/s`** \| `602 MB/t` | **`438/476` (`92.02%`)** |
| `Unsloth UD-IQ3_XXS` (`208.89 GiB`, ref) | `2,502` | `160/164` (`97.56%`) \| `18.58` / `25.24 t/s` | `195/200` (`97.5%`) \| `16.79` / `23.53 t/s` | `71/100` (`71.0%`) \| `17.43` / `27.26 t/s` | `10/12` \| `14.32` / `19.03 t/s` \| `872 MB/t` | `436/476` (`91.60%`) |

### Pillar 1 — Exact 40-Layer Teacher-Logit Divergence (vs Official `510 GiB` Teacher + Exact Engram)

<p align="center">
  <img src="./assets/kurhah_ds41_teacher_kl_frontier.svg" alt="TKEX0001 v2 40-Layer Teacher KL Pareto Frontier" width="100%" />
</p>

| Quantization Track | Disk Size | WT2 PPL (`ΔPPL`) / KL / Top-1 | Code KL / Top-1 / HC-Flip | Math KL / Top-1 / HC-Flip | JSON PPL / KL / Top-1 |
|---|---:|---|---|---|---|
| `GGUF Q3_K_S` *(reference)* | `225.0 GiB` | `3.2869` (`+0.131`) / `0.09601` / `90.21%` | `0.02327` / `96.22%` / `0.000%` | `0.03681` / `96.09%` / `0.451%` | `2.4784` / `0.03418` / `94.14%` |
| **`TKEX_174G_XL`** *(Kurhah)* | **`174.3 GiB`** (`-51 GiB`) | `3.3668` (`+0.211`) / `0.11472` / `89.48%` | **`0.02266` / `96.35%` / `0.000%`** | **`0.02457` / `97.59%` / `0.075%`** | **`2.4599` / `0.03002` / `94.27%`** |
| `TKEX_137G_HQ` *(pre-HQ+)* | `137.0 GiB` | `3.8058` (`+0.650`) / `0.26182` / `83.76%` | `0.04775` / `94.53%` / `0.107%` | `0.05526` / `96.22%` / `0.226%` | `2.4585` / `0.06299` / `91.08%` |
| `TKEX_112G_BAL` | `112.0 GiB` | `4.6618` (`+1.506`) / `0.46068` / `77.19%` | `0.08230` / `91.93%` / `0.214%` | `0.09690` / `94.73%` / `1.579%` | `2.5863` / `0.12948` / `88.80%` |

### Pillar 3 — Paired Statistical Rigor (Exact McNemar + 10,000-Resample Bootstrap 95% CI)

| Comparison (`A vs B`) | Benchmark | `ΔAcc (A − B)` | 95% Bootstrap CI | Paired Wins (`A / B`) | Exact McNemar `p` | Verdict |
|---|---|---:|---|---:|---:|---|
| `TKEX_139G_HQ+` vs `Unsloth` | **MATH-500-100** | **`+6.00 pts`** | `[+0.00, +13.00]` | **`9 / 3`** | `0.1460` | Statistical parity (Kurhah `+6 pts`) |
| `TKEX_139G_HQ+` vs `Unsloth` | **GSM8K-200** | **`+0.50 pts`** | `[-1.00, +2.50]` | **`2 / 1`** | `1.0000` | Statistical parity (Kurhah leads) |
| `TKEX_139G_HQ+` vs `Unsloth` | **HumanEval-164** | `-1.22 pts` | `[-3.05, +0.00]` | `0 / 2` | `0.5000` | Statistical parity (`p ≥ 0.05`) |
| `TKEX_174G_XL` vs `Unsloth` | **P4 12-Prompt** | **`+0.00 pts`** | `[+0.00, +0.00]` | **`0 / 0`** | **`1.0000`** | **100% exact tie (`10/12`)** |
| `TKEX_174G_XL` vs `Unsloth` | **GSM8K-200** | **`+0.50 pts`** | `[+0.00, +1.50]` | **`1 / 0`** | `1.0000` | Statistical parity (`0` losses!) |
| `TKEX_174G_XL` vs `Unsloth` | **MATH-500-100** | **`+3.00 pts`** | `[-2.00, +8.00]` | **`5 / 2`** | `0.4531` | Statistical parity (Kurhah `+3 pts`) |

> **Full Verbatim Side-by-Side Prompt Outputs (Pillar 4 — all 12 prompts `P01..P12`)**: Inspect every generated line side-by-side in [`docs/pillar4_side_by_side_prompts.md`](./docs/pillar4_side_by_side_prompts.md) and the full audit tables in [`docs/summary_comparison_table.md`](./docs/summary_comparison_table.md).

---

## Why `TKEX0001 v2` Runs `2.55×` Faster on Consumer GPUs

<p align="center">
  <img src="./assets/kurhah_ds41_vram_pcie_architecture.svg" alt="Kurhah VRAM Expert Cache Slots, PCIe Traffic & Hardware Targets" width="100%" />
</p>

1. **Permuted Randomized Hadamard Transform (`Permuted-RHT`, `FWHT-256`) + Sub-3-Bit Vector Quantization (`TVQ`)**: Decorrelates activation & weight outliers per layer before compact integer codebook packing, eliminating outlier clipping while slashing per-expert blob size to `8.87–13.29 MB`.
2. **+53% More Resident VRAM Experts**: On `2× RTX 3090` (`48 GiB` VRAM) with Dual-GPU `S2` layer-split (`--ds-split-gpu 20`), `TKEX_139G_HQ+` pins **`3,830` hot experts** directly in VRAM (`89.0%–94.7%` hit rate) vs `2,502` for Unsloth (`81.6%` hit rate), cutting PCIe streaming from **`871.5 → 380.2 MB/tok` (`-56.4%`)**.
3. **Lossless `DSpark-5 Q8_0` Speculative Decoding**: Native `Q8_0` CUDA MTP draft verification lifts `TKEX_139G_HQ+` to **`36.49 avg / 37.98 peak tok/s`** on mixed P4 prompts (`90.1%` hit rate) and **`44.43 avg / 59.74 peak tok/s`** on `MATH-500`.

---

## Quick Start with `Kurhah v2`

### 1. Build `kurhah-serve` (`DeepSeek-V4.1-Flash-1214` engine)
```bash
git clone https://github.com/RubenTorney/kurhah-v2.git
cd kurhah-v2
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKURHAH_CUDA_ARCHS="86"  # 80=A100, 86=3090, 89=4090, 120a=5090
cmake --build build -j
```

### 2. Download `TKEX_139G_HQ+` (Recommended) + Companion Files
```bash
huggingface-cli download RTorney/DeepSeek-V4.1-Flash-1214-Kurhah-TKEX \
  --include "HQ_plus_139g/*" "deepseek41-flash-1214-native.chrp" "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" \
  --local-dir ./models/ds41-kurhah
```

### 3. Launch OpenAI-Compatible API (`2× RTX 3090`)
```bash
python3 scripts/kurhah_openai_server.py \
  --bin ./build/kurhah-serve \
  --model /path/to/DeepSeek-V4.1-Flash-1214-00001-of-00007.gguf \
  --tarkh-experts ./models/ds41-kurhah/HQ_plus_139g/tarkh_ds41_HQ_plus_139g.tkex \
  --profile ./models/ds41-kurhah/deepseek41-flash-1214-native.chrp \
  --dspark-gguf ./models/ds41-kurhah/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf \
  --split-gpu 20 \
  --host 0.0.0.0 --port 8080
```
*(For single `24–32 GB` GPU workstations, simply omit `--split-gpu 20` and `--dspark-gguf`!)*

---

## Related Open-Source Projects by Ruben Torney

- [**`RubenTorney/kurhah-v2`**](https://github.com/RubenTorney/kurhah-v2) — Simplified C++20/CUDA DeepSeek-V4.1-Flash-1214 inference engine (`v0.1.0`)
- [**`RubenTorney/tarkh`**](https://github.com/RubenTorney/tarkh) — `Tarkh v2.2` Mobile & Edge AI engine (`Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini` on Android, iOS & Raspberry Pi 5)
- [**`RubenTorney/tarkhos`**](https://github.com/RubenTorney/tarkhos) — `TarkhOS v0` bare-metal Raspberry Pi 5 inference OS with zero-reboot `Smart OC v2` (`32.3–34.6 tok/s` on `Qwen4-35B`)
