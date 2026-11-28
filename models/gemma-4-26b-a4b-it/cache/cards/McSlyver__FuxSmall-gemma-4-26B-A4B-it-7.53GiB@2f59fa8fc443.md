---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: McSlyver
license: other
license_name: apache-2.0-weights-agpl-3.0-engine
license_link: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/LICENSING.md
language:
  - en
pipeline_tag: text-generation
tags:
  - 7.53GiB
  - fuxsmall
  - fuxfast
  - 2.5-bit
  - gemma4
  - gemma-4
  - moe
  - fuxmul
  - quantization
  - conversational
  - bitplane
  - lut4
  - apple-silicon
  - metal
  - windows
  - amd
  - avx512
  - avx2
  - android
  - adreno
  - mali
  - opencl
  - speculative-decoding
  - mtp
  - long-context
model-index:
  - name: FuxSmall-Gemma-4-26B-A4B-IT-7.53GiB
    results:
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: OpenAI GSM8K (main)
          type: openai/gsm8k
          config: main
          split: test
        metrics:
          - type: exact_match
            value: 91.51
            name: Exact Match (%) — 0-shot, greedy, no-think
        source:
          name: 'FuxMul A-v3 "Trust Me Bro" Benchmark Report (Mac M1 Pro Metal, 1207/1319)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/benchmarks/public_gsm8k_a_v3_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: AllenAI ARC-Challenge
          type: allenai/ai2_arc
          config: ARC-Challenge
          split: test
        metrics:
          - type: accuracy
            value: 92.24
            name: Accuracy (%) — 0-shot, greedy, no-think
        source:
          name: 'FuxMul A-v3 "Trust Me Bro" Benchmark Report (Mac M1 Pro Metal, 1081/1172)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/benchmarks/public_arc_challenge_1172_a_v3_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: OpenAI HumanEval
          type: openai/openai_humaneval
          split: test
        metrics:
          - type: pass@1
            value: 83.54
            name: pass@1 (%) — 0-shot, greedy, no-think, max_tokens=512
        source:
          name: 'FuxMul A-v3 "Trust Me Bro" Benchmark Report (Mac M1 Pro Metal, 137/164)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/benchmarks/public_humaneval_164_a_v3_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: cais/mmlu (57-subject stratified, 20/subject)
          type: cais/mmlu
          config: all
          split: test
        metrics:
          - type: accuracy
            value: 73.51
            name: Accuracy (%) — 5-shot, greedy, no-think (1140 Q)
        source:
          name: 'FuxMul A-v3 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 838/1140)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: Rowan/hellaswag (first 1,000 validation items)
          type: Rowan/hellaswag
          split: validation
        metrics:
          - type: accuracy
            value: 80.0
            name: Accuracy (%) — 0-shot, greedy, no-think (1000 Q)
        source:
          name: 'FuxMul A-v3 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 800/1000)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
---

# FuxSmall & FuxFast — Gemma-4-26B-A4B-IT (7.53 GiB Direct-BF16 FuxMul Pack)

<p>
  <img src="https://img.shields.io/badge/FuxSmall_Pack-7.53_GiB_(6.25x_vs_BF16)-00b894?style=flat-square" alt="FuxSmall Weight Pack: 7.53 GiB (6.25x smaller than BF16)" />
  <img src="https://img.shields.io/badge/GSM8K-91.51%25_(1207%2F1319)-2563eb?style=flat-square" alt="GSM8K: 91.51% (1,207/1,319)" />
  <img src="https://img.shields.io/badge/ARC--Challenge-92.24%25_(1081%2F1172)-2563eb?style=flat-square" alt="ARC-Challenge: 92.24% (1,081/1,172)" />
  <img src="https://img.shields.io/badge/HumanEval-83.54%25_(137%2F164)-2563eb?style=flat-square" alt="HumanEval: 83.54% (137/164)" />
  <img src="https://img.shields.io/badge/MMLU_5--shot-73.51%25_(838%2F1140)-2563eb?style=flat-square" alt="MMLU 5-shot: 73.51% (838/1,140)" />
  <img src="https://img.shields.io/badge/HellaSwag-80.00%25_(800%2F1000)-2563eb?style=flat-square" alt="HellaSwag: 80.00% (800/1,000)" />
  <img src="https://img.shields.io/badge/Mac_M1_Pro-90.4_tok%2Fs_peak-7c3aed?style=flat-square" alt="Mac M1 Pro: 90.4 tok/s peak" />
  <img src="https://img.shields.io/badge/Win_890M_GPU-65.7_tok%2Fs_peak-7c3aed?style=flat-square" alt="Windows 890M GPU: 65.7 tok/s peak" />
  <img src="https://img.shields.io/badge/Android_v4-10.0--11.5_tok%2Fs-ea580c?style=flat-square" alt="Android v4 12GB: 10.0-11.5 tok/s" />
  <img src="https://img.shields.io/badge/128K_KV_Cache-1.47_GiB_(40.7x_smaller)-0f766e?style=flat-square" alt="128K KV Cache: 1.47 GiB (40.7x smaller)" />
</p>

**Not just FuxSmall — FuxFast too.** Run Google's 26-billion-parameter `Gemma-4-26B-A4B-IT` Mixture-of-Experts model **100% offline across Apple Silicon macOS, Windows x86-64, and Android ARM64** in a unified **7.53 GiB** (`8,083,193,856 B`) bitplane weight pack compiled **directly from official Google BF16 weights** — **zero PyTorch or `llama.cpp` dependencies**.

**What's new in the FuxSmall & FuxFast engine release (100% drop-in compatible with existing `A-v3` weights!):**
- **`150.5 MiB` All-GPU Speculative MTP (`-284 MiB` / `2.88×` smaller VRAM across Mac Metal, Windows OpenCL `ABI v3`, and Android OpenCL v4):** Packs the on-disk `434.0 MiB` `mtp_gemma4_26b_flat.bin` on load into a **Shared-Sign `1P-Syzygy` LM head + `Q4_g32` 4-layer drafter** with **100% verbatim `B=1 == MTP` greedy parity** (`+` a **`0.00 MiB` Zero-RAM Adaptive Suffix N-Gram** fallback on Mac Metal CLI via `--no-mtp`).
- **Native Gemma-4 `4K–128K` Long Context (`40.74×` smaller KV + `3–6 KiB` Zero-Table Cody-Waite RoPE):** Fixed FP16 Ring-SWA + native `attention_k_eq_v` FP16 Global KV shrinks `128K` KV cache from **`60.0 GiB` → `1.47 GiB`** (`1,508.12 MiB`), verified **`5/5 PASS`** from `4K` to `128K` with **zero WDDM TDRs** on Windows Radeon 890M and **`2.13×` faster `1.8K` prefill** (`14.4 s → 6.75 s`) on Mac M1 Pro Metal.
- **Android OpenCL v4 (`Zero-LUT Uniform Broadcast FP32` + `GQA-8` Global SDPA + `8K–16K` Context):** Eliminated Mali-G78 L1 bank conflicts and sped up both mobile GPUs dramatically — **Galaxy Tab S9 (`Adreno 740`, 12 GB)** reaches **`10.00 tok/s` (`11.48` peak, v4 CLI vs `7.08` v3 APK; `8.63 tok/s` live in v4 APK)**, **2021 Galaxy S21 Ultra (`Mali-G78`, 16 GB)** reaches **`8.83 tok/s` (`9.96` peak, v4 CLI vs `5.56` v3 APK)**, and `FuxMulChat.apk` now ships with **`8,192`-token context** (with **`16,384` tokens** verified live via CLI on 12 GB Tab S9).

**"Trust me bro" benchmark accuracy on `FuxMul A-v3` (`7.53 GiB`, greedy, no thinking):** **`91.51%` OpenAI GSM8K (`1,207/1,319`)**, **`92.24%` AllenAI ARC-Challenge (`1,081/1,172`)**, **`83.54%` OpenAI HumanEval (`137/164` `pass@1`)**, **`73.51%` 5-Shot MMLU (`838/1,140`)**, and **`80.00%` 0-Shot HellaSwag (`800/1,000`)** — an **`84.16%` 5-task average across `4,795` problems**, plus **`20/20 (100.0%)`** on our cross-platform executable regression suite across Mac, Windows, and Android. Ships with the offline **Desktop Chat Web UI** (`engine/fuxmul_chat.py`) and our clean-room **241 KiB Android Chat APK**: **[Download `FuxMulChat.apk`](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/resolve/main/engine/android_app/FuxMulChat.apk)**.

**Quick Jump:** ["Trust Me Bro" Benchmarks](#public-trust-me-bro-benchmarks) · [Speed Scoreboard](#cross-platform-fuxfast-speed-scoreboard) · [4K–128K Long Context](#long-context-4k-128k-kv-and-prefill) · [Licensing](#licensing) · [Download](#prerequisites-and-download) · [macOS](#apple-silicon-mac-quickstart) · [Windows](#windows-pc-quickstart) · [Android APK](#android-chat-app-quickstart) · [Architecture](#architecture-inside-the-pack) · [Checksums](#repository-contents-and-checksums) · [Limitations](#current-limitations)

---

## Live On-Device Android Chat

<table>
  <tr>
    <td align="center" width="54%">
      <img src="assets/demo_tabs9_adreno740.png" alt="FuxMul Chat running Gemma-4-26B A-v3 on Samsung Galaxy Tab S9 (Adreno 740)" width="420" /><br/>
      <sub><b>Galaxy Tab S9 (12 GB, Adreno 740, Android 16)</b> — live <code>A-v3</code> logic deduction inside <code>FuxMulChat.apk</code> (updated v4 engine: <b>8.63 tok/s</b> live APK / <b>10.00 / 11.48 tok/s</b> v4 CLI, 8,192-tok context)</sub>
    </td>
    <td align="center" width="46%">
      <img src="assets/demo_s21ultra_mali_g78.png" alt="FuxMul Chat running Gemma-4-26B A-v3 on Samsung Galaxy S21 Ultra (ARM Mali-G78)" width="350" /><br/>
      <sub><b>2021 Galaxy S21 Ultra (16 GB, ARM Mali-G78, Android 15)</b> — live <code>A-v3</code> Python generation inside <code>FuxMulChat.apk</code> (updated v4 engine: <b>8.83 / 9.96 tok/s</b> v4 CLI, 2.2 GiB free RAM)</sub>
    </td>
  </tr>
</table>

---

## Public "Trust Me Bro" Benchmarks

Every number below comes from our open, auditable grading scripts and full raw JSON logs in `benchmarks/` (greedy `temp = 0`, **without** thinking mode, `Cascade-32` LM-head shortlist on `.astca`):

### 1. Five-Task "Trust Me Bro" Benchmarks on `FuxMul A-v3` (`7.53 GiB`, `4,795` Problems Total → **`84.16%`** Mean)

| "Trust Me Bro" Benchmark | Protocol | Score | Accuracy | Mean Decode | Evidence |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **OpenAI GSM8K** (`openai/gsm8k`, `main` test) | 0-shot greedy `exact_match` (`max_tokens=768`, Mac M1 Pro Metal) | **`1,207 / 1,319`** | **`91.51%`** | **79.40 tok/s** (`γ=3`) | [`JSON`](benchmarks/public_gsm8k_a_v3_report.json) |
| **AllenAI ARC-Challenge** (`allenai/ai2_arc`, test) | 0-shot greedy generative single-letter (`A–E`, Mac M1 Pro Metal) | **`1,081 / 1,172`** | **`92.24%`** | *(8-tok MCQ)* | [`JSON`](benchmarks/public_arc_challenge_1172_a_v3_report.json) |
| **OpenAI HumanEval** (`openai/openai_humaneval`, test) | 0-shot greedy `pass@1` (`max_tokens=512`, isolated subprocess exec) | **`137 / 164`** | **`83.54%`** | **83.58 tok/s** (`γ=3`) | [`JSON`](benchmarks/public_humaneval_164_a_v3_report.json) |
| **MMLU (57-Subject Stratified)** (`cais/mmlu`, test) | 5-shot greedy generative `A–D` (`57 × 20 = 1,140` Q, Radeon 890M OpenCL `ABI v3`) | **`838 / 1,140`** | **`73.51%`** | *(MCQ)* | [`JSON`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) |
| **HellaSwag** (`Rowan/hellaswag`, first `1,000` val) | 0-shot greedy generative `A–D` (`1,000` Q, Radeon 890M OpenCL `ABI v3`) | **`800 / 1,000`** | **`80.00%`** | *(MCQ)* | [`JSON`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) |

### 2. Same-Harness "Trust Me Bro" Tier Comparison (`MMLU`, `HellaSwag`, & Held-Out `T=2,603` BF16 `KL`)

Evaluated on the **exact same `1,140`-question 5-shot MMLU**, **`1,000`-item 0-shot HellaSwag**, and **held-out `T=2,603` chat-templated exact BF16 `KL(BF16 || *)` (`1,965` assistant tokens)** suites across our FuxMul `.astca` tiers and Google's official `Q4_0` reference (`llama.cpp` Vulkan):

| Model | Format | Size (`GiB`) | Asst Mean `KL` (nats) | Asst Top-1 vs BF16 | 5-Shot MMLU (`1,140` Q) | 0-Shot HellaSwag (`1,000` Q) | Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FuxMul A-v4.1`** *(verified 8 GB GPU sibling tier)* | `.astca` | **`6.40 GiB`** | **`0.36129`** | **`86.67%`** | **`67.37%` (`768/1140`)** | **`75.20%` (`752/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul A-v3` (shipped in this repo)** | `.astca` | **`7.53 GiB`** | **`0.23877`** | **`89.41%`** | **`73.51%` (`838/1140`)** | **`80.00%` (`800/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul B-v4`** *(verified 12–16 GB sibling tier)* | `.astca` | **`9.10 GiB`** | **`0.15483`** | **`91.15%`** | **`77.11%` (`879/1140`)** | **`82.50%` (`825/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| `Google Official Q4_0` (QAT reference) | `.gguf` | `13.61 GiB` | `0.04273` | `94.61%` | `79.12%` (`902/1140`) | `83.40%` (`834/1000`) | [`Google Q4_0`](benchmarks/gemma4_26b_gguf_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |

*Scope note: This repository ships **`gemma4_26b_a4b_fuxmul_a_v3.astca` (`7.53 GiB`)**. The shipped Windows OpenCL `ABI v3` engine (`engine/windows/fuxmul_win_gpu.dll`) already includes native support (`tok_mode=1` `2P FWHT-64` embeddings + `enc=1..6` base-3 ternary / `gs128`) for our verified sibling **`A-v4.1` (`6.40 GiB`, `20/20` at `55.16 / 63.82 tok/s`)** and **`B-v4` (`9.10 GiB`, `20/20` at `max_tokens=512`, `49.93 / 58.14 tok/s`)** packs ([`A-v4.1 JSON`](benchmarks/win_opencl_v4_av41_verify20.json), [`B-v4 JSON`](benchmarks/win_opencl_abiv3_bv4_verify20_mt512.json)). Note on raw perplexity: `google/gemma-4-26B-A4B-it` is heavily instruction-tuned for `<|turn>` chat format (untemplated raw `<bos>` WikiText-2 text yields `PPL > 19,000` even on unquantized official BF16), so full task splits plus held-out chat-templated `KL(BF16 || *)` are used instead.*

---

## Cross-Platform FuxFast Speed Scoreboard

Every row below runs **`FuxMul A-v3` (`7.53 GiB`)** on the **shipped engines in `engine/`** (greedy decoding, `max_tokens = 384`, MTP speculative depth `γ = 3` on Mac/Android, `γ = 4` on Windows GPU, and `γ = 0` standard single-token decode on Windows CPU / 2018 Vega 8), scored by the hardened executable validators in [`benchmarks/gemma4_eval_harness_v2.py`](benchmarks/gemma4_eval_harness_v2.py). Decode columns show **decode-only tokens/sec** (`16p` short-context mean / peak, `all-20p` mean, and `1.8K` long-context needle decode with prompt prefill latency in parentheses).

| Device & Backend | Scope | 16p Mean / Peak (All-20p) | 1.8K Needle Decode (Prefill Time) | Evidence |
| :--- | :---: | :---: | :---: | :--- |
| **MacBook Pro M1 Pro** (32 GB, **Metal v3.5 + `150 MiB` MTP `γ=3`**) | **20/20** | **77.49 / 90.36 tok/s** (`76.14`) | **70.73 tok/s** (**`6.75 s`** — `2.13×` faster pf!) | [`JSON`](benchmarks/mac_metal_v35_26b_a_v3_g3_20p_report.json) |
| **MacBook Pro M1 Pro** (32 GB, prior Metal v3 baseline, `434 MiB` MTP) | **20/20** | **82.78 / 90.83 tok/s** (`79.39`) | **65.84 tok/s** (`14.4 s`) | [`JSON`](benchmarks/mac_metal_v3_26b_a_v3_g3_20p_report.json) |
| **Windows PC — AMD Radeon 890M iGPU** (OpenCL **`ABI v3` + `150.5 MiB` MTP `γ=4`**) | **20/20** | **51.92 / 65.66 tok/s** (`48.91`) *(under bg CPU load)* | **36.85 tok/s** (**`13.55 s`** vs `23.1 s`!) | [`JSON`](benchmarks/win_opencl_abiv3_150m_mtp_av3_verify20.json) |
| **Windows PC — AMD Radeon 890M iGPU** (uncontended OpenCL + MTP `γ=4` baseline) | **20/20** | **58.44 / 67.17 tok/s** (`53.95`) | **35.98 tok/s** (`23.1 s`) | [`JSON`](benchmarks/win_rdna35_gpu_26b_a_v3_20p_report.json) |
| **Windows PC — AMD Ryzen AI 9 HX 470** (12C Zen 5 AVX-512 CPU, `γ=0`) | **20/20** | **24.96 / 25.59 tok/s** (`23.53`) | **17.81 tok/s** (`88.7 s`) | [`JSON`](benchmarks/win_zen5_avx512_26b_a_v3_20p_report.json) |
| **Galaxy Tab S9** (12 GB, Adreno 740, **Android OpenCL v4 CLI + `150.5 MiB` MTP `γ=3`, `8K` ctx**) | **20/20** | **10.00 / 11.48 tok/s** (`9.58`) *(vs `7.08` v3 APK)* | **7.92 tok/s** (**`116.2 s`** vs `151.9 s`) | [`JSON`](benchmarks/tabs9_adreno740_v4_26b_a_v3_20p_report.json) |
| **2021 Galaxy S21 Ultra** (16 GB, Mali-G78, **Android OpenCL v4 CLI + `150.5 MiB` MTP `γ=3`, `8K` ctx**) | **20/20** | **8.83 / 9.96 tok/s** (`8.45`) *(vs `5.56` v3 APK)* | **6.90 tok/s** (**`160.8 s`** vs `255.8 s`) | [`JSON`](benchmarks/s21ultra_mali_g78_v4_26b_a_v3_20p_report.json) |
| **2018 Windows PC — Ryzen 3 PRO 2200G / Vega 8** (16 GB DDR4, OpenCL GPU `γ=0`) | **4K Needle** | *(portable OpenCL 1.2, `268 MiB` compact KV)* | **6.07 tok/s** (`108.0 s`, `PASS`) | [`JSON`](benchmarks/win_vega8_gpu_v2_longctx_report.json) |
| **2018 Windows PC — Ryzen 3 PRO 2200G** (4C AVX2 CPU, 16 GB DDR4, `γ=0`) | **16/16** | **5.73 / 6.01 tok/s** *(16p core)* | *(4 long-prefill needles omitted; `1.48 GiB` private RAM + OS `mmap`)* | [`JSON`](benchmarks/win_ryzen2200g_avx2_26b_a_v3_report.json) |

*Android v4 highlights: Both v4 20-prompt suites ran via the headless `fuxmul_adreno_v3` CLI with `--max-seq-len 8192` and `150.5 MiB` MTP (`0` OOMs; Tab S9 `Min MemAvailable = 860 MiB`, S21 Ultra `Min MemAvailable = 2,229 MiB`). Inside the foreground `FuxMulChat.apk` v4 (`241 KiB`) WebView app on Tab S9, live interactive smoke checks verified Python binary search at `8.63 tok/s` (`3.34 tok/step`, `512 tok`) and Cat-Neuro Focus ON at `4.0 tok/step`. Prior v3 foreground APK 20-prompt reports (`tabs9_adreno740_v3_*` and `s21ultra_mali_g78_v3_*`) remain archived in `benchmarks/` for comparison.*

---

## Long-Context 4K-128K KV and Prefill

By exploiting Gemma 4's native architecture — **25 Sliding-Window Attention (`1,024`-tok Ring-SWA, fixed `228 MiB` FP16)** + **5 Global Attention layers with `attention_k_eq_v` (`10 KiB/tok` FP16)** — plus **Zero-Table 48-bit / Split Cody-Waite RoPE (`3–6 KiB` total instead of `384–768 MiB` trig tables)**, FuxMul scales cleanly to **`128K` context in `1.47 GiB` of KV cache (`40.74×` smaller than legacy `60.0 GiB` FP32 KV)**.

Verified end-to-end across **`4K / 16K / 32K / 64K / 128K`** on Windows 11 Radeon 890M (`gfx1150` `sudot4`, `MTP=ON`, `FuxMul B-v3`, **zero WDDM TDRs**, needle buried at `~37%` depth — [`win_opencl_v2_radeon890m_longctx.json`](benchmarks/win_opencl_v2_radeon890m_longctx.json)):

| `--max-seq-len` | Haystack Tokens | Compact FP16 KV | Legacy FP32 KV | KV Compression | Prefill (`tok/s`) | Prefill (`s`) | MTP Decode (`tok/s`) | WorkingSet (`MiB`) | Needle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4,096`** | `3,835` | **`268.12 MiB`** | `1,920.0 MiB` | **`7.16×`** | **`164.38 tok/s`** | `23.33 s` | **`40.70 tok/s`** | `11,100 MiB` | **PASS** |
| **`16,384`** | `16,100` | **`388.12 MiB`** | `7,680.0 MiB` | **`19.79×`** | **`135.54 tok/s`** | `118.78 s` | **`27.12 tok/s`** | `11,168 MiB` | **PASS** |
| **`32,768`** | `32,490` | **`548.12 MiB`** | `15,360.0 MiB` | **`28.02×`** | **`108.23 tok/s`** | `300.19 s` | **`18.51 tok/s`** | `11,404 MiB` | **PASS** |
| **`65,536`** | **`65,270`** | **`868.12 MiB`** | `30,720.0 MiB` | **`35.39×`** | **`77.98 tok/s`** | `836.98 s` | **`10.38 tok/s`** | `11,726 MiB` | **PASS** |
| **`131,072`** | `15,990` + `pos=130,540` | **`1,508.12 MiB`** (`1.47 GiB`) | `61,440.0 MiB` (`60.0 GiB`) | **`40.74×`** | **`136.70 tok/s`** | `116.97 s` | **`27.71 tok/s`** | `12,365 MiB` | **PASS** (`pos=130,540` `cos=0.9999999`) |

*On Android 12 GB (`Galaxy Tab S9`, Adreno 740), live CLI console runs (`fuxmul_adreno_v3 --mode longctx --max-seq-len 8192/16384`, noted in [`tabs9_adreno740_v4_26b_a_v3_20p_report.json`](benchmarks/tabs9_adreno740_v4_26b_a_v3_20p_report.json)) verified our `GQA-8` Global SDPA kernel (`mb3b_glb_gqa8` + `km2_glb_gqa8`) cutting Global SDPA prefill slope `19.3×` (`+40.6 s/1K → +2.1 s/1K`) and passing both `8K` (`13.64 tok/s` pf, `3.98 tok/s` dec) and `16K` (`16,192` tokens, `12.20 tok/s` pf, `3.39 tok/s` dec, `899 MiB` free RAM) needle recall with bit-exact 36-token outputs across Adreno 740 and Mali-G78. On 2018 16 GB Vega 8 (`gfx902`), `4K` needle recall passed cleanly in `268.12 MiB` KV (`16K–64K` exceeded the 16 GB APU's ~8.1 GiB WDDM shared-memory ceiling).*

---

## Licensing

| Scope | Files | License |
| :--- | :--- | :--- |
| **Model Weights, Tokenizer, Checksums, "Trust Me Bro" Benchmarks & Demo Images** | Root `*.astca`, `*.bin`, `gemma4_tokenizer.json`, `SHA256SUMS.txt`, `benchmarks/**`, `assets/**` | **Apache License 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) |
| **FuxMul Inference Engine, Kernels, Web UI, CLIs, Android App & Prebuilt Binaries** | Everything under `engine/**` | **GNU AGPL-3.0-or-later** **OR** **Commercial** (`LicenseRef-FuxMul-Commercial`) — see [`LICENSING.md`](LICENSING.md), [`engine/LICENSE`](engine/LICENSE), and [`engine/COMMERCIAL-LICENSE.md`](engine/COMMERCIAL-LICENSE.md) |

---

## Prerequisites and Download

### Supported Platforms and Minimum Specs (Read Before Downloading 8.0 GiB)

- **macOS:** Apple Silicon (`M1` / `M2` / `M3` / `M4`, ARM64 only — Intel Macs are not supported). **16+ GB RAM** recommended for Metal GPU (`8 GB` Macs supported via CPU `--backend neon`).
- **Windows:** Windows 10/11 x86-64 (Windows ARM64 is not supported; native Linux prebuilts are not shipped yet). **16+ GB RAM** (AVX2/AVX-512 CPU runs on virtually any x86-64 PC since 2013; OpenCL GPU runs on OpenCL 1.2+ GPUs with >= 8.5 GiB accessible GPU/UMA memory, auto-enabling the `150.5 MiB` MTP drafter whenever headroom permits).
- **Android:** Android 12+ (API 31+) ARM64 with **12+ GB RAM**, public vendor `libOpenCL.so`, and **>= 16.5 GiB free storage** during one-time GPU setup (reclaims back to **8.0 GiB** afterward).

### Python Environment and Download (Python 3.9+)

Create a clean virtual environment and install the 3 lightweight host packages (`numpy`, `tokenizers`, `huggingface_hub`):

**macOS / Linux (`bash` / `zsh`):**
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB --local-dir ./gemma4-fuxmul
cd ./gemma4-fuxmul
```

**Windows (`PowerShell`):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB --local-dir .\gemma4-fuxmul
cd .\gemma4-fuxmul
```

> **Download note:** Total download is approx. **8.0 GiB** (`engine/`, `benchmarks/`, and `assets/` add approx. `5.6 MiB`). `hf download` writes files without execute (`+x`) bits on POSIX, so invoke shell scripts with `bash engine/.../*.sh` as shown below.

---

## Apple Silicon Mac Quickstart

- **Metal GPU (`--backend metal`, default):** Uses our **Metal v3.5 (`ABI v2`)** engine with **`150.5 MiB` Shared-Sign `1P+Q4` MTP**, **Native FP16 Ring-SWA + `k_eq_v` Global KV**, **48-bit Cody-Waite RoPE**, and `--max-seq-len` up to **`131072` (`128K`)**. On a **16 GB Mac**, close heavy browsers/IDEs before running, or pass `--no-mtp` on `engine/fuxmul_mac.py` (CLI) to engage the **`0.00 MiB` Zero-RAM Adaptive Suffix N-Gram** speculative lane (or `--gamma 0` for exact `B=1`).
- **NEON CPU / 8 GB Macs (`--backend neon`):** Uses multiplier-free 4-bit LUT4 on CPU (`γ = 0`, single-digit tok/s) and supports optional 4096B-aligned `ExpertBlob` streaming.

### Run on Metal GPU (Default)

```bash
# Launch the offline dark-mode local Chat Web UI (auto-opens http://127.0.0.1:8765; supports --gamma 0, --port, --no-browser)
python3 engine/fuxmul_chat.py

# Multi-turn interactive terminal chat (default max-tokens=384, max-seq-len=2560; supports --no-mtp for 0 MiB N-Gram and --max-seq-len up to 131072)
python3 engine/fuxmul_mac.py --chat

# Single prompt (add --thinking for Gemma 4's thinking channel with graceful budget auto-close)
python3 engine/fuxmul_mac.py --prompt "Write a Python function for binary search."

# Fast parity + 4-prompt executable Python unit-test verification
python3 engine/fuxmul_mac.py --quick-verify

# Full verification: Full-262K vs Cascade-32 parity + 64-tok B=1 vs 150 MiB MTP check + 20-prompt hardened suite
python3 engine/fuxmul_mac.py --verify
```

### Run on ARM64 NEON CPU (or 8 GB Apple Silicon Mac via `ExpertBlob`)

```bash
# Run standard .astca directly on CPU NEON:
python3 engine/fuxmul_mac.py --backend neon --prompt "What is 2 + 2?"

# Optional (recommended on 8 GB Macs; requires ~7.53 GiB temporary free disk space for one-time 4K-aligned repack):
python3 engine/mac_neon/repack_expertblob.py \
  gemma4_26b_a4b_fuxmul_a_v3.astca \
  gemma4_26b_a4b_fuxmul_a_v3_blob.astca

python3 engine/fuxmul_mac.py --backend neon \
  --model gemma4_26b_a4b_fuxmul_a_v3_blob.astca \
  --chat
```

### Rebuilding the macOS Libraries Locally (Optional / Gatekeeper)

Prebuilt `.dylib` files are ad-hoc signed. If macOS Gatekeeper blocks loading a downloaded `.dylib`, either clear quarantine (`xattr -d com.apple.quarantine engine/mac_*/*.dylib`) or rebuild locally with Xcode Command Line Tools (`xcode-select --install`):

```bash
bash engine/mac_metal/build_mac_metal.sh
bash engine/mac_neon/build_mac_neon.sh
```

---

## Windows PC Quickstart

Works out-of-the-box on Windows 10/11 x86-64 with **zero CUDA, ROCm, HIP, Vulkan, or C++ Redistributable installation** — all three prebuilt DLLs in `engine/windows/` are statically linked (importing only `KERNEL32.dll` + Windows UCRT), and `--backend auto` picks the fastest safe backend automatically:

1. **OpenCL GPU + `150.5 MiB` 4-Layer MTP (`fuxmul_win_gpu.dll`, `ABI v3`):** Dynamically loads Windows `OpenCL.dll` on OpenCL 1.2+ GPUs, supports **`4K–128K` context (`1.47 GiB` KV at `128K`)**, includes a pre-RDNA2 hex `gfx` ISA fast-path guard, and supports both `A-v3` (`tok_mode=0`) and v4 (`tok_mode=1` + `enc=1..6`) `.astca` packs. Verified live on **AMD Radeon 890M (RDNA 3.5 `sudot4`)** and **2018 AMD Radeon Vega 8 (`gfx902`, portable OpenCL 1.2)**; also includes an AMD RDNA 2 (`sdot4`) tier and portable OpenCL 1.2 fallback for NVIDIA GeForce/RTX & Intel Arc/Iris GPUs (community reports welcome).
2. **AVX-512 VNNI CPU (`fuxmul_win_avx512.dll`):** Zero-copy `mmap` (`24.96 tok/s` verified on Ryzen AI 9 HX 470, `0.69 s` cold init) — only loaded after CPUID confirms `AVX512F + BW + DQ + VL + VNNI`.
3. **Universal x86-64 AVX2 CPU (`fuxmul_win_avx2.dll`):** Zero AVX-512 instructions — runs on virtually any Windows PC made since 2013 (Intel Haswell+ / AMD Zen 1+), verified at `5.73 tok/s` (`16/16`) on a 2018 4-core Ryzen 3 PRO 2200G with 16 GB DDR4 and no discrete GPU.

### Run on Windows (Auto-Detect Backend)

```powershell
# Launch the offline dark-mode local Chat Web UI (auto-opens http://127.0.0.1:8765; auto-detects GPU -> AVX-512 -> AVX2)
python engine\fuxmul_chat.py

# Or run the interactive terminal CLI (supports /continue, /clear, --thinking, --max-seq-len up to 131072, --backend auto|gpu|avx512|avx2)
python engine\fuxmul_win.py --chat

# Fast parity + 4-prompt Python unit-test verification
python engine\fuxmul_win.py --quick-verify

# Full parity + 20-prompt hardened suite
python engine\fuxmul_win.py --verify
```

### Rebuilding the Windows DLLs Locally (Optional — MinGW-w64 GCC; `avx2` Also Supports MSVC)

```powershell
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_gpu.ps1
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_avx512.ps1
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_avx2.ps1
```

---

## Android Chat App Quickstart

Chat directly with **Gemma-4-26B-A4B-IT (`A-v3`)** on your Android phone or tablet using our clean-room **241 KiB** offline APK (powered by **Android OpenCL v4**) — **[Download `FuxMulChat.apk`](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/resolve/main/engine/android_app/FuxMulChat.apk)** — featuring **`8,192`-token context (auto-trim)**, **Zero-LUT Uniform Broadcast FP32** kernels, **`150 MiB` Shared-Sign `1P+Q4` MTP**, **`GQA-8` Global SDPA**, built-in pure-C Gemma 4 BPE tokenizer (`30/30` parity across ASCII, UTF-8/emoji, code, math, and all 24 Gemma 4 special tokens), one-time in-app GPU weight optimizer, live token streaming, Markdown + Code Copy, Thinking Mode with graceful budget auto-close, seamless in-bubble `Continue ▸`, and optional zero-reload `Cat-Neuro Focus` (100% offline; zero external network requests).

### Requirements

- **Verified Hardware:** **Samsung Galaxy Tab S9** (`Adreno 740`, 12 GB RAM, Android 16) and **Samsung Galaxy S21 Ultra** (`Exynos 2100 / ARM Mali-G78 MP14`, 16 GB RAM, Android 15).
- **OS & Driver:** **Android 12+ (API 31+)** with public vendor `libOpenCL.so` (declared via `<uses-native-library>`).
- **Memory & Storage:** **12+ GB RAM** (`~280–307 MiB` more free RAM in v4 than v3 thanks to `150 MiB` MTP + `6 KiB` RoPE; close heavy background apps on 12 GB devices) and **>= 16.5 GiB free storage** during the one-time ~20 s GPU optimization. The in-app checkbox **"Delete source `.astca` after setup"** is enabled by default, reclaiming storage down to **8.0 GiB** automatically once optimization finishes.

### Install (ADB or Manual Sideload)

**Option A — One-Command ADB Install (Fastest):** Requires downloading the repo above, Android Platform Tools (`adb`), **Developer Options -> USB Debugging** enabled on the device, and Bash (macOS/Linux terminal or **Git Bash** on Windows):

```bash
cd ./gemma4-fuxmul
bash engine/android_app/install_android_app.sh
```

**Option B — Manual Sideload (No ADB):** Note that macOS requires `adb` or an MTP tool like OpenMTP to transfer files to Android, and sideloading a self-signed APK requires enabling *"Install unknown apps"* (dismissing Play Protect's unknown-developer warning):

1. Sideload [`FuxMulChat.apk`](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/resolve/main/engine/android_app/FuxMulChat.apk) and open **FuxMul Chat** once.
2. Place the 4 model files (`gemma4_26b_a4b_fuxmul_a_v3.astca`, `a_v3_manifest.bin`, `mtp_gemma4_26b_flat.bin`, `gemma4_tokenizer.json`) into `Download/gemma4-fuxmul/` and tap **Allow Downloads Access** in the app (or copy via USB into `Android/data/com.fuxmul.chat/files/fuxmul/` if accessible on your device).
3. Tap **Optimize for GPU (approx. 20s)** once (keep *"Delete source `.astca` after setup"* checked to reclaim approx. 8 GiB), then tap **Load 26B Model** and start chatting!

### Rebuilding the Android App from Source (Android NDK r25+ & SDK API 35)

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk-r27
export ANDROID_HOME=/path/to/android-sdk
bash engine/android_app/build_jni.sh
bash engine/android_app/build_apk.sh
```

---

## Android CLI Harness

### Requirements and Caveats

- **Device Requirements:** Same hardware, Android 12+, `12+ GB RAM`, and **>= 16.5 GiB** temporary storage requirements as the Android Chat App above, plus OpenCL 2.0/3.0 with `cl_khr_subgroups`.
- **CLI Modes:** `run_android.sh` supports **parity, profiler, and "trust me bro" benchmark modes (`paris` [parity] | `smoke` | `profile` | `full`)** using pre-tokenized prompts in `benchmarks/eval_20p_prompts.txt`; invoking `/data/local/tmp/fuxmul/fuxmul_adreno_v3` directly over `adb shell` also accepts `--max-seq-len` (up to `8192` / `16384`) and `--mode longctx` (for interactive on-device chat, use `FuxMulChat.apk` above).
- **Host Tools:** Requires `adb` with USB Debugging enabled and Bash (macOS/Linux or **Git Bash** on Windows; WSL does not forward USB natively without `usbipd-win`). If multiple Android devices are connected, prefix commands with `ANDROID_SERIAL=<device_id>`.

### Deploy and Verify

```bash
# Make sure you downloaded the repo first (see Prerequisites and Download above)
cd ./gemma4-fuxmul

# 1. Push binaries + 7.53 GiB .astca, run atomic tile-64 repack, delete temp .astca, and run smoke/parity check:
bash engine/android_adreno/run_android.sh smoke

# 2. Run the full 20-prompt executable "trust me bro" benchmark (~10-15 min including four 1.8K needles; keep device awake & plugged in):
bash engine/android_adreno/run_android.sh full

# 3. Score the pulled JSONL output (pure-Python scorer; works identically via fuxmul_mac.py or fuxmul_win.py on any OS):
python3 engine/fuxmul_mac.py --score-jsonl benchmarks/android_20p_out.jsonl
```

### Rebuilding the Android CLI Binaries from Source (Standard Android NDK r25+, API 31+)

```bash
export ANDROID_NDK_HOME=/path/to/android-ndk-r27
bash engine/android_adreno/build_android.sh
```

---

## Highlights

- **Compact 8.0 GiB Unified Pack:** Compresses the 26B MoE model to **7.53 GiB** (`gemma4_26b_a4b_fuxmul_a_v3.astca`) plus `434.0 MiB` on disk for the 4-layer MTP speculative drafter (`mtp_gemma4_26b_flat.bin`), which **packs down to `150.5 MiB` in GPU VRAM** at load time (`-284 MiB` / `2.88×` smaller!) across Mac Metal, Windows OpenCL, and Android OpenCL.
- **Bitplane Execution Across 4 GPU Vendors + ARM64/x86-64 CPUs:** Every quantized linear layer uses unitary **FWHT-64** (Fast Walsh-Hadamard Transform, block size 64) orthogonalization with 2-plane **Syzygy-4x4** (4-bit bitplane) on the attention/shared-FFN **Spine** and 1-plane **Syzygy-4** (2-bit bitplane) across all **3,840 MoE experts** (`30 layers × 128 experts`).
  - **Mobile GPU Execution (Android OpenCL v4):** Uses **Zero-LUT Uniform Broadcast FP32** (`512 B` `xcol[64]` eliminating 16-way ARM Valhall L1 bank conflicts while boosting Adreno 740 `+41%` and Mali-G78 `+59%`!) + **`GQA-8` Global `k_eq_v` SDPA** (`19.3×` lower long-context prefill slope).
  - **CPU Execution:** Executes quantized Spine & MoE bitplane linear layers via **multiplier-free 4-bit LUT4** (Apple Silicon ARM64 NEON and x86-64 AVX2) and **8-bit integer-dot `vpdpbusd`** (x86-64 AVX-512 VNNI).
  - **Desktop GPU Execution:** Windows `fuxmul_win_gpu.dll` (`ABI v3`) dynamically loads Windows `OpenCL.dll` with hardware integer DP4A (`sudot4` on RDNA 3/3.5/4, `sdot4` on RDNA 2, portable OpenCL 1.2 on GCN/NVIDIA/Intel); Apple Metal v3.5 executes native FP16 `fma()` + `150 MiB` 1P+Q4 MTP (plus `0.00 MiB` Zero-RAM N-Gram fallback).
- **High MTP Speculative Acceptance (100% Lossless Greedy Verification):** Direct-BF16 `A-v3` reaches `3.58–3.59 tok/step` on Mac Metal & Android (`γ = 3`) and up to `4.43–5.00 tok/step` on Windows Radeon 890M (`γ = 4`), verified **100% verbatim-identical (`B=1 == 150 MiB MTP`)** on 64-token parity checks across every GPU backend.
- **Unified Offline Desktop Chat Web UI (`engine/fuxmul_chat.py`) & 241 KiB Android APK (`FuxMulChat.apk`):** Shared dark-mode chat experience with live SSE streaming, `Stop`, Markdown + Code Copy, Thinking Mode with graceful `<channel|>` auto-close & auto-collapse, seamless in-bubble **`Continue ▸`**, localhost token + CSP + `X-Frame-Options` hardening on desktop, `8,192`-token context on Android, and an opt-in zero-reload **`Cat-Neuro Focus`** toggle on Android.
- **Turnkey Standalone Execution & Hardened 20-Prompt Cross-Device Suite:** Prebuilt standalone native binaries for macOS, Windows, and Android plus full build scripts and a 20-prompt executable regression suite (Python unit tests with restricted builtins + timeout, multi-step math, strict JSON schema, logical reasoning with anti-flip-flop guards, and four 1.8K-token needle prompts across the 1,024-token Sliding-Window Attention [SWA] boundary) plus 17 adversarial validator self-tests.

### Measurement and Parity Notes

- **Apple Silicon Metal (`M1 Pro 32 GB`, `A-v3`, Metal v3.5):** Running `python3 engine/fuxmul_mac.py --verify` checks exact Full-262K vs `Cascade-32` vs micro-batch parity, 3-run determinism (`min_cos >= 0.9999`), **16-token exact Full-262K vs `Cascade-32` verbatim parity**, **64-token `B=1` (`40.07 tok/s`) vs `150 MiB` MTP `γ=3` (`83.81 tok/s`) verbatim match (`exact=True`)**, and all 20 hardened prompts (`20/20`, `1.8K` prefill `6.75 s`).
- **Windows OpenCL (`ABI v3`, Radeon 890M `gfx1150` `sudot4`):** Verified `BM=32 Tiled Prefill == B=1` (`cos = 1.0000000` / `0.9999999`), `64-tok B=1 vs 150.5 MiB MTP exact=True`, `20/20` on `A-v3` (`65.66` peak), `20/20` on `A-v4.1` (`63.82` peak), `20/20` on `B-v4` (`mt512`, `58.14` peak), and `5/5 PASS` across `4K–128K` with zero WDDM TDRs.
- **Android Adreno 740 (`Tab S9`, 12 GB) & ARM Mali-G78 (`S21 Ultra`, 16 GB):** All 30 transformer layers (`~0.82 GiB` tile-64 Spine + `5.99 GiB` across all `3,840` experts in 8 OpenCL slabs + `308.1 MiB` compact `8K` KV cache + `150.5 MiB` 1P+Q4 MTP drafter + `6 KiB` Split Cody-Waite RoPE) stay **GPU-resident** with zero host fences during decode `verify_batch`; the `704.5 MiB` Q8 embedding / LM head (`tok_q8.bin`) is CPU-`mmap`'d across performance NEON cores. S21 Ultra (`cl_khr_subgroups`, portable OpenCL 1.2, `Min MemAvailable = 2,229 MiB`) matches Tab S9's `20/20` hardened score (`3.59 tok/step` on both devices!).
- **Apple Silicon NEON (`--backend neon`):** Default progressive LM-head cascade prioritizes Latin/ASCII/code/math/punctuation (`use_lm_head_cascade=False` in Python API enables full 262K multilingual vocab).
- **Cross-Device Floating-Point Order:** Because Metal FP16 FMA and OpenCL DP4A/FP32 accumulate in different reduction orders, long greedy generations can differ slightly in length or phrasing across backends.

---

## Architecture Inside the Pack

1. **Asymmetric Bitplane Budget (`A-v3`, Direct-BF16):**
   - **Attention & Shared-FFN Spine (`2P Syzygy-4x4`, `~4.25 bpw`):** 16 uniform signed quantization levels per block of 64 weights (`FWHT-64` orthogonalized, 1 shared FP16 scale/64), compiled directly from BF16 with absorbable Cauchy-Schwarz SmoothQuant (`α = 0.5`) and diagonal Hessian Lloyd refinement (`28.08 dB` on middle-layer `blk.15` vs `23.85 dB` uncalibrated direct-BF16 `Syzygy-4x4` and `20.02 dB` `Q4_0`-derived `Syzygy-4x4`).
   - **Routed MoE Experts (`3,840 × 1P Syzygy-4`, `~2.25 bpw`):** Encodes all 128 experts across all 30 layers in `5.99 GiB` with shared `pre_ffw_norm_2` SmoothQuant, per-expert GeGLU intermediate gauge equilibration (`λ_{e,j}`), Rademacher/LPT block balancing, regularized `11×11` block-scale LSQ (`7.83 → 10.53 dB` on unseen tokens), and layerwise closed-form per-channel Wiener norm calibration (`ffn_down_exps.scale`, `post_ffw_norm_1`, `post_ffw_norm_2`, `post_ffw_norm`) — boosting final-layer (`L29`) trajectory cosine against BF16 from **`0.7656` (`A-v2`) → `0.9488` (`A-v3`)** (`4.58×` smaller `1 - cos` directional drift).
   - **Embeddings & LM Head (`Q8`):** Row-wise symmetric INT8 + FP16 scale (`704.5 MiB`) directly from BF16, paired with a **`Cascade-32`** sign-sketch prefilter (`n_top_blocks = 32`, verified exact against full-262K Top-1 argmax; exact full-262K evaluation remains available in the Python engine API via `head_mode=1`).
2. **All-GPU `150.5 MiB` Shared-Sign `1P-Syzygy + Q4_g32` 4-Layer MTP Drafter (`mtp_gemma4_26b_flat.bin`):**
   - Repacked from Google's `gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant` into a single `434.0 MiB` on-disk flat Q8 binary. At engine init, Metal, Windows OpenCL `ABI v3`, and Android OpenCL v4 pack the 4 transformer layers into `Q4_g32` (`76.5 MiB`) and the 262K MTP head into a Shared-Sign `1P-Syzygy` table (`32.5 MiB`, reusing the `32 MiB` Cascade-1 sign sketch and dropping the `256 MiB` INT8 head!), shrinking GPU VRAM to **`150.5 MiB`** (`-284 MiB` / `2.88×` smaller) with **100% lossless greedy verification**.
3. **Native FP16 Ring-SWA + `k_eq_v` Global KV + Zero-Table Cody-Waite RoPE:**
   - Stores only the active `1,024`-token sliding window in a fixed FP16 ring buffer across the 25 SWA layers (`~228 MiB`) and exploits Gemma 4's native `k_eq_v` identity on the 5 Global layers (`10 KiB/tok` FP16 total, single buffer instead of separate K+V).
   - Replaces `384–768 MiB` of precomputed RoPE `cos`/`sin` tables with `3–6 KiB` of exact 48-bit (`TwoProd`) / 12-bit Split Cody-Waite inverse frequencies computed on-the-fly.
4. **Universal Android OpenCL v4 Execution Design (Adreno 740+ & ARM Mali-G78+):**
   - One-time on-device tile-64 transposition (`fuxmul_repack_t64` or in-app optimizer) aligns 64-row tiles for coalesced GPU loads and extracts standalone `tok_q8.bin` so the 7.53 GiB source `.astca` can be deleted (`~8.0 GiB` final device footprint).
   - Zero-LUT Uniform Broadcast FP32 eliminates ARM Valhall L1 bank conflicts, in-GPU router bucketing partitions active experts by batch multiplicity (`c1`, `c2`, `cN`) with zero host readbacks during decode, and `GQA-8` Global SDPA processes 8 query heads per shared KV load.
   - Dynamically detects Qualcomm `cl_qcom_reqd_sub_group_size` (`64`-wide subgroups on Adreno, verified fail-closed) and falls back automatically to portable `cl_khr_subgroups` + `__local` reductions on ARM Mali-G78 and other OpenCL GPUs.

### Direct-BF16 Calibration Progression (`512` Disjoint Chat-Templated Tokens)

Compared to our earlier archived `Q4_0`-derived pack (`A-v2`, retained in `benchmarks/` for reference), compiling directly from BF16 with the zero-extra-byte calibration stack cuts mean tokenwise `KL(BF16 || *)` by **`29.4%`** at the exact same `7.528 GiB` (`8,083,193,856 B`) footprint:

| Pack | Size | Mean `KL(BF16 \|\| *)` (nats) | Top-1 Match vs. BF16 | Hardened 20-Prompt Suite |
| :--- | :---: | :---: | :---: | :---: |
| `A-v2` (archived, from `Q4_0`) | `7.53 GiB` | `1.84508` | `57.62%` | `18/20` (Mac Metal, 384 tok) |
| **`A-v3` (Direct BF16 + Calibration Stack)** | **`7.53 GiB`** | **`1.30215` (`-29.4%` vs `A-v2`)** | **`67.38%` (`+9.76 pp`)** | **`20/20 (100.0%)` (Mac, Windows & Android)** |

---

## Repository Contents and Checksums

| Path | Size | Description | License |
| :--- | ---: | :--- | :--- |
| `gemma4_26b_a4b_fuxmul_a_v3.astca` | 7.53 GiB | Unified Direct-BF16 `A-v3` Gemma-4-26B-A4B-IT bitplane + Q8 pack | Apache 2.0 |
| `mtp_gemma4_26b_flat.bin` | 434 MiB | Unified 4-layer Gemma 4 MTP Q8 drafter on disk (packs to `150.5 MiB` in GPU VRAM) | Apache 2.0 |
| `a_v3_manifest.bin` | 44 MiB | Binary `ASTMAN01` offset manifest for Android repacker & runtime | Apache 2.0 |
| `gemma4_tokenizer.json` | 31 MiB | Official Google Gemma 4 `tokenizers` JSON (24 added special tokens) | Apache 2.0 |
| `params.json` | 1 KiB | Machine-readable FuxMul `A-v3` pack & architecture metadata | Apache 2.0 |
| `SHA256SUMS.txt` | 1 KiB | Complete SHA-256 checksums for all weight files & prebuilt native binaries | Apache 2.0 |
| `benchmarks/` | 876 KiB | "Trust me bro" benchmark runners & raw JSON logs (`GSM8K`, `ARC-C`, `HumanEval`, `MMLU`, `HellaSwag`, `KLD`, `4K–128K`, 20-prompt cross-device suites) | Apache 2.0 |
| `assets/` | 676 KiB | Cropped on-device `A-v3` Android app screenshots (`Tab S9` & `S21 Ultra`) | Apache 2.0 |
| `engine/fuxmul_chat.py` + `fuxmul_chat_ui.html` | 68 KiB | Unified offline browser Chat Web UI for macOS & Windows (SSE streaming, Thinking auto-close, `Continue ▸`) | AGPL-3.0-or-later / Commercial |
| `engine/fuxmul_mac.py` | 56 KiB | Apple Silicon Metal v3.5 & NEON CLI + cross-OS JSONL scorer | AGPL-3.0-or-later / Commercial |
| `engine/fuxmul_win.py` | 106 KiB | Windows OpenCL `ABI v3` GPU, AVX-512 & Universal AVX2 CLI (`--backend auto`, `--ui`, `--verify`) | AGPL-3.0-or-later / Commercial |
| `engine/fuxmul_format.py` + `fuxmul_tokenizer.py` | 24 KiB | Shared `.astca` binary reader and Gemma 4 chat/tokenizer helpers (`engine/LICENSE`, `COMMERCIAL-LICENSE.md`, `NOTICE`) | AGPL-3.0-or-later / Commercial |
| `engine/mac_metal/` | 488 KiB | Apple Metal v3.5 ObjC++ host, MSL shader (`150 MiB` MTP, Native FP16 KV, RoPE-free, N-Gram), prebuilt `.dylib`, build script | AGPL-3.0-or-later / Commercial |
| `engine/mac_neon/` | 204 KiB | ARM64 NEON LUT4 C library, runtime, `ExpertBlob` repacker, ad-hoc signed `.dylib` | AGPL-3.0-or-later / Commercial |
| `engine/windows/` | 1.7 MiB | Windows OpenCL `ABI v3` GPU (`150.5 MiB` MTP, `4K–128K`, `tok_mode=1`, `enc=1..6`) + AVX-512 + Universal AVX2 sources, build scripts, static zero-dep DLLs | AGPL-3.0-or-later / Commercial |
| `engine/android_app/` | 1.0 MiB | Offline Android Chat App v4 (self-signed `241 KiB` `FuxMulChat.apk`, `8K` context, pure-C BPE, JNI server, Java/WebView source, NDK/SDK build scripts) | AGPL-3.0-or-later / Commercial |
| `engine/android_adreno/` | 496 KiB | Universal Adreno + Mali-G78 OpenCL v4 CLI host, Zero-LUT + `GQA-8` kernels, atomic tile-64 repacker, `build_manifest.py`, prebuilt ARM64 ELFs | AGPL-3.0-or-later / Commercial |

### Verify Checksums (`SHA256SUMS.txt`)

Every weight pack, manifest, tokenizer `.json`, and prebuilt native binary (`.astca`, `.bin`, `.dylib`, `.dll`, `.so`, `.apk`, and Android ELFs) is covered in [`SHA256SUMS.txt`](SHA256SUMS.txt) — or you can delete all prebuilt binaries and rebuild every target cleanly from the included source scripts:

```bash
# macOS / Linux (or use `sha256sum -c SHA256SUMS.txt` on minimal Linux installs)
shasum -a 256 -c SHA256SUMS.txt
```

```powershell
# Windows PowerShell
Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '\s+',2; "$((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -eq $h)  $f" }
```

---

## Current Limitations

- **Text-Only (No Vision Tower):** The Gemma 4 multimodal vision encoder (`mmproj`) is omitted from this `7.53 GiB` text-generation pack.
- **Greedy Decoding & English-Only Evaluation:** All engines currently run deterministic greedy argmax (`temp = 0`); sampling controls (`temperature`, `top-p`, `repeat-penalty`), an OpenAI-compatible `/v1/chat/completions` endpoint, and non-English / multilingual "trust me bro" benchmarks are not yet included.
- **Long-Prompt Prefill Latency on CPU & Mobile:** While desktop GPU 1.8K prefill now completes in **`6.75 s`** (M1 Pro Metal) and **`13.55 s`** (Radeon 890M OpenCL on `A-v3`; `10.75 s` on sibling `6.40 GiB` `A-v4.1`), 1.8K-token prompt prefill still takes `88.7 s` on Zen 5 CPU, `116.2 s` on Adreno 740, and `160.8 s` on Mali-G78.
- **Context Defaults:** CLI defaults stay at `2,560` tokens for fast startup, scaling via `--max-seq-len` up to **`131,072` (`128K`)** on Mac Metal & Windows OpenCL GPU (`1.47 GiB` KV) and **`8,192` tokens** in `FuxMulChat.apk` (`16,384` verified on 12 GB Tab S9 via CLI). On 16 GB low-end Windows APUs (`Vega 8`), practical context is bounded by the OS's ~8 GiB WDDM shared-memory cap (`4K` verified).
- **Platform & Compiler Scope:** Turnkey prebuilt engines cover macOS (Apple Silicon), Windows x86-64, and Android ARM64 (native Linux builds are not shipped yet). The inference engines (`engine/**`) are open-source (`AGPL-3.0-or-later`); the offline BF16 → `.astca` compiler is not included in this repository.

---

## Acknowledgments and Credits

- **Google DeepMind** — for releasing `Gemma-4-26B-A4B-IT` and the 4-layer `Gemma-4-26B-A4B-IT-QAT-Q4_0-Unquantized-Assistant` under Apache 2.0. *(Note to the Google DeepMind / Gemma & LiteRT teams: royalty-free Apache 2.0 / CLA licensing of `engine/**` is available on request — see [`engine/COMMERCIAL-LICENSE.md`](engine/COMMERCIAL-LICENSE.md).)*
- **Google Gemini** — special thanks to Google Gemini as my AI engineering assistant throughout architecture exploration, debugging, and live hardware verification.
- **[Elephant-Goldfish Model (EGM)](https://github.com/google/elephant-goldfish-model) Team ([`egm.dev`](https://egm.dev))** — huge thanks to the EGM team for building the open-source multi-persona Goldfish review framework that helped me vibe-code the Fux out of this project — ruthlessly stress-testing the Metal, NEON, Adreno/Mali OpenCL kernels, pure-C BPE tokenizer, BF16 compiler, and Android chat app before release.
- **McSlyver** — creator and maintainer of the FuxMul quantization format, inference engine, and on-device ports.
