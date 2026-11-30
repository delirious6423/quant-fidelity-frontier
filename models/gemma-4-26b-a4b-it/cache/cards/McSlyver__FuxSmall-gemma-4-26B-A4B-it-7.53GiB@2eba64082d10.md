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

# FuxSmall & FuxFast — Gemma-4-26B-A4B-IT (7.53 GiB) <img src="assets/icon_macos.svg" width="26" height="26" alt="macOS" /> <img src="assets/icon_windows.svg" width="26" height="26" alt="Windows" /> <img src="assets/icon_android.svg" width="26" height="26" alt="Android" />

<p>
  <img src="https://img.shields.io/badge/Pack-7.53_GiB_(6.25x_vs_BF16)-00b894?style=flat-square" alt="Pack: 7.53 GiB (6.25x vs BF16)" />
  <img src="https://img.shields.io/badge/GSM8K-91.51%25-2563eb?style=flat-square" alt="GSM8K: 91.51%" />
  <img src="https://img.shields.io/badge/Mac_M1_Pro-129.3_tok%2Fs_peak-7c3aed?style=flat-square" alt="Mac M1 Pro: 129.3 tok/s peak" />
  <img src="https://img.shields.io/badge/Win_890M_GPU-85.6_tok%2Fs_peak-7c3aed?style=flat-square" alt="Windows 890M GPU: 85.6 tok/s peak" />
  <img src="https://img.shields.io/badge/Android_v5.1-20.5--23.3_tok%2Fs-ea580c?style=flat-square" alt="Android v5.1: 20.5-23.3 tok/s" />
</p>

**Not just FuxSmall — FuxFast too. Yes, you can actually run a 26B model offline on your phone or tablet — Gemma 4 is underrated, and multiplication is overrated.** Run Google's `Gemma-4-26B-A4B-IT` MoE **100% offline on Apple Silicon Mac, Windows PC, and Android** in a **7.53 GiB** pack compiled directly from official Google BF16 weights — **zero PyTorch or `llama.cpp` required**.

Ships with a standalone **Desktop Chat Web UI**, a **253 KiB Android Chat App** ([Download `FuxMulChat.apk`](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/resolve/main/engine/android_app/FuxMulChat.apk)), **`150.5 MiB` GPU speculative decoding**, and **`128K` context in `1.47 GiB` KV cache**. *(Drop-in bandwidth engine update: **100% compatible with existing `.astca` weights** — if you already downloaded the model, you only need the updated `engine/` files or `FuxMulChat.apk`!)*

---

## Choose Your FuxSmall Tier

| Tier | Size | Best For | Platforms | Peak Speed (M1 Pro / Win 890M) |
| :--- | :---: | :--- | :---: | :---: |
| **[`6.40 GiB` (`A-v4.1`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB)** | `6.40 GiB` | 8 GB discrete GPU / tight 16 GB Mac | macOS · Windows | `106.7 / 84.8 tok/s` |
| **[`7.53 GiB` (`A-v3`) — this repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)** | `7.53 GiB` | Balanced flagship + CPU + Android | macOS · Windows · Android | `129.3 / 85.6 tok/s` |
| **[`9.10 GiB` (`B-v4`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB)** | `9.10 GiB` | Highest quality (near-`Q4_0`) | macOS · Windows | `118.2 / 79.2 tok/s` |

*All three tiers share the same macOS/Windows `ABI v3` engine — if you already downloaded one repo, you only need the other `.astca` file + `--model`.*

---

## Live On-Device Android Chat

<table>
  <tr>
    <td align="center" width="54%">
      <img src="assets/demo_tabs9_adreno740.png" alt="FuxMul Chat v5.1 on Samsung Galaxy Tab S9 (Adreno 740)" width="420" /><br/>
      <sub><b>Galaxy Tab S9 (12 GB, Adreno 740)</b> — <b>14.5–16.0 tok/s</b> live v5.1 APK · <b>20.5–23.3 tok/s</b> v5.1 CLI · 8K context</sub>
    </td>
    <td align="center" width="46%">
      <img src="assets/demo_s21ultra_mali_g78.png" alt="FuxMul Chat on Samsung Galaxy S21 Ultra (Mali-G78)" width="350" /><br/>
      <sub><b>2021 Galaxy S21 Ultra (16 GB, Mali-G78)</b> — <b>15.4–17.6 tok/s</b> v5.1 CLI (<b>2.5 GiB</b> free RAM) · earlier v3 APK UI screenshot shown</sub>
    </td>
  </tr>
</table>

---

## Quick Start

- **macOS:** Apple Silicon (`M1–M4`, ARM64 only), **16+ GB RAM** for Metal GPU (`8 GB` Macs supported via CPU `--backend neon`).
- **Windows:** Windows 10/11 x86-64, **16+ GB RAM**. Zero CUDA/ROCm/Vulkan setup — auto-selects OpenCL GPU, AVX-512, or AVX2 CPU.
- **Android:** Android 12+ ARM64, **12+ GB RAM**, vendor `libOpenCL.so`, **16.5 GiB free storage** during one-time ~20 s GPU setup (reclaims to **8.0 GiB**).

### macOS (`bash` / `zsh`, ~8.0 GiB download)

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB --local-dir ./gemma4-fuxmul
cd ./gemma4-fuxmul

python3 engine/fuxmul_chat.py                 # Local Chat Web UI (http://127.0.0.1:8765)
python3 engine/fuxmul_mac.py --chat           # Terminal chat (--thinking, --no-mtp, --max-seq-len up to 131072)
python3 engine/fuxmul_mac.py --quick-verify   # Fast parity + 4-prompt unit-test check
```

### Windows (`PowerShell`, ~8.0 GiB download)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB --local-dir .\gemma4-fuxmul
cd .\gemma4-fuxmul

python engine\fuxmul_chat.py                  # Local Chat Web UI (auto: GPU -> AVX-512 -> AVX2)
python engine\fuxmul_win.py --chat            # Terminal chat (--backend auto|gpu|avx512|avx2)
python engine\fuxmul_win.py --quick-verify    # Fast parity + 4-prompt unit-test check
```

### Android (`FuxMulChat.apk`)

1. **Fastest (USB / ADB):** `cd ./gemma4-fuxmul && bash engine/android_app/install_android_app.sh`
2. **Manual Sideload:** Install [`FuxMulChat.apk`](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB/resolve/main/engine/android_app/FuxMulChat.apk), copy `gemma4_26b_a4b_fuxmul_a_v3.astca`, `a_v3_manifest.bin`, `mtp_gemma4_26b_flat.bin`, and `gemma4_tokenizer.json` to `Download/gemma4-fuxmul/`, tap **Allow Downloads Access** → **Optimize for GPU (~20 s)** → **Load 26B Model**.

<details>
<summary><b>More Run Options (8 GB Mac NEON, Android CLI, Gatekeeper / Rebuild from Source, Checksums)</b></summary>

**8 GB Apple Silicon Mac (NEON CPU / `ExpertBlob`):**
```bash
python3 engine/fuxmul_mac.py --backend neon --prompt "What is 2 + 2?"

# Optional 4K-aligned repack for low-RAM streaming (~7.53 GiB temp disk):
python3 engine/mac_neon/repack_expertblob.py gemma4_26b_a4b_fuxmul_a_v3.astca gemma4_26b_a4b_fuxmul_a_v3_blob.astca
python3 engine/fuxmul_mac.py --backend neon --model gemma4_26b_a4b_fuxmul_a_v3_blob.astca --chat
```

**Android CLI Harness (USB / ADB):**
```bash
bash engine/android_adreno/run_android.sh smoke   # Deploy, repack & verify parity
bash engine/android_adreno/run_android.sh full    # Full 20-prompt suite (~10-15 min)
python3 engine/fuxmul_mac.py --score-jsonl benchmarks/android_20p_out.jsonl
```

**Gatekeeper & Rebuild from Source:**
```bash
# macOS (clear quarantine or rebuild with Xcode CLT)
xattr -d com.apple.quarantine engine/mac_*/*.dylib
bash engine/mac_metal/build_mac_metal.sh
bash engine/mac_neon/build_mac_neon.sh

# Android APK / CLI (Android NDK r25+ & SDK API 35)
bash engine/android_app/build_jni.sh && bash engine/android_app/build_apk.sh
bash engine/android_adreno/build_android.sh
```
```powershell
# Windows (MinGW-w64 GCC; avx2 also supports MSVC)
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_gpu.ps1
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_avx512.ps1
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_avx2.ps1
```

**Verify SHA-256 Checksums ([`SHA256SUMS.txt`](SHA256SUMS.txt)):**
```bash
shasum -a 256 -c SHA256SUMS.txt
```
```powershell
Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '\s+',2; "$((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -eq $h)  $f" }
```

</details>

---

## "Trust Me Bro" Benchmarks

All scores are greedy (`temp = 0`, no thinking mode) with full raw JSON logs in `benchmarks/`:

- **5-Task `A-v3` (`7.53 GiB`, `84.16%` mean across `4,795` problems):** **GSM8K `91.51%`** (`1,207/1,319`, [`JSON`](benchmarks/public_gsm8k_a_v3_report.json)) · **ARC-Challenge `92.24%`** (`1,081/1,172`, [`JSON`](benchmarks/public_arc_challenge_1172_a_v3_report.json)) · **HumanEval `83.54%`** (`137/164`, [`JSON`](benchmarks/public_humaneval_164_a_v3_report.json)) · **5-Shot MMLU `73.51%`** (`838/1,140`, [`JSON`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json)) · **HellaSwag `80.00%`** (`800/1,000`, [`JSON`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json)).

### Same-Harness Tier Comparison

| Model | Size | Asst `KL` vs BF16 | 5-Shot MMLU (`1,140` Q) | 0-Shot HellaSwag (`1,000` Q) | Logs |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FuxMul A-v4.1`** *(sibling)* | `6.40 GiB` | `0.36129` | `67.37%` (`768/1140`) | `75.20%` (`752/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul A-v3` (this repo)** | **`7.53 GiB`** | **`0.23877`** | **`73.51%` (`838/1140`)** | **`80.00%` (`800/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul B-v4`** *(sibling)* | `9.10 GiB` | `0.15483` | `77.11%` (`879/1140`) | `82.50%` (`825/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| `Google Official Q4_0` *(reference)* | `13.61 GiB` | `0.04273` | `79.12%` (`902/1140`) | `83.40%` (`834/1000`) | [`Q4_0`](benchmarks/gemma4_26b_gguf_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |

### Cross-Platform FuxFast Speed (`A-v3`, `7.53 GiB`)

| Device & Backend | 20p Suite | Decode Mean / Peak | 1.8K Needle (Prefill) | Logs |
| :--- | :---: | :---: | :---: | :--- |
| **MacBook Pro M1 Pro** (Metal `ABI v3` + `150.5 MiB` MTP `γ=3`) | **20/20** | **114.47 / 129.25 tok/s** *(B=1: 72.75)* | **98.69 tok/s** (`5.89 s`) | [`JSON`](benchmarks/mac_metal_v4_26b_a_v3_g3_20p_report.json) |
| **Windows Radeon 890M iGPU** (OpenCL `ABI v3` `sudot4` + MTP `γ=4`) | **20/20** | **73.17 / 85.55 tok/s** *(B=1: 34.04)* | **53.53 tok/s** (`10.75 s`) | [`JSON`](benchmarks/win_opencl_v31_890m_av3_verify20.json) |
| **Windows Ryzen AI 9 HX 470** (12C AVX-512 CPU, `γ=0`) | **20/20** | **24.96 / 25.59 tok/s** | **17.81 tok/s** (`88.7 s`) | [`JSON`](benchmarks/win_zen5_avx512_26b_a_v3_20p_report.json) |
| **Galaxy Tab S9** (12 GB, Adreno 740, v5.1 CLI `γ=3`) | **20/20** | **20.49 / 23.27 tok/s** *(B=1: 16.98)* | **13.29 tok/s** (`76.20 s`) | [`JSON`](benchmarks/tabs9_adreno740_v5_26b_a_v3_20p_report.json) |
| **2021 Galaxy S21 Ultra** (16 GB, Mali-G78, v5.1 CLI `γ=3`) | **20/20** | **15.42 / 17.55 tok/s** *(B=1: 10.65)* | **10.81 tok/s** (`86.03 s`) | [`JSON`](benchmarks/s21ultra_mali_g78_v5_26b_a_v3_20p_report.json) |
| **2018 Ryzen 3 PRO 2200G** (16 GB DDR4, AVX2 CPU / Vega 8) | **16/16** | **5.73 / 6.01 tok/s** | **6.07 tok/s** (`4K` Vega 8 `PASS`) | [`CPU`](benchmarks/win_ryzen2200g_avx2_26b_a_v3_report.json) · [`GPU`](benchmarks/win_vega8_gpu_v2_longctx_report.json) |

<details>
<summary><b>Verified 4K–128K Long Context (1.47 GiB KV at 128K — 40.7x Smaller)</b></summary>

Verified on Windows 11 Radeon 890M (`FuxMul B-v3`, `MTP=ON`, [`win_opencl_v2_radeon890m_longctx.json`](benchmarks/win_opencl_v2_radeon890m_longctx.json)):

| Context | Haystack Tokens | Compact FP16 KV | Prefill | MTP Decode | WorkingSet | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4,096`** | `3,835` | `268.12 MiB` | `164.38 tok/s` (`23.3 s`) | `40.70 tok/s` | `10.84 GiB` | **PASS** |
| **`16,384`** | `16,100` | `388.12 MiB` | `135.54 tok/s` (`118.8 s`) | `27.12 tok/s` | `10.91 GiB` | **PASS** |
| **`32,768`** | `32,490` | `548.12 MiB` | `108.23 tok/s` (`300.2 s`) | `18.51 tok/s` | `11.14 GiB` | **PASS** |
| **`65,536`** | `65,270` | `868.12 MiB` | `77.98 tok/s` (`837.0 s`) | `10.38 tok/s` | `11.45 GiB` | **PASS** |
| **`131,072`** | `15,990` + `pos=130,540` | **`1.47 GiB`** (`40.7×` smaller) | `136.70 tok/s` (`117.0 s`) | `27.71 tok/s` | `12.08 GiB` | **PASS** |

*Android 12 GB (`Tab S9` CLI) also verified `8K` (`13.64 tok/s` pf, `3.98 tok/s` dec) and `16K` (`12.20 tok/s` pf, `3.39 tok/s` dec, `899 MiB` free RAM) needle recall.*

</details>

---

## Technical Details & Limitations

<details>
<summary><b>How FuxMul Works & Repository Layout</b></summary>

- **Weight Layout (`A-v3`, `7.53 GiB` vs `~47.05 GiB` text-only BF16):** 4-bit 2-plane `Syzygy-4x4` (`FWHT-64`) on the attention/shared-FFN Spine, 2-bit 1-plane `Syzygy-4` across all `3,840` MoE experts (`5.99 GiB`), and `Q8` embeddings (`704.5 MiB`) with `Cascade-32` shortlist.
- **Speculative Decoding (`150.5 MiB` GPU VRAM):** Repacked 4-layer Google Gemma 4 MTP assistant (`434 MiB` on disk → `150.5 MiB` `1P+Q4` on GPU) with lossless `B=1 == MTP` greedy verification (`+` zero-RAM N-Gram option via `--no-mtp` on Mac CLI).
- **Compact KV + RoPE:** Fixed `228 MiB` FP16 Ring-SWA (`1,024`-tok window) + single-buffer `k_eq_v` FP16 Global KV (`10 KiB/tok`) + `3–6 KiB` on-the-fly Cody-Waite RoPE.
- **Files:** Root `gemma4_26b_a4b_fuxmul_a_v3.astca` (`7.53 GiB`), `mtp_gemma4_26b_flat.bin` (`434 MiB`), `a_v3_manifest.bin` (`44 MiB`), `gemma4_tokenizer.json` (`31 MiB`), `params.json`, `SHA256SUMS.txt`, `benchmarks/`, `assets/` (Android screenshots + platform icons), and `engine/` (Web UI, CLIs, Metal `ABI v3` w/ T-MAC LDS LUTs & `Q4_2P` Spine, NEON, Windows OpenCL `ABI v3` `sudot4`/AVX-512/AVX2, Android v5.1 OpenCL `SDOT4` APK & CLI).

</details>

- **Text-only:** The Gemma 4 vision encoder (`mmproj`) is not included.
- **Greedy decoding:** Engines currently use deterministic greedy argmax (`temp = 0`); sampling controls and an OpenAI-compatible HTTP API are not yet included.
- **Platforms & compiler:** Prebuilt engines cover Apple Silicon macOS, Windows x86-64, and Android ARM64 (no native Linux prebuilts yet). The offline BF16 → `.astca` compiler is not included.

---

## Licensing

| Scope | Files | License |
| :--- | :--- | :--- |
| **Weights, Tokenizer, Benchmarks, Checksums & Assets** | Root `*.astca`, `*.bin`, `gemma4_tokenizer.json`, `params.json`, `SHA256SUMS.txt`, `benchmarks/**`, `assets/**` | **Apache 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) |
| **Inference Engine, UI, CLIs & Android App** | Everything under `engine/**` | **GNU AGPL-3.0-or-later** **OR** **Commercial** ([`LICENSING.md`](LICENSING.md), [`engine/LICENSE`](engine/LICENSE), [`engine/COMMERCIAL-LICENSE.md`](engine/COMMERCIAL-LICENSE.md)) |

---

## Credits

- **Google DeepMind** — for releasing `Gemma-4-26B-A4B-IT` and the 4-layer MTP assistant under Apache 2.0 *(royalty-free Apache 2.0 / CLA licensing of `engine/**` available on request for the Google DeepMind / Gemma & LiteRT teams)*.
- **Google Gemini** — AI engineering assistant throughout architecture exploration, debugging, and live hardware verification.
- **[Elephant-Goldfish Model (EGM)](https://github.com/google/elephant-goldfish-model) Team ([`egm.dev`](https://egm.dev))** — for the open-source multi-persona Goldfish review framework that helped vibe-code and stress-test the Metal, OpenCL, BF16 compiler, and Android pipelines before release.
- **McSlyver** — creator and maintainer of FuxMul.
