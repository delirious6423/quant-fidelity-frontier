---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: McSlyver
license: other
license_name: apache-2.0-weights-agpl-3.0-engine
license_link: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB/blob/main/LICENSING.md
language:
  - en
pipeline_tag: text-generation
tags:
  - 6.40GiB
  - 8gb-gpu
  - fuxsmall
  - fuxfast
  - ternary
  - gemma4
  - gemma-4
  - moe
  - fuxmul
  - quantization
  - conversational
  - bitplane
  - apple-silicon
  - metal
  - windows
  - amd
  - opencl
  - speculative-decoding
  - mtp
  - long-context
model-index:
  - name: FuxSmall-Gemma-4-26B-A4B-IT-6.40GiB
    results:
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
            value: 67.37
            name: Accuracy (%) — 5-shot, greedy, no-think (1140 Q)
        source:
          name: 'FuxMul A-v4.1 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 768/1140)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: Rowan/hellaswag (first 1,000 validation items)
          type: Rowan/hellaswag
          split: validation
        metrics:
          - type: accuracy
            value: 75.2
            name: Accuracy (%) — 0-shot, greedy, no-think (1000 Q)
        source:
          name: 'FuxMul A-v4.1 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 752/1000)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
---

# FuxSmall & FuxFast — Gemma-4-26B-A4B-IT (6.40 GiB) <img src="assets/icon_macos.svg" width="26" height="26" alt="macOS" /> <img src="assets/icon_windows.svg" width="26" height="26" alt="Windows" />

<p>
  <img src="https://img.shields.io/badge/Pack-6.40_GiB_(7.36x_vs_BF16)-00b894?style=flat-square" alt="Pack: 6.40 GiB (7.36x vs BF16)" />
  <img src="https://img.shields.io/badge/Target-8_GB_GPU_%2F_16_GB_Mac-0ea5e9?style=flat-square" alt="Target: 8 GB GPU / 16 GB Mac" />
  <img src="https://img.shields.io/badge/Mac_M1_Pro-106.7_tok%2Fs_peak-7c3aed?style=flat-square" alt="Mac M1 Pro: 106.7 tok/s peak" />
  <img src="https://img.shields.io/badge/Win_890M_GPU-84.8_tok%2Fs_peak-7c3aed?style=flat-square" alt="Windows 890M GPU: 84.8 tok/s peak" />
  <img src="https://img.shields.io/badge/20p_Suite-20%2F20_(100%25)-16a34a?style=flat-square" alt="20-Prompt Suite: 20/20 (100%)" />
</p>

**Not just FuxSmall — FuxFast too. Gemma 4 is underrated, and multiplication is overrated.** Ultra-compact **6.40 GiB** (`A-v4.1`) edition of Google's 26B `Gemma-4-26B-A4B-IT` MoE model for **8 GB discrete GPUs & 16 GB Macs** — compiled directly from official Google BF16 weights with **zero binary layers** and **zero PyTorch or `llama.cpp` required** *(yes, you can run it offline on your phone or tablet too — see our [`7.53 GiB` Android-ready repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB))*.

Ships with a standalone **Desktop Chat Web UI**, **Apple Silicon Metal `ABI v3`** & **Windows OpenCL `ABI v3`** engines, **`150.5 MiB` GPU speculative decoding**, and **`128K` context in `1.47 GiB` KV cache**. *(Drop-in bandwidth engine update: **100% compatible with existing `.astca` weights** — no model re-download required!)*

---

## Choose Your FuxSmall Tier

| Tier | Size | Best For | Platforms | Peak Speed (M1 Pro / Win 890M) |
| :--- | :---: | :--- | :---: | :---: |
| **[`6.40 GiB` (`A-v4.1`) — this repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB)** | `6.40 GiB` | 8 GB discrete GPU / tight 16 GB Mac | macOS · Windows | `106.7 / 84.8 tok/s` |
| **[`7.53 GiB` (`A-v3`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)** | `7.53 GiB` | Balanced flagship + CPU + Android | macOS · Windows · Android | `129.3 / 85.6 tok/s` |
| **[`9.10 GiB` (`B-v4`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB)** | `9.10 GiB` | Highest quality (near-`Q4_0`) | macOS · Windows | `118.2 / 79.2 tok/s` |

*Already downloaded `7.53 GiB` or `9.10 GiB`? With `ABI v3` you only need `gemma4_26b_a4b_fuxmul_a_v4_1.astca` + `--model`.*

---

## Quick Start

- **macOS:** Apple Silicon (`M1–M4`, ARM64 only), **16+ GB RAM** recommended (pass `--no-mtp` on `engine/fuxmul_mac.py` for `0 MiB` N-Gram speculative mode on tight 16 GB Macs).
- **Windows:** Windows 10/11 x86-64 with an **OpenCL 1.2+ GPU** (**8 GB+ VRAM** or **16 GB+ UMA**; zero CUDA/ROCm/Vulkan setup).
- **CPU-only / Android:** Use our **[`7.53 GiB` (`A-v3`) repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)**.

### macOS (`bash` / `zsh`, ~6.85 GiB download)

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB --local-dir ./gemma4-fuxmul-6.40g
cd ./gemma4-fuxmul-6.40g

python3 engine/fuxmul_chat.py                 # Local Chat Web UI (http://127.0.0.1:8765)
python3 engine/fuxmul_mac.py --chat           # Terminal chat (--thinking, --no-mtp, --max-seq-len up to 131072)
python3 engine/fuxmul_mac.py --quick-verify   # Fast parity + 4-prompt unit-test check
```

### Windows (`PowerShell`, ~6.85 GiB download)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB --local-dir .\gemma4-fuxmul-6.40g
cd .\gemma4-fuxmul-6.40g

python engine\fuxmul_chat.py --backend gpu           # Local Chat Web UI (http://127.0.0.1:8765)
python engine\fuxmul_win.py --backend gpu --chat     # Terminal chat (--gamma 0 saves 150.5 MiB on tight 8 GB VRAM)
python engine\fuxmul_win.py --backend gpu --quick-verify
```

<details>
<summary><b>Gatekeeper, Rebuild from Source & SHA-256 Checksums</b></summary>

```bash
# macOS: clear Gatekeeper quarantine or rebuild locally (Xcode CLT)
xattr -d com.apple.quarantine engine/mac_metal/libfuxmul_metal.dylib
bash engine/mac_metal/build_mac_metal.sh
```
```powershell
# Windows: rebuild static OpenCL DLL locally (MinGW-w64 GCC)
powershell -ExecutionPolicy Bypass -File engine\windows\build_win_gpu.ps1
```

**Verify [`SHA256SUMS.txt`](SHA256SUMS.txt):**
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

### Same-Harness Tier Comparison

| Model | Size | Asst `KL` vs BF16 | 5-Shot MMLU (`1,140` Q) | 0-Shot HellaSwag (`1,000` Q) | Logs |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`FuxMul A-v4.1` (this repo)** | **`6.40 GiB`** | **`0.36129`** | **`67.37%` (`768/1140`)** | **`75.20%` (`752/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul A-v3`** *(sibling)* | `7.53 GiB` | `0.23877` | `73.51%` (`838/1140`) | `80.00%` (`800/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul B-v4`** *(sibling)* | `9.10 GiB` | `0.15483` | `77.11%` (`879/1140`) | `82.50%` (`825/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| `Google Official Q4_0` *(reference)* | `13.61 GiB` | `0.04273` | `79.12%` (`902/1140`) | `83.40%` (`834/1000`) | [`Q4_0`](benchmarks/gemma4_26b_gguf_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |

### FuxFast Speed & `20/20` Executable Suite (`A-v4.1`, `6.40 GiB`)

| Device & Backend | 20p Suite | Decode Mean / Peak | 1.8K Needle (Prefill) | Log |
| :--- | :---: | :---: | :---: | :--- |
| **MacBook Pro M1 Pro** (Metal `ABI v3` + `150.5 MiB` MTP `γ=3`) | **20/20** | **91.86 / 106.73 tok/s** *(B=1: 60.69)* | **78.54 tok/s** (`6.03 s`) | [`JSON`](benchmarks/mac_metal_v4_26b_av41_g3_20p_report.json) |
| **Windows Radeon 890M iGPU** (OpenCL `ABI v3` `sudot4` + `150.5 MiB` MTP `γ=4`) | **20/20** | **70.29 / 84.78 tok/s** *(B=1: 31.21)* | **51.35 tok/s** (`10.96 s`) | [`JSON`](benchmarks/win_opencl_v31_890m_av41_verify20.json) |

---

## Technical Details & Limitations

<details>
<summary><b>How A-v4.1 Works & Repository Layout</b></summary>

- **Zero-Binary Fisher-DP Allocation (`6.40 GiB` vs `~47.05 GiB` text-only BF16):** 4-bit 2-plane `Syzygy-4x4` (`FWHT-64`) Spine + `2P FWHT-64` embeddings (`tok_mode=1`, `374 MiB` vs `705 MiB` Q8) + mixed 5-trits/byte base-3 packed ternary & `Syzygy-4` MoE experts (`GU`: `19× base3 gs128`, `8× 1P gs128`, `2× base3 gs64`, `1× 1P gs64`; `DN`: `15× base3 gs64`, `14× 1P gs64`, `1× 2P gs64`).
- **Speculative Decoding & Compact KV:** `150.5 MiB` GPU `1P+Q4` 4-layer MTP drafter (verbatim `B=1 == MTP` greedy parity) + fixed `228 MiB` FP16 Ring-SWA & `10 KiB/tok` `k_eq_v` Global KV (`268 MiB` at `4K`, `1.47 GiB` at `128K`).
- **Files:** `gemma4_26b_a4b_fuxmul_a_v4_1.astca` (`6.40 GiB`), `mtp_gemma4_26b_flat.bin` (`434 MiB`), `gemma4_tokenizer.json` (`31 MiB`), `params.json`, `SHA256SUMS.txt`, `benchmarks/`, `assets/` (platform icons), and `engine/` (Web UI, CLIs, Metal `ABI v3`, Windows OpenCL `ABI v3`).

</details>

- **Desktop GPU only:** Supported on Apple Silicon Metal (`ABI v3`) and Windows OpenCL GPU (`ABI v3`). For CPU-only or Android, use the **[`7.53 GiB` (`A-v3`) repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)**.
- **8 GB VRAM tip:** `6.40 GiB` weights + `268 MiB` (`4K` KV) + `150.5 MiB` MTP fits in `~7.0–7.5 GiB` VRAM; pass `--gamma 0` and keep `--max-seq-len 2560..4096` if free VRAM is tight. *(Live logs recorded on 32 GB M1 Pro and 32 GB Radeon 890M; 8 GB discrete GPU reports welcome!)*
- **Text-only & greedy:** No vision encoder (`mmproj`), deterministic greedy decoding (`temp = 0`), no Linux prebuilts or offline compiler included.

---

## Licensing

| Scope | Files | License |
| :--- | :--- | :--- |
| **Weights, Tokenizer, Benchmarks, Checksums & Assets** | Root `*.astca`, `*.bin`, `gemma4_tokenizer.json`, `params.json`, `SHA256SUMS.txt`, `benchmarks/**`, `assets/**` | **Apache 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) |
| **Inference Engine, UI & CLIs** | Everything under `engine/**` | **GNU AGPL-3.0-or-later** **OR** **Commercial** ([`LICENSING.md`](LICENSING.md), [`engine/LICENSE`](engine/LICENSE), [`engine/COMMERCIAL-LICENSE.md`](engine/COMMERCIAL-LICENSE.md)) |

---

## Credits

- **Google DeepMind** — for releasing `Gemma-4-26B-A4B-IT` and the 4-layer MTP assistant under Apache 2.0 *(royalty-free Apache 2.0 / CLA licensing of `engine/**` available on request for the Google DeepMind / Gemma & LiteRT teams)*.
- **Google Gemini** — AI engineering assistant throughout architecture exploration, debugging, and live hardware verification.
- **[Elephant-Goldfish Model (EGM)](https://github.com/google/elephant-goldfish-model) Team ([`egm.dev`](https://egm.dev))** — for the open-source multi-persona Goldfish review framework that helped vibe-code and stress-test the Metal, OpenCL, and BF16 compiler pipelines before release.
- **McSlyver** — creator and maintainer of FuxMul.
