---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
quantized_by: McSlyver
license: other
license_name: apache-2.0-weights-agpl-3.0-engine
license_link: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB/blob/main/LICENSING.md
language:
  - en
pipeline_tag: text-generation
tags:
  - 9.10GiB
  - fuxsmall
  - fuxfast
  - 3-bit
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
  - name: FuxSmall-Gemma-4-26B-A4B-IT-9.10GiB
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
            value: 77.11
            name: Accuracy (%) — 5-shot, greedy, no-think (1140 Q)
        source:
          name: 'FuxMul B-v4 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 879/1140)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
      - task:
          type: text-generation
          name: Text Generation
        dataset:
          name: Rowan/hellaswag (first 1,000 validation items)
          type: Rowan/hellaswag
          split: validation
        metrics:
          - type: accuracy
            value: 82.5
            name: Accuracy (%) — 0-shot, greedy, no-think (1000 Q)
        source:
          name: 'FuxMul B-v4 "Trust Me Bro" Benchmark Report (Radeon 890M OpenCL ABI v3, 825/1000)'
          url: https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB/blob/main/benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json
---

# FuxSmall & FuxFast — Gemma-4-26B-A4B-IT (9.10 GiB) <img src="assets/icon_macos.svg" width="26" height="26" alt="macOS" /> <img src="assets/icon_windows.svg" width="26" height="26" alt="Windows" />

<p>
  <img src="https://img.shields.io/badge/Pack-9.10_GiB_(5.17x_vs_BF16)-00b894?style=flat-square" alt="Pack: 9.10 GiB (5.17x vs BF16)" />
  <img src="https://img.shields.io/badge/Target-12--16_GB_Quality-0ea5e9?style=flat-square" alt="Target: 12-16 GB Quality" />
  <img src="https://img.shields.io/badge/BF16_KL-0.15483_(--35%25_vs_A--v3)-16a34a?style=flat-square" alt="BF16 KL: 0.15483 (-35% vs A-v3)" />
  <img src="https://img.shields.io/badge/Mac_M1_Pro-118.2_tok%2Fs_peak-7c3aed?style=flat-square" alt="Mac M1 Pro: 118.2 tok/s peak" />
  <img src="https://img.shields.io/badge/Win_890M_GPU-79.2_tok%2Fs_peak-7c3aed?style=flat-square" alt="Windows 890M GPU: 79.2 tok/s peak" />
</p>

**Not just FuxSmall — FuxFast too. Gemma 4 is underrated, and multiplication is overrated.** High-quality **9.10 GiB** (`B-v4`) edition of Google's 26B `Gemma-4-26B-A4B-IT` MoE model for **12–16 GB GPUs & 24–32 GB Macs** — near-`Q4_0` accuracy at two-thirds the size (`-35.2%` BF16 KL vs `7.53 GiB`), compiled directly from official Google BF16 weights with **zero PyTorch or `llama.cpp` required** *(yes, you can run it offline on your phone or tablet too — see our [`7.53 GiB` Android-ready repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB))*.

Ships with a standalone **Desktop Chat Web UI**, **Apple Silicon Metal `ABI v3`** & **Windows OpenCL `ABI v3`** engines, **`150.5 MiB` GPU speculative decoding**, and **`128K` context in `1.47 GiB` KV cache**. *(Drop-in bandwidth engine update: **100% compatible with existing `.astca` weights** — no model re-download required!)*

---

## Choose Your FuxSmall Tier

| Tier | Size | Best For | Platforms | Peak Speed (M1 Pro / Win 890M) |
| :--- | :---: | :--- | :---: | :---: |
| **[`6.40 GiB` (`A-v4.1`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB)** | `6.40 GiB` | 8 GB discrete GPU / tight 16 GB Mac | macOS · Windows | `106.7 / 84.8 tok/s` |
| **[`7.53 GiB` (`A-v3`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)** | `7.53 GiB` | Balanced flagship + CPU + Android | macOS · Windows · Android | `129.3 / 85.6 tok/s` |
| **[`9.10 GiB` (`B-v4`) — this repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB)** | `9.10 GiB` | Highest quality (near-`Q4_0`) | macOS · Windows | `118.2 / 79.2 tok/s` |

*Already downloaded `7.53 GiB` or `6.40 GiB`? With `ABI v3` you only need `gemma4_26b_a4b_fuxmul_b_v4.astca` + `--model`.*

---

## Quick Start

- **macOS:** Apple Silicon (`M1–M4`, ARM64 only), **16+ GB RAM** minimum (**24–32 GB+** recommended; pass `--no-mtp` on `engine/fuxmul_mac.py` on tight 16 GB Macs).
- **Windows:** Windows 10/11 x86-64 with an **OpenCL 1.2+ GPU** (**12–16 GB+ VRAM** or **24–32 GB+ UMA**; zero CUDA/ROCm/Vulkan setup).
- **8 GB GPU / CPU-only / Android:** See **[`6.40 GiB` (`A-v4.1`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-6.40GiB)** (8 GB GPU) or **[`7.53 GiB` (`A-v3`)](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)** (CPU / Android).

### macOS (`bash` / `zsh`, ~9.55 GiB download)

```bash
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB --local-dir ./gemma4-fuxmul-9.10g
cd ./gemma4-fuxmul-9.10g

python3 engine/fuxmul_chat.py                 # Local Chat Web UI (http://127.0.0.1:8765)
python3 engine/fuxmul_mac.py --chat           # Terminal chat (--thinking, --no-mtp, --max-seq-len up to 131072)
python3 engine/fuxmul_mac.py --quick-verify   # Fast parity + 4-prompt unit-test check
```

### Windows (`PowerShell`, ~9.55 GiB download)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -U numpy tokenizers huggingface_hub
hf download McSlyver/FuxSmall-gemma-4-26B-A4B-it-9.10GiB --local-dir .\gemma4-fuxmul-9.10g
cd .\gemma4-fuxmul-9.10g

python engine\fuxmul_chat.py --backend gpu           # Local Chat Web UI (http://127.0.0.1:8765)
python engine\fuxmul_win.py --backend gpu --chat     # Terminal chat (--thinking, --max-seq-len up to 131072)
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
| **`FuxMul A-v4.1`** *(sibling)* | `6.40 GiB` | `0.36129` | `67.37%` (`768/1140`) | `75.20%` (`752/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul A-v3`** *(sibling)* | `7.53 GiB` | `0.23877` | `73.51%` (`838/1140`) | `80.00%` (`800/1000`) | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| **`FuxMul B-v4` (this repo)** | **`9.10 GiB`** | **`0.15483`** | **`77.11%` (`879/1140`)** | **`82.50%` (`825/1000`)** | [`MMLU/HS`](benchmarks/gemma4_26b_astca_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |
| `Google Official Q4_0` *(reference)* | `13.61 GiB` | `0.04273` | `79.12%` (`902/1140`) | `83.40%` (`834/1000`) | [`Q4_0`](benchmarks/gemma4_26b_gguf_mmlu_hellaswag_report.json) · [`KLD`](benchmarks/gemma4_26b_kld_pareto_report.json) |

### FuxFast Speed & `20/20` Executable Suite (`B-v4`, `9.10 GiB`)

| Device & Backend | 20p Suite (`mt512`) | Decode Mean / Peak | 1.8K Needle (Prefill) | Logs |
| :--- | :---: | :---: | :---: | :--- |
| **MacBook Pro M1 Pro** (Metal `ABI v3` + `150.5 MiB` MTP `γ=3`) | **20/20** | **104.07 / 118.17 tok/s** *(B=1: 66.68)* | **84.97 tok/s** (`6.05 s`) | [`mt512`](benchmarks/mac_metal_v4_26b_bv4_g3_20p_mt512_report.json) · [`prev mt384`](benchmarks/mac_metal_abiv3_bv4_g3_20p_mt384_report.json) |
| **Windows Radeon 890M iGPU** (OpenCL `ABI v3` `sudot4` + `150.5 MiB` MTP `γ=4`) | **20/20** | **66.49 / 79.24 tok/s** *(B=1: 31.08)* | **48.19 tok/s** (`11.71 s`) | [`mt512`](benchmarks/win_opencl_v31_890m_bv4_verify20_mt512.json) · [`prev mt384`](benchmarks/win_opencl_abiv3_bv4_verify20.json) |

*`B-v4` is evaluated at `--max-tokens 512` because `reason_04` writes a full deduction finishing at `427` tokens on Windows OpenCL (`337` tokens on upgraded Mac Metal); archived pre-upgrade `--max-tokens 384` logs (`prev mt384`, `19/20`) are also retained for reference.*

---

## Technical Details & Limitations

<details>
<summary><b>How B-v4 Works & Repository Layout</b></summary>

- **Asymmetric Precision Budget (`9.10 GiB` vs `~47.05 GiB` text-only BF16):** 4-bit 2-plane `Syzygy-4x4` (`FWHT-64`) Spine + `2P FWHT-64` embeddings (`tok_mode=1`, `374 MiB` vs `705 MiB` Q8) + **`30/30` 4-bit `2P` MoE Down projections** + `blk.29` `2P` Gate/Up (`blk.0..28` Gate/Up at 2-bit `1P` `Syzygy-4`).
- **Speculative Decoding & Compact KV:** `150.5 MiB` GPU `1P+Q4` 4-layer MTP drafter (verbatim `B=1 == MTP` greedy parity) + fixed `228 MiB` FP16 Ring-SWA & `10 KiB/tok` `k_eq_v` Global KV (`268 MiB` at `4K`, `1.47 GiB` at `128K`).
- **Files:** `gemma4_26b_a4b_fuxmul_b_v4.astca` (`9.10 GiB`), `mtp_gemma4_26b_flat.bin` (`434 MiB`), `gemma4_tokenizer.json` (`31 MiB`), `params.json`, `SHA256SUMS.txt`, `benchmarks/`, `assets/` (platform icons), and `engine/` (Web UI, CLIs, Metal `ABI v3`, Windows OpenCL `ABI v3`).

</details>

- **Desktop GPU only:** Supported on Apple Silicon Metal (`ABI v3`) and Windows OpenCL GPU (`ABI v3`). For CPU-only or Android, use the **[`7.53 GiB` (`A-v3`) repo](https://huggingface.co/McSlyver/FuxSmall-gemma-4-26B-A4B-it-7.53GiB)**.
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
