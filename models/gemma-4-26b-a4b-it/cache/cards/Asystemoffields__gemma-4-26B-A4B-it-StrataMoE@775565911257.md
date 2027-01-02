---
license: apache-2.0
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: text-generation
quantized_by: Asystemoffields
tags:
  - gguf
  - stratamoe
  - moe
  - gemma4
  - gemma
  - bitplanes
  - lossless
  - 8gb-ram
  - io-uring
  - conversational
  - code-generation
  - windows
  - macos
  - apple-silicon
  - local-llm
language:
  - en
---

# Gemma 4 26B-A4B-it · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Google DeepMind's 26B sparse MoE (`gemma-4-26B-A4B-it`, 128 experts, 3.8B active, 256K context, Apache-2.0)** locally at **`6.05–7.66 tok/s` (`17.73 tok/s` prefill)** on an ordinary **8 GB RAM laptop with no discrete GPU** — across **Windows 10/11 (AVX2 & Celeron/Pentium no-AVX2 compat)**, **macOS Apple Silicon (Metal + NEON)**, and **Linux (`x86_64` / `ARM64`)**, with **0 MiB OS page-cache bloat**, **0% disk duplication**, and **100% bit-exact lossless `Q4_0` reconstruction**.

This repository ships the **zero-duplication StrataMoE bundle** (`.spine.gguf` + `.v2.stmoe` with pre-baked `CLIQ0001` co-activation disk ordering): **`14.46 GB` total** — matching the upstream official Google QAT `Q4_0` GGUF footprint with **zero local repacking wait**.

- **Pre-built releases (`v0.4.0`, no compiler needed):** [github.com/asystemoffields/stratamoe/releases/tag/v0.4.0](https://github.com/asystemoffields/stratamoe/releases/tag/v0.4.0)
- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **All 8 pre-packed models:** [StrataMoE Collection on Hugging Face](https://huggingface.co/collections/Asystemoffields/stratamoe-6b3608edd9d592ee743082ca)
- **Source weights:** [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) (official Google QAT `Q4_0`, Apache-2.0)

---

## Why choose this model?

If you want a **compact, fast 26B all-rounder** for general chat, writing, and single-shot coding — especially on a tight 256 GB SSD — Gemma 4 26B hits the sweet spot of footprint, speed, and certified lossless precision:

- **Official Google QAT `Q4_0` in `14.46 GB`:** Repacked directly from Google's Quantization-Aware Trained `Q4_0` weights (`25.2B` total / `3.8B` active) with pre-baked `CLIQ0001` co-activation cliques that cut NVMe disk runs `-42%`.
- **Native `BitAudit` certified lossless mode:** Because Gemma 4 uses standard rewindable attention, `--preset bitaudit` runs progressive bitplanes and transparently rolls back only low-margin uncertain tokens (`2.2–4.9%` on real code) to lossless 4-bit — giving **100% token-identical output to full `exact` `Q4_0` at `6.5–7.2 t/s`**.
- **Huge context headroom on 8 GB RAM:** `25` of Gemma 4's `30` layers use Sliding-Window Attention (`159 MiB` fixed O(1) at `q8_0` / `84 MiB` at `q4_0`) and only `5` layers hold global 2-head KV cache. On an 8 GB laptop, **`32K–64K` (`--kv-type q8_0`)** or **`128K–256K` (`--kv-type q4_0`)** fits cleanly in RAM *(never pass `--swa-full`)*.
- **Fast on 8 GB, blazing on 16 GB+ or 4 GB VRAM:** On a **16 GB laptop**, an **8–16 GB Apple Silicon Mac**, or a **4 GB VRAM GPU hybrid** (`--ngl auto` puts the `1.48 GiB` Spine + KV cache in VRAM), almost the entire active expert working set stays pinned in RAM for **`15–25+ tok/s`**.

> **Comparing the collection:** Want even faster 35B agentic coding? Try [Qwen3.6-35B-A3B](https://huggingface.co/Asystemoffields/Qwen3.6-35B-A3B-StrataMoE) (`21.2 GB`). Need an even smaller `10.4 GB` download for tight RAM/SSD multitasking? Try [DeepSeek-Coder-V2-Lite](https://huggingface.co/Asystemoffields/DeepSeek-Coder-V2-Lite-Instruct-StrataMoE) or [DeepSeek-V2-Lite-Chat](https://huggingface.co/Asystemoffields/DeepSeek-V2-Lite-Chat-StrataMoE).

---

## How StrataMoE runs it cleanly on 8 GB hardware

Normally, a `14.44 GB` GGUF cannot run smoothly on an 8 GB laptop: OS `mmap` fills the page cache, pushes desktop apps to swap, and stalls around `1–2 tok/s` (or freezes the OS). StrataMoE keeps only the `1.48 GiB` Resident Spine in RAM (or VRAM) and decomposes every `Q4_0` expert weight nibble `[b3 b2 b1 b0]` into **3 lossless progressive bitplanes** on 4 KiB-aligned NVMe blocks (**0% disk duplication**):

| Bitplane | Storage per Block | Cumulative Bits | Purpose |
|---|---:|---:|---|
| **`Base(2b)`** | 10 B (FP16 scale + `b3, b2`) | **2-bit** | Cached in Pool A; read first for cold/tail experts |
| **`P1(1b)`** | 4 B (`b1`) | **3-bit** | Cached in Pool B; streamed on demand via direct async I/O |
| **`P0(1b)`** | 4 B (`b0`) | **4-bit (bit-exact `Q4_0`)** | Reconstructs the **100% lossless** original Q4_0 weight (`max_err < 1e-6`) |

Combined with **direct OS-bypass storage I/O** (`io_uring`+`O_DIRECT` on Linux, Win32 IOCP+`FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS), a **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor**, **`CLIQ0001` co-activation cliques**, and **`BitAudit`**, the desktop stays completely responsive while streaming cold experts from NVMe.

> **Scope of this artifact:** text generation & coding stack in StrataMoE-patched `llama.cpp` (`CPU_STRATAMOE`). All non-expert weights are byte-exact copies from Google's official QAT `Q4_0` GGUF; all routed expert weights are stored in exact-lossless progressive 3-plane `MSB-Q4_0`.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux):

| Mode / Workload | Prompt (`pp`) | Decode (`tg`) | NVMe Read/tok | Quality / Fidelity | Desktop RAM Safety |
|---|---:|---:|---:|---|---|
| **StrataMoE `adaptive`** (`llama-bench`, `tg64`) | **17.73 t/s** | **7.66 t/s** | `107.4 MiB` | 0 skipped experts (`2.5–3.2b` avg) | `0` OOM, `0 MiB` swap Δ |
| **StrataMoE `exact`** (`llama-bench`, `tg64`, 100% 4-bit) | **17.10 t/s** | **6.05 t/s** | `203.4 MiB` | **100% bit-exact** `Q4_0` | `0` OOM, `0 MiB` swap Δ |
| **StrataMoE `bitaudit` + `ngram-simple` (`m=6`)** (refactoring) | `14.4–16.3 t/s` | **7.1–7.2 t/s** | `126.7 MiB` | **100% token-identical** to `exact` | `0 MiB` extra drafter RAM |
| **StrataMoE `bitaudit`** (`M=1` coding) | **8.2 t/s** | **6.5 t/s** | `137.7 MiB` | **Margin-certified lossless** (`2.2–4.9%` rollbacks) | `GovShrinks=0` |
| **Live Web Chat UI** (`stratamoe serve`, browser open, 2,311-tok coding gen) | — | **4.66–5.38 t/s** | — | Complete responsive live HTML editor in 1 shot | `Swap` flat, zero desktop lag |

---

## Which files?

Both files belong in the **same directory** (zero duplication — total size is `14.46 GB`):

1. **`gemma-4-26B_q4_0-it.spine.gguf`** (`1.484 GiB` / `1.593 GB`) — Complete GGUF v3 header, tokenizer, embeddings, attention, norms, shared MLPs, and routers (`598` tensors). Routed expert tensors (`blk.*.ffn_*_exps.weight`) are stripped from the tail and marked with `stratamoe.spine_only = true`.
2. **`gemma-4-26B_q4_0-it.v2.stmoe`** (`11.982 GiB` / `12.866 GB`) — All `30 × 128` routed experts pre-packed into 4 KiB-aligned lossless 3-plane `MSB-Q4_0` with **`CLIQ0001` co-activation cliques** pre-baked.

> **Note:** Because routed experts live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Supported systems & quick start

### 1. Get StrataMoE (Pre-built zero-compiler downloads, or build from source)

Download the matching `10–13 MiB` bundle from **[GitHub Release `v0.4.0`](https://github.com/asystemoffields/stratamoe/releases/tag/v0.4.0)** (only Python 3 needed for the CLI wrapper):

- **Windows 10/11 (x64):** `stratamoe-windows-x64-avx2.zip` *(or `stratamoe-windows-x64-compat.zip` for Celeron/Pentium/older x64 CPUs without AVX2)*
- **macOS Apple Silicon (`M1`–`M4`):** `stratamoe-macos-arm64-metal.tar.gz` *(Apple Metal GPU Spine + NEON experts enabled out of the box)*
- **Linux (`x86_64` / `ARM64`):** `stratamoe-linux-x64-avx2.tar.gz` / `stratamoe-linux-arm64.tar.gz`
- **4–8 GB VRAM GPU Hybrid (NVIDIA/AMD/Intel on Linux or Windows):** Clone the repo and run `./install.sh --cuda` (`--vulkan` / `--rocm`) or `.\install.ps1 -Cuda` (`-Vulkan`). Spine + KV offload automatically to VRAM with `--ngl auto`.

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
# macOS / Linux (inside the extracted release folder, or after ./install.sh)
./stratamoe pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir ./models
```

```powershell
# Windows (PowerShell / Command Prompt inside the extracted release folder)
.\stratamoe.bat pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir .\models
```

### 3. Chat in your browser, API, or terminal (zero packing wait!)

```bash
# Built-in Web Chat UI + OpenAI /v1/chat/completions + Anthropic /v1/messages at http://127.0.0.1:8080
./stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf \
  --preset adaptive --ctx 32768 --reserve 900 --reasoning off --temp 0.6

# Long context (128K–256K cleanly on 8 GB RAM / 4 GB VRAM with q4_0 KV + auto Flash Attention)
./stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf \
  --preset bitaudit --ctx 131072 --kv-type q4_0 --reserve 900

# Margin-certified lossless coding mode in CLI (100% token-identical to exact Q4_0)
./stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf \
  --preset bitaudit --ctx 32768 --reserve 900
```

```powershell
# Windows equivalent
.\stratamoe.bat serve .\models\gemma-4-26B_q4_0-it.spine.gguf --preset bitaudit --ctx 32768 --reasoning off --temp 0.6
```

> **Tip for 16 GB+ laptops & 4–8 GB VRAM desktops:** leave `--cache auto` and `--ngl auto` — StrataMoE offloads the `1.48 GiB` Spine + KV cache to VRAM (if built with GPU support / macOS Metal) and expands `BitplaneCache` across available system RAM for `15–25+ tok/s`.

---

## Footprint & integrity

| File | Exact Bytes | Size | SHA-256 |
|---|---:|---:|---|
| `gemma-4-26B_q4_0-it.spine.gguf` | `1,592,996,896` | `1.484 GiB` (`1.593 GB`) | `77fd421e1d9adfc754858932be884adae34709b610c007daee697f02cb51fed8` |
| `gemma-4-26B_q4_0-it.v2.stmoe` | `12,866,043,904` | `11.982 GiB` (`12.866 GB`) | `7b6135597c72eed7452f30b810833fbfab0d224bcf87d762cf2ebf2e09b8c015` |
| **Total bundle** | **`14,459,040,800`** | **`13.466 GiB` (`14.459 GB`)** | **0% expert duplication (+0.13% 4 KiB align + `CLIQ0001`)** |

- **Spine tensors:** `598` (exact bytes from `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`)
- **Routed expert tensors:** `60` (`30 × ffn_gate_up_exps.weight` + `30 × ffn_down_exps.weight`, `128` experts/layer, `MSB-Q4_0` 3-plane lossless)
- **Bit-exact reconstruction error (`b=4` vs stock `Q4_0`):** `< 1e-6`
- **Verified against:** StrataMoE v3+ (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **License:** Apache-2.0 (matching upstream `google/gemma-4-26B-A4B-it`).
