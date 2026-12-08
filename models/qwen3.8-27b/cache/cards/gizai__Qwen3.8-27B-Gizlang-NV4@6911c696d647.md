---
language:
- en
- zh
- ko
- ja
- multilingual
license: apache-2.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen3_8
- qwen3_5
- deltanet
- nvfp4
- fp4-attention
- dflash2
- speculative-decoding
- vision-language
- openai-compatible
- anthropic-compatible
- mcp
- gizlang
---

# ⚡ Qwen3.8-27B-Gizlang-NV4 — ~350 tok/s & 742K NVFP4 KV Positions on a Single RTX 5090

**One `66 MB` zero-dependency binary across Linux, macOS, and Windows. Zero Python, zero PyTorch, zero CUDA toolkit, zero glibc dependency, zero telemetry, zero login.**

> Pre-converted **`19.55 GB`** **Apache-2.0** NVFP4 + DFlash 2 + Vision package of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (preserving NVIDIA ModelOpt-calibrated NVFP4 weights from [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4), bundled with [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) — **zero conversion on download**).

---

## 🔥 Headline: Single RTX 5090 (32 GB) Throughput & End-to-End NVFP4

Dense 27B models are normally bandwidth-bound at ~60 tok/s on a consumer GPU and run out of KV cache well before 256K context. Gizlang keeps weights, activations (**W4A4**), and KV cache (**NVFP4 QK·PV Tensor Core attention**) in NVFP4 end-to-end and pairs them with a bundled 5-layer **DFlash 2** block drafter — reaching **~350 tok/s** single-stream decode, **191–235 tok/s per chat at 8× concurrency**, **14,595 tok/s prefill**, and **742,176 shared KV positions** on **one 32 GB RTX 5090**.

| Setup | Single-Stream Decode (c1) | 8× Concurrency (c8) | Prefill (8K / 32K / 128K) | KV Capacity in 32 GB VRAM | Runtime Footprint |
| --- | ---: | ---: | ---: | ---: | --- |
| **⚡ Gizlang (`@giz/llm`) · 1× RTX 5090 (32 GB)** | **349–353 tok/s** *(reasoning/code; `17 ms` TTFT)* | **191–235 tok/s per chat** *(median of 8; `~1,768` sum)* | **14,595** / **13,097** *(2.5 s)* / **9,097 tok/s** *(14.4 s)* | **742,176 NVFP4 positions** *(8 slots × 262K ctx)* | **66 MB static binary** (0 deps) |
| **SGLang · 1× H200 (141 GB, external DFlash 2 card)** | 184–236 tok/s *(BF16, same DFlash 2 drafter)* | 1,090–1,368 tok/s total | — | 141 GB HBM3e | Python + PyTorch + CUDA |

*Methodology: Gizlang numbers were measured on a single dedicated NVIDIA RTX 5090 (32 GB, `sm_120`, `--slots 8 --context 262144 --kv nv4`) using identical `gizlang.llm.2` NVFP4 (`17.41 GB`) + `incoai/Qwen3.8-27B-DFlash2` architecture/shapes (`temperature=0`, `prompts8.json` 8-prompt reasoning/coding suite and 50%-depth needle-in-a-haystack). Prefill throughput depends strictly on weight shapes; decode throughput scales with draft acceptance (up to `1,279 tok/s` on repetitive edits, `135–157 tok/s` on high-entropy random prose, `~60 tok/s` with `--drafts 0`). External H200 row cites [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) (BF16 vs. 4-bit NVFP4, different card/sampling — shown for ecosystem reference only).*

---

## ⚡ Quick Start (Linux, macOS & Windows)

### Option 1 (Recommended): Install via `npm` (`@gizai/cli` — all 3 OSes)

```sh
npm install -g @gizai/cli
giz serve gizai/Qwen3.8-27B-Gizlang-NV4 --port 8000 --slots 8 --context 262144 --kv nv4
```

On first run, `giz serve` / `giz ai ...` downloads only the single SHA-256-verified native binary for your OS into `~/.giz/bin/gizlang` (`giz.exe` on Windows) — no login, no source files, no toolchain overhead.

### Option 2: Direct Binary Install (Zero Node.js Required)

**Linux (any distro, zero glibc) & macOS (Apple Silicon & Intel):**

```sh
curl -fsSL https://gizstack.com/install | sh
```

**Windows x64 (PowerShell):**

```powershell
irm https://gizstack.com/install.ps1 | iex
```

### Start Serving (Zero Conversion)

```sh
# NVIDIA RTX 5090 (32 GB, sm_120) / B200 / Blackwell — native FP4 Tensor Cores + NVFP4 KV
giz serve gizai/Qwen3.8-27B-Gizlang-NV4 --port 8000 --slots 8 --context 262144 --kv nv4

# NVIDIA RTX 4090 (24 GB, sm_89) — in-kernel NVFP4 dequantization + 4-bit KV
giz serve gizai/Qwen3.8-27B-Gizlang-NV4 --port 8000 --slots 4 --context 32768 --kv 4

# AMD ROCm / HIP (e.g. Strix Halo Radeon 8060S, 32+ GiB UMA)
giz serve gizai/Qwen3.8-27B-Gizlang-NV4 --port 8000 --slots 4 --context 32768 --kv 4 --drafts 3

# Interactive local terminal chat
giz ai chat gizai/Qwen3.8-27B-Gizlang-NV4
```

---

## 🔒 Privacy & Closed-Binary Trust Guarantee

Because the `giz` inference runtime is distributed as a proprietary binary rather than open source:

- **Zero Telemetry & Zero Phone-Home**: `giz serve` and `giz ai` transmit **nothing** to `giz.ai`, `gizstack.com`, or any third party.
- **Zero Login Required**: No Giz account or API key needed for local inference.
- **100% Offline-Capable**: Network access occurs only once to fetch weights from `huggingface.co` (and on install to fetch the binary from `gizstack.com/objects/sha256/<sha256>`). Verify zero outbound connections yourself on Linux via `strace -f -e trace=connect giz serve /path/to/local/model` (**0 external `connect()` syscalls**).
- **SHA-256 Verified**: All platform digests are published at [`https://gizstack.com/api/releases`](https://gizstack.com/api/releases) and verified before execution.

---

## 🔌 Drop-In APIs: OpenAI, Anthropic (Claude Code), MCP & VMM Sleep

```sh
# OpenAI Chat Completions (supports vision images, tool calls, JSON schema grammar, and reasoning)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gizai/Qwen3.8-27B-Gizlang-NV4","messages":[{"role":"user","content":"Prove that the sum of the first n odd positive integers is n^2."}],"max_tokens":512,"temperature":0}'

# OpenAI Responses API
curl http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"gizai/Qwen3.8-27B-Gizlang-NV4","input":"Explain how NVFP4 KV attention avoids dequantization overhead.","max_output_tokens":256}'

# Anthropic Messages API (point Claude Code straight at your local GPU)
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=local claude --model gizai/Qwen3.8-27B-Gizlang-NV4

# Free VRAM instantly via CUDA VMM while keeping CUDA graphs intact
curl -X POST http://127.0.0.1:8000/v1/sleep
curl -X POST http://127.0.0.1:8000/v1/wake
```

---

## 💻 Supported OSes & Hardware Matrix

**Operating Systems (Gizlang `@giz/llm`):**
- **Linux x86-64 (`static-pie`, zero glibc)**: Ubuntu 18.04–24.04+, Debian 10–13+, RHEL/Rocky/AlmaLinux 8–9, Fedora, Arch, Alpine (musl), NixOS (any Linux kernel 4.19+).
- **Windows x64 (`PE32+`, static CRT)**: Windows 10 / 11 x64 (built-in Windows system DLLs only; zero VC++ redistributable).
- **macOS (`Mach-O`, system frameworks only)**: macOS 11.0+ (Big Sur through macOS 26 Tahoe; native **Apple Silicon `arm64`** and **Intel `x86_64`**).

**Hardware Support:**
- **NVIDIA Blackwell (`sm_120` / `sm_121` — RTX 5090, RTX PRO 6000, B200, GB10)**: Native hardware **W4A4 FP4 Tensor Core GEMM** (72% of peak FP4 TFLOPS at 2,048 rows) + native **NVFP4 QK·PV Flash Attention** (`--kv nv4`).
- **NVIDIA Ada / Hopper / Ampere (`sm_80`–`sm_90` — RTX 4090 / 3090 / H100, `>= 24 GB` VRAM)**: Same `gizlang.llm.2` package runs with zero re-quantization via in-register NVFP4 unpacking (use `--kv 4` or `--kv 8`).
- **AMD ROCm / HIP (`gfx1151` Strix Halo, RDNA3+, CDNA) & Apple Silicon (Metal, `>= 32 GB` Unified Memory)**: Same zero-conversion weights run directly on HIP and Metal.

---

## 🧠 Architecture

Gizlang treats weight layout, NVFP4 memory hierarchy, persistent GPU kernels, and speculative serving control as one co-designed stack inside a single compiled binary.

### 1. Weight Format & Quantization (`gizlang.llm.2`)
- **Calibrated NVFP4 end-to-end**: Preserves NVIDIA ModelOpt-calibrated NVFP4 weights (`E2M1` 4-bit values with 16-element `E4M3` micro-scales and per-tensor FP32 scale) from `nvidia/Qwen3.8-27B-NVFP4` while converting attention projections and the LM head to NVFP4 (`--weights nv4 --head nv4`), reducing `model.safetensors` from `20.69 GB` to **`17.41 GB`** (+22% KV capacity and +28% 1-row decode speed vs. keeping BF16 attention projections). Embeddings and norms stay in BF16/FP32.
- **Pre-packed `layout=lanes`**: Tensors and micro-scales are stored in GPU warp-lane / TMA tile order inside `.safetensors`, so Blackwell FP4 Tensor Cores consume them directly via `Gpu.writeFile` (~5 s weight load) while Ada/Ampere/HIP/Metal unpack them in-register without load-time repacking.

### 2. Tiered Memory Residency (VRAM · RAM)
Because Qwen3.8-27B is a hybrid architecture (**48 Gated DeltaNet recurrent layers + 16 full attention layers**), only 16 layers store KV pages — allowing **742,176 KV positions** alongside 17.4 GB weights in 32 GB VRAM:

| Component | Package Size | Tier | Role |
| --- | ---: | --- | --- |
| `model.safetensors` | 17.41 GB (`16.22 GiB`) | **L1 GPU VRAM** (`~15 GB` linears) + **L2 Host RAM** (`2.5 GB` embeddings) | All 64 hybrid layers (48 DeltaNet + 16 attention) + NVFP4 LM head |
| `drafter/model.safetensors` | 1.21 GB (`1.13 GiB`) | **L1 GPU VRAM** | Bundled 5-layer DFlash 2 block speculative drafter (`incoai/Qwen3.8-27B-DFlash2`, Q4) |
| `visual.safetensors` | 921.5 MB | **L2 Host RAM → On-demand VRAM** | Native vision encoder streamed block-by-block so image requests never stall active text streams |
| KV Cache & DeltaNet States | Dynamic | **L1 VRAM → L2 RAM** | Shared paged NVFP4/4-bit/8-bit KV pool (`742K` positions on 32 GB RTX 5090) + `81 MB/slot` recurrent states with automatic host prefix spill/restore (`92%` follow-up turn cache hit in multi-turn load tests) |

### 3. Persistent NVFP4 GEMM, FP4 Flash Attention & Adaptive DFlash 2
- **Persistent W4A4 GEMM & NVFP4 Flash Attention**: One persistent kernel per SM with per-row-bucket autotuned tiles reaches **72% of RTX 5090 peak FP4 TFLOPS** (near L2→SM bandwidth ceiling). In `--kv nv4` mode, QK and PV execute directly as FP4 MMA products on stored NVFP4 keys/values with zero decode kernel — cutting attention time by **31%** and quadrupling KV capacity vs. FP16.
- **Adaptive DFlash 2 + Recall Drafting**: Because a 17-row verification step on a dense 27B model takes only `1.33×` a 1-row step (`17.25 ms` vs. `13.0 ms`), drafting 7 tokens per pass yields **5.3–6.4 tokens/step** on reasoning/code (and up to `1,279 tok/s` via context recall on edits). Draft depth is dynamically selected by live measured step time vs. depth acceptance rate.
- **Zero-VRAM VMM Sleep & Multi-Protocol Serving**: `POST /v1/sleep` / `POST /v1/wake` frees physical VRAM instantly while keeping CUDA graphs intact; OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), JSON-schema trie grammars, and MCP (`/mcp`) run natively in the same process.

---

## 📊 Full Benchmark Suite & Reproduction

### A. Single RTX 5090 (`32 GB`, `sm_120`, `--slots 8 --context 262144 --kv nv4`)

| Measurement | Result | Details |
| --- | ---: | --- |
| Prefill `1K` | **14,184 tok/s** | `1,078` tokens in `75 ms` |
| Prefill `4K` / `8K` / `16K` | **14,460** / **14,595** / **14,146 tok/s** | 2,048-row step |
| Prefill `32K` | **13,097 tok/s** | First token in **`2.5 s`** |
| Prefill `128K` | **9,097 tok/s** | `131K` tokens in **`14.4 s`** |
| Decode `c1` (reasoning & code, 3 runs) | **349 / 352 / 353 tok/s** | First token **`17 ms`** |
| Decode `c8` (8 concurrent chats, 3 runs) | **191 / 221 / 235 tok/s per chat** | Median per chat across 8 simultaneous streams |
| Decode by workload regime (`c1`) | No drafts: `~60` · Random story: `135–157` · Code/math: `~350` · Context edit (recall): **`1,279 tok/s`** | Exact distribution preserved under speculative verification |
| Shared KV pool capacity | **742,176 positions** | 8 slots sharing one pool (689,856 positions at 12 slots) |

### B. Quantization & NVFP4 KV Fidelity (Measured vs. `--exact` FP32 Activations + FP16 KV)

| Configuration (same NVFP4 weights, English corpus) | Length | KL Divergence | Top-1 Agreement |
| --- | ---: | ---: | ---: |
| NVFP4 W4A4 linears, 16-bit KV | `4K` | `0.0319` | `92%` |
| NVFP4 W4A4 linears + **NVFP4 KV (`--kv nv4`)** | `4K` | `0.0393` | `90%` |
| NVFP4 W4A4 linears + **NVFP4 KV (`--kv nv4`)** | `16K` | `0.0406` | `91%` |
| Needle-in-a-Haystack (`--kv nv4`) | `32K` (10/50/90%), `100K` (50%), `200K` (5 depths) | — | **100% exact recall** (`12/12` + `5/5`) |

*Nearly all KL divergence comes from W4A4 activation rounding (standard across NVFP4 servers); switching KV from 16-bit to NVFP4 adds only **`~0.007` nats** of KL while quadrupling context capacity.*

### Reproduce in 3 Commands

```sh
curl -fsSLO https://huggingface.co/gizai/Qwen3.8-27B-Gizlang-NV4/raw/main/bench/benchmark.sh
chmod +x benchmark.sh
BASE_URL=http://127.0.0.1:8000 RUNS=3 CONCS="1 4 8" LONG_CHUNKS="350 1050" ./benchmark.sh
```

---

## 🎯 Quantization Fidelity & Honest Limitations

- **Hardware target for peak NVFP4 speed**: Native hardware FP4 Tensor Core GEMM and FP4 Flash Attention (`--kv nv4`) require NVIDIA Blackwell (`sm_120` / `sm_121`). On RTX 4090 / 3090 / AMD / Apple GPUs, the same weights run via in-register unpacking (pass `--kv 4` or `--kv 8`).
- **Context ceiling**: One 32 GB card holds up to `~742K` NVFP4 KV positions; a full 1M context does not fit in a single 32 GB GPU without multi-GPU (`--gpus 0,1`).
- **Strict FP32 reference mode**: Pass `--exact` whenever FP32 accumulation is preferred over W4A4 throughput.

---

## 💬 Community, Security & Feedback

We welcome independent benchmarks, interoperability implementations, technical feedback, and security reports.

- **Benchmarks, questions, and bug reports**: Open a thread in the **[Hugging Face Community tab](https://huggingface.co/gizai/Qwen3.8-27B-Gizlang-NV4/discussions)**.
- **Security reports & private inquiries**: Contact **[support@giz.ai](mailto:support@giz.ai)**.

---

## Appendix: Package Contents, Checksums & Integrity

Total model footprint: **19.55 GB** (`19,553,517,231` bytes; full digests in [`SHA256SUMS.txt`](SHA256SUMS.txt)).

| File | Size | Format / Purpose | SHA-256 (prefix) |
| --- | ---: | --- | --- |
| `model.safetensors` | 17.41 GB | NVFP4 (E2M1 + E4M3 micro-scales, `gizlang.llm.2`) | `bc8a1e00ef34e2bd` |
| `drafter/model.safetensors` | 1.21 GB | Bundled DFlash 2 block drafter (`incoai/Qwen3.8-27B-DFlash2`, Q4) | `2a1f8dae215208ce` |
| `visual.safetensors` | 921.5 MB | Native Qwen3.8 vision encoder | `1372e7ae091e73be` |
| `tokenizer.json` + configs | 9.16 MB | Upstream tokenizer, Jinja chat template, generation config | see `SHA256SUMS.txt` |
| `LICENSE` | 11.5 KB | Exact upstream Apache-2.0 license from `Qwen/Qwen3.8-27B` | `bbedc3fda3305820` |
| `bench/benchmark.sh` | 6.6 KB | Reproducible zero-Python OpenAI benchmark script | `956e670762246992` |

**Runtime binaries (Gizlang `@giz/llm`, manifest at [`https://gizstack.com/api/releases`](https://gizstack.com/api/releases)):**

| Platform | Target | Size | Linkage | SHA-256 |
| --- | --- | ---: | --- | --- |
| Linux x86-64 (glibc & musl) | `x86_64-unknown-linux-gnu` / `musl` | 65.8 MiB | `static-pie` (zero glibc) | `4f8c78dd39c0232b0d53811208b1e7306f1fc79404a792ea260e21640e33d671` |
| Windows x64 | `x86_64-pc-windows-gnu` | 62.0 MiB | PE32+ static CRT (system DLLs only) | `f8ff3ba6a03f61ea0af0b279aa9cb2f7a001af24d249e97ee5c381982d7594d8` |
| macOS Apple Silicon (`arm64`) | `aarch64-apple-darwin` | 40.3 MiB | Mach-O `arm64` (system frameworks only) | `8a74b4dfa14230486d8545006f15096ced897b03809061a9acf088e6016ab035` |
| macOS Intel (`x86_64`) | `x86_64-apple-darwin` | 113.3 MiB | Mach-O `x86_64` (system frameworks only) | `ec6bde7a8bb087cf181542e7e25122061828b571f8b2541a30932494c86138` |

---

## Licensing, Attribution & Independence

- **Model weights (`Apache-2.0`)**: Freely downloadable derivative weights with no additional Gizlang runtime restrictions (see [`LICENSE`](LICENSE)); users remain free to use, modify, and redistribute under Apache-2.0.
  - **Base model**: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), Copyright 2026 Alibaba Cloud (via ModelOpt NVFP4 checkpoint [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4), Apache-2.0).
  - **Speculative drafter**: [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2), Copyright 2026 IncoAI (Apache-2.0).
  - **Modifications by Giz Inc.**: End-to-end NVFP4 projection/head conversion, Q4 drafter conversion, warp-lane tensor packing (`gizlang.llm.2`), and packaging.
- **Inference runtime (`giz`)**: Separately licensed proprietary compiled binary (source code not included), free for local inference with no account required.
- **Independence**: Independent derivative release; does not imply endorsement, certification, or affiliation with Alibaba Cloud, Qwen, NVIDIA, IncoAI, OpenAI, or Anthropic.
- **Benchmark transparency**: Unless stated otherwise, benchmarks are measured by Giz Inc., not independently certified, and apply only to the specified hardware, software versions, quantization, prompts, and workloads.

```bibtex
@misc{qwen3.8-27b-gizlang-nv4,
  title        = {Qwen3.8-27B-Gizlang-NV4: End-to-End NVFP4 Weights, NVFP4 KV Attention, and DFlash 2 Drafter},
  author       = {GizAI / GizStack Engineering},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/gizai/Qwen3.8-27B-Gizlang-NV4}},
  note         = {Converted from nvidia/Qwen3.8-27B-NVFP4 (Qwen/Qwen3.8-27B) with incoai/Qwen3.8-27B-DFlash2 (Apache-2.0)}
}
```
