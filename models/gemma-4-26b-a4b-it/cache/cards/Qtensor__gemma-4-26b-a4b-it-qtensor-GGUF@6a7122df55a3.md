---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
tags:
  - gemma4
  - gguf
  - mxfp4
  - qtensor
  - llama.cpp
  - ollama
  - lmstudio
  - vision
  - edge-ai
---

# QTensor v0.04-GGUF — Gemma 4 26B-A4B MoE Multimodal (`QTensor-16G-MXFP4`)

**`Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF`** is a **training-free, zero-retraining** sensitivity-mixed **`MXFP4 + IQ3_S + Q8_0`** GGUF (`12.5412 GiB`) paired with **`mmproj-Q8_0.gguf`** (`0.7510 GiB`) for **[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it)** (pinned base SHA `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), engineered by **Trent Ian Parsons trading as QTensor (ABN 67 960 245 395, Launceston, Tasmania, Australia)** for **16 GB consumer & desktop GPUs** across `llama.cpp`, LM Studio, and Ollama.

* **Accuracy (`8K` context, deterministic greedy):** **`88/100 (88%)`** SymPy MATH-500 (`82%` strict — **`+5%` vs. Unsloth `UD-IQ4_NL`** and tying native PyTorch [`v0.04`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor)), **`48/50 (96%)`** HumanEval, **`4/5`** 4K CoT (`0` repetition loops, `0` NaNs).
* **Throughput & VRAM (16 GB RTX 5080, Windows WDDM):** **`150.28 tok/s` @ 8K** (`163.57 tok/s` @ 512) **100% GPU-resident with vision enabled** (`14.4177 GiB` Peak 8K, `0` CPU MoE offload, `0` WDDM thrash), or **`117.93 tok/s` @ 8K** at **`13.9118 GiB` Peak 8K** (`14.0114 GiB` CoT-4K) under zero-flag `llama.cpp --fit on`.

Part of the **[QTensor — Gemma 4 Edge Series](https://huggingface.co/collections/Qtensor/qtensor-gemma-4-edge-series-6b1b6179853e784a2346c8a0)** alongside native PyTorch/Triton **[`Qtensor/gemma-4-26b-a4b-it-qtensor`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor)** (`v0.04`) and raw per-problem Parquet traces in **[`Qtensor/gemma-4-edge-benchmarks`](https://huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks)**.

---

## 1-Click Quickstarts (`llama.cpp`, LM Studio, Ollama)

### 1. `llama.cpp` (`llama-server` with Vision)

#### Zero-Flag Default (`--fit on`: `13.91 GiB` Peak 8K / `117.93 tok/s` @ 8K)
```bash
llama-server -hf Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF:gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf --mmproj-url https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF/resolve/main/mmproj-Q8_0.gguf -c 8192 --jinja
```
*(Or using local downloaded files: `llama-server -m gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf --mmproj mmproj-Q8_0.gguf -c 8192 --jinja`.)*

#### Recommended 16 GB Windows 100% GPU-Resident (`-ngl 99 --fit off`: `14.42 GiB` Peak 8K / `150.28 tok/s` @ 8K)
```bash
llama-server -m gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf --mmproj mmproj-Q8_0.gguf -ngl 99 --fit off -c 8192 --jinja
```
> **Memory-Headroom Tip:** On 16 GB Windows desktop GPUs with browsers/IDEs sharing VRAM or for `16K+` context, add `--fit-target 512` (or quantized KV cache `-ctk q8_0 -ctv q8_0`) to adjust headroom cleanly without touching MoE weights.
>
> *Why `-ngl 99 --fit off` is faster than default `--fit on` on 16 GB Windows:* `llama.cpp`'s default `--fit on` reserves `1,024 MiB` + `952 MiB` (`mmproj`) = `1,968 MiB` free VRAM (`13,016 MiB` ceiling vs. `13,439 MiB` LLM+KV+compute), overflowing 3 partial MoE layers (`582.5 MiB`) to `CPU_Mapped` Host RAM (`117.93 tok/s` @ `13.91 GiB` peak). Passing `-ngl 99 --fit off` keeps all `31/31` layers + `mmproj-Q8_0.gguf` 100% on GPU (`150.28 tok/s` @ `14.42 GiB` peak, zero WDDM paging).

---

### 2. LM Studio

1. Open **Discover** in LM Studio and search:
   ```text
   Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF
   ```
2. Download **`gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf`** (`12.54 GiB`) together with **`mmproj-Q8_0.gguf`** (`0.75 GiB`).
3. Keep the **`mmproj-Q8_0.gguf`** vision projector enabled in Load Settings and set **GPU Offload** to **Max (`31/31` layers)** on 16 GB GPUs (`flash_attn` recommended).

---

### 3. Ollama

Direct Hub pull (OpenAI-compatible server on `http://localhost:11434`):
```bash
ollama run hf.co/Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF
```

Or using a local **`Modelfile`** after downloading `gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf`:
```dockerfile
FROM ./gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
```
```bash
ollama create gemma4-26b-qtensor -f Modelfile
ollama run gemma4-26b-qtensor
```
*(For multimodal image input with `mmproj-Q8_0.gguf`, use `llama.cpp` or LM Studio directly.)*

---

> If this build fit cleanly on your GPU, drop a ♥ at the top of the repo so other local-LLM users can find it.

## Verified RTX 5080 (16 GB Windows) Benchmark Matrix

All GGUF & PyTorch runs used the **identical deterministic cohort**: `100` MATH-500 Levels 3–5 (`max_new_tokens=2048`), `50` HumanEval sandboxed Python problems (`512` cap), `5×` 4K CoT stability prompts (`4096` cap), greedy decoding (`do_sample=False` / `temperature=0.0`, `top_k=1`, `seed=42`, `enable_thinking=False`), default `bf16`/`f16` KV cache, verified **1:1 `/tokenize` input ID parity (`216/216`, zero double-`<bos>`)**, and exact binary **GiB** (`bytes / 1024^3`).

| Build / Variant | Runtime & Vision | Disk Size (GiB) | Static GPU (GiB) | Peak 8K GPU (GiB) | Host RAM (GiB) | `512` / `8K` (tok/s) | MATH-500 Strict / SymPy | HumanEval (50) | 4K CoT |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`QTensor-16G-MXFP4` (`-ngl 99 --fit off`)** | **llama.cpp CUDA 13.5 • `mmproj-Q8_0` (100% GPU)** | **12.54 + 0.75** | **14.308** | **14.418** | **0.596** *(0 CPU MoE)* | **163.57 / 150.28** | **82% / 88%** | **96%** (`48/50`) | **4/5** (`0` loops/NaNs) |
| **`QTensor-16G-MXFP4` (`--fit on`, default)** | **llama.cpp CUDA 13.5 • `mmproj-Q8_0` (3 partial MoE on CPU)** | **12.54 + 0.75** | **13.791** | **13.912** *(14.011 CoT)* | **1.165** | **121.87 / 117.93** | **82% / 88%** | **96%** (`48/50`) | **4/5** (`0` loops/NaNs) |
| **`QTensor-16G-MXFP4` (Text-Only, `--fit on`)** | **llama.cpp CUDA 13.5 • Text-Only (100% GPU)** | **12.54** | **13.385** | **13.494** | **0.596** *(0 CPU MoE)* | **163.45 / 149.51** | *(identical LLM)* | *(identical LLM)* | *(identical LLM)* |
| `Unsloth UD-IQ4_NL` + `mmproj-Q8_0` (`-ngl 99`) | llama.cpp CUDA 13.5 • Vision (`fit on*` / `fit off`) | 12.68 + 0.75 | 14.258 / 14.320 | 14.367 | 0.762 | — / 131.78 *(fit off: 124.94)* | 78% / 83% | **98%** (`49/50`) | **4/5** |
| `Unsloth UD-IQ4_NL` + `mmproj-F16` (`-ngl 99`) | llama.cpp CUDA 13.5 • Vision (`fit off` / `fit on`) | 12.68 + 1.11 | **14.617** | **14.665** *(WDDM edge)* | 0.762 | 120.94 / 110.17 *(fit on: 114.45 / 74.90)* | 78% / 83% | **98%** (`49/50`) | **4/5** |
| **[`Qtensor/gemma-4-26b-a4b-it-qtensor`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor) (`v0.04`)** | PyTorch + Triton `V4-FP4-G32` + RingCG • Native Vision | **14.12** | **14.124** `gpu` / **13.570** `vcpu` | **14.406** | **0.000** `gpu` / **0.554** `vcpu` | **131.65 / 106.62** | **81% / 88%** | **98%** (`49/50`) | **4/5** (`0` loops/NaNs) |

*\*Note: In Stage 0 (`UD-IQ4_NL + mmproj-Q8_0`), `-ngl 99` caused `llama.cpp --fit on` to abort memory fitting and keep all `31/31` layers on GPU.*

### Live Multimodal, Streaming & Tool-Call Gate Results (Audited in [`v004_gguf_stage2_stage3_audit.json`](./v004_gguf_stage2_stage3_audit.json))

* **Vision (`224×224` solid blue PNG):** PASS (`"The main color shown in this image is blue."`, `0` NaNs)
* **Dynamic-Resolution Vision (`640×360` white canvas + red box):** PASS (`"The main color shown in this image is red."`, `0` NaNs)
* **OpenAI SSE Streaming (`17 * 13`):** PASS (`"221"`, 6 streamed delta chunks)
* **Strict RFC-8259 Tool Calling (`get_weather`):** PASS (`{"city":"Hobart, Tasmania"}`)

---

## Architecture & Mixed-Precision Summary

`QTensor-16G-MXFP4` protects the accuracy-critical pathways of Gemma 4 26B-A4B MoE while fitting text + `mmproj-Q8_0.gguf` inside 16 GB consumer VRAM:

* **MoE Routed Experts (`90` 3D tensors across 30 layers):**
  * **48 / 90 (`MXFP4`, 4.25 bpw):** `100%` of `ffn_down_exps` (`30/30`) + the top `18` sensitivity-ranked `ffn_gate_exps` / `ffn_up_exps` tensors.
  * **42 / 90 (`IQ3_S`, 3.44 bpw):** Remaining lowest-sensitivity `ffn_gate_exps` / `ffn_up_exps` tensors compressed with balanced multi-domain `imatrix` guidance (`math`, `code`, `technical`, `chat`).
* **Backbone Protection:** `100%` of Attention (`q/k/v/o`: `115` tensors) and Always-On Shared Dense MLP (`90` tensors) preserved in **`Q8_0`**; tied `token_embd` in **`Q6_K`**; `100%` of MoE routers, scales, and RMSNorms in **`F32`**.
* **Vision Projector (`mmproj-Q8_0.gguf`, `0.7510 GiB`):** Vision tower quantized to `Q8_0` (`0.410 GiB`) with incompatible ViT down-projections in `F16` (`0.249 GiB`) and `position_embedding_table` in `F32` (`0.092 GiB`).

---

## Repository Files

| File | Purpose | Size |
| :--- | :--- | :---: |
| [`gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf`](./gemma-4-26B-A4B-it-QTensor-16G-MXFP4.gguf) | Quantized Gemma 4 26B-A4B MoE GGUF (`MXFP4` + `IQ3_S` + `Q8_0` + `Q6_K`) | 12.5412 GiB |
| [`mmproj-Q8_0.gguf`](./mmproj-Q8_0.gguf) | Q8_0 Multimodal Vision Projector (`356` tensors) | 0.7510 GiB |
| [`v004_gguf_stage2_stage3_audit.json`](./v004_gguf_stage2_stage3_audit.json) | Full Stage 2 fit/speed & Stage 3 MATH-500 / HumanEval / 4K CoT / vision receipt | — |
| [`SHA256SUMS.txt`](./SHA256SUMS.txt) | SHA-256 verification digests | — |
| [`LICENSE`](./LICENSE) & [`NOTICE`](./NOTICE) | Apache License 2.0 + Google Gemma 4 attribution | — |

---

## Links, Attribution & Commercial Pilots

* **Flagship Collection:** [QTensor — Gemma 4 Edge Series](https://huggingface.co/collections/Qtensor/qtensor-gemma-4-edge-series-6b1b6179853e784a2346c8a0)
* **Native PyTorch / Triton (`AutoModelForMultimodalLM`):** [`Qtensor/gemma-4-26b-a4b-it-qtensor`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor)
* **Unified Benchmark Dataset & Parquet Traces:** [`Qtensor/gemma-4-edge-benchmarks`](https://huggingface.co/datasets/Qtensor/gemma-4-edge-benchmarks)
* **Upstream Base Model:** [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (Apache License 2.0)

## Custom Fixed-VRAM Compression Sprints & Audits

Need a fine-tuned, proprietary, or specific open model compressed to a strict **4–16 GB VRAM envelope** with verified KLD, tool-call/loop checks, and per-tensor `.milp-allocation.txt` manifests?

| Option | Turnaround | Price | Scope |
| :--- | :---: | :---: | :--- |
| **Sponsored Public Quant** | 48 hrs | **US$299** | Public HF model (≤32B), 1 VRAM tier, published under `Qtensor` + 2-page Diagnostic PDF |
| **Quant & Loop Audit** | 48 hrs | **US$495** | Independent KLD, 20-suite tool/loop & VRAM audit of your current quant *(100% credited to Sprint)* |
| **Private Compression Sprint** | 48 hrs | **US$1,495** | Private pure-PTQ GGUF (≤32B), Mutual NDA, 2-page Diagnostic PDF + 7-day Purge Certificate |
| **Enterprise Fixed-Outcome Pilot** | 3 weeks | **From A$25,000** | Multi-tier hardware SKUs, held-out MATH/HumanEval + custom evals, McNemar stats, 5-page SOW PDF |

**Order a sprint, view a live sample PDF report, or book a pilot:** [qtensor.com.au/#pricing](https://qtensor.com.au/#pricing) · **Direct email:** `consult@qtensor.com.au`  
*Operated by Trent Ian Parsons trading as QTensor (ABN 67 960 245 395 · Launceston, Tasmania, Australia) · Parent R&D Lab: [QTensor](https://qtensor.com.au)*

---

**Testing quants on your own GPU?** Grab the [QTensor Local-LLM Eval & WDDM Toolkit (A$79 AUD)](https://qtensor.com.au/toolkit/) — zero-bloat RFC-8259 tool-calling shootout harness (Wilson CIs + paired McNemar), WDDM spillover doctor, and 4–24 GB launcher presets.  
*Trent Ian Parsons trading as QTensor (ABN 67 960 245 395, Launceston, Tasmania, Australia) · consult@qtensor.com.au · qtensor.com.au/#verify-qcert*

## More QTensor Releases

* **MiniCPM5-15B-A2.5B MoE GGUF (8 GB / 12 GB / 16 GB + DSpark):** [Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF](https://huggingface.co/Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF)
* **Qwen3.5-9B GGUF (4 GB & 6 GB):** [Qtensor/Qwen3.5-9B-qtensor-GGUF](https://huggingface.co/Qtensor/Qwen3.5-9B-qtensor-GGUF)
* **Gemma 4 12B GGUF (6 GB & 8 GB):** [Qtensor/gemma-4-12b-it-qtensor-GGUF](https://huggingface.co/Qtensor/gemma-4-12b-it-qtensor-GGUF)
* **Gemma 4 26B-A4B MoE GGUF (16 GB):** [Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF)
