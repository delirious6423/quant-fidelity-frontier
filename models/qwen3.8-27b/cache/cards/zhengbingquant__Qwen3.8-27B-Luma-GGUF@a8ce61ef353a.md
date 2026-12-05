---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language:
  - en
  - zh
  - multilingual
tags:
  - gguf
  - llama.cpp
  - imatrix
  - mixed-precision
  - qwen35
  - deltanet
  - coding
  - reasoning
  - local-agent
  - luma
---

# Qwen3.8-27B — Luma Surgical IMatrix GGUF

[Technical Paper](https://github.com/zhengbingquant/local-desktop-assistant/blob/main/docs/paper.md) | [GitHub (Luma Harness)](https://github.com/zhengbingquant/local-desktop-assistant) | [Linux & Windows Setup](https://github.com/zhengbingquant/local-desktop-assistant#quickstart)

![Luma 0.2 Architecture & Verified 20-Task Scores](assets/luma-architecture.png)

**Architecture-aware, BF16-calibrated mixed-precision GGUF quantizations of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (pinned revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`) engineered for local coding agents on consumer 6 GB GPUs + 30–32 GB RAM.**

Quantized directly from the SHA-256 verified BF16 source checkpoint using `llama.cpp b12927` (`76500211950d5337bc5750df4dd98e8584ed1384`) with a strictly held-out-disjoint **BF16 importance matrix** (`Qwen3.8-27B.imatrix`, included in this repo) and surgical protection for `Qwen3.8-27B`'s **hybrid Gated DeltaNet** control tensors.

---

## Available Files

| File | Quantization | Size | Bits / Wt | Mean KLD vs. BF16 ↓ | Top-1 vs. BF16 ↑ | Held-Out PPL ↓ | Recommended Role |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3.8-27B-Q4_K_M-imatrix.gguf`** | Surgical `Q4_K_M` + BF16 gates + `Q8_0` K/V/LM/MTP | **17.24 GiB** | `5.42` | **`0.01200`** *(−58.7%)* | **`96.21%`** | `2.1696` | **Default** (`/effort low` & `off`) — fast prefill (`232 tok/s`), `85%` on 20-task coding suite |
| **`Qwen3.8-27B-Q6_K-imatrix.gguf`** | Surgical `Q6_K` + BF16 gates + `Q8_0` Full-Attn/LM/MTP | **21.61 GiB** | `6.79` | **`0.00187`** *(−93.5%)* | **`97.45%`** | **`2.1395`** | **High-precision escalation** (`/effort high`) — near-BF16 fidelity, solves `3/3` hard misses |
| **`Qwen3.8-27B.imatrix`** | 24-chunk BF16 importance matrix (400 tensors) | **23 MiB** | — | — | — | — | Reusable BF16 calibration matrix (`96` code/tech/math/tool files, `0%` eval overlap) |

### Verified SHA-256 Checksums

```text
e5180db10c94c2a2a23b6b97793383d6ba0517283a31e26fdf842c1bc0290c90  Qwen3.8-27B-Q4_K_M-imatrix.gguf
933a092ee730f989c35cf3631ee2bbd43be19476128572292cec106e40269892  Qwen3.8-27B-Q6_K-imatrix.gguf
```

---

## Inside the Surgical Mixed-Precision Recipe

`Qwen3.8-27B` is a **65-block hybrid `qwen35` architecture**: **48 Gated DeltaNet linear-attention layers** + **16 full-attention layers** (every 4th block, allocating `4×` smaller KV cache than a dense Transformer) + **1 built-in Multi-Token Prediction (MTP) speculative draft layer (`blk.64`)**.

Standard `Q4_K_M` quantizes all 48 `ssm_beta_alpha` linear-attention decay matrices down to 4 bits — even though keeping all 48 matrices in **lossless `BF16` costs only `45.1 MiB` total (`+32.6 MiB` delta, `0.2%` of the model)**.

![Inside Qwen3.8-27B Surgical Mixed-Precision Quantization](assets/inside-deltanet-quant.png)

### Exact Tensor Protection Rules (`llama-quantize`, `llama.cpp b12927`)

| Tensor Pattern | Count | BF16 Size | `Q4_K_M-imatrix` | `Q6_K-imatrix` | Purpose |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `blk.*.ssm_beta_alpha.weight` | 48 | `45.1 MiB` | **`BF16`** | **`BF16`** | Lossless recurrent state decay across full context |
| `blk.*.attn_k.weight` & `attn_v.weight` | 34 | `340.0 MiB` | **`Q8_0`** | **`Q8_0`** | Compact GQA key/value fidelity (16 full-attn + MTP) |
| `blk.64.nextn.eh_proj.weight` | 1 | `100.0 MiB` | **`Q8_0`** | **`Q8_0`** | Native 3-token MTP speculative draft acceptance |
| `output.weight` (LM Head) | 1 | `2,425 MiB` | **`Q8_0`** | **`Q8_0`** | Final logit precision over 248K vocabulary |
| `blk.*.attn_q.weight` & `attn_output.weight` | 34 | `3,060 MiB` | **`Q6_K`** | **`Q8_0`** | Full-attention query routing & residual merge |
| `blk.*.ssm_out.weight` & `token_embd.weight` | 49 | `5,305 MiB` | **`Q6_K`** | **`Q6_K`** | DeltaNet projections & 248K token embeddings |
| `blk.*.ffn_{gate,up,down}` & `attn_qkv_gate` | 243 | `40,830 MiB` | `Q4_K/Q6_K` *(imatrix)* | **`Q6_K`** *(imatrix)* | Bulk MLP & gate capacity calibrated on BF16 activations |

---

## Benchmarks (Held-Out Disjoint Corpus & 20-Task Agentic Suite)

All measurements were conducted on a single consumer laptop (**AMD Ryzen 5 7640HS**, **30.1 GiB DDR5 RAM**, **NVIDIA RTX 4050 Laptop GPU 6 GB**, `llama.cpp b12927`) with **0% overlap** between the 96-file calibration corpus and the 33-file held-out evaluation corpus. Full per-task tables and ablations are documented in the [Technical Paper](https://github.com/zhengbingquant/local-desktop-assistant/blob/main/docs/paper.md).

### 1. Weight Fidelity vs. Full 51 GiB BF16

![Quantization Fidelity vs Full 51 GiB BF16](assets/benchmark-fidelity.png)

| Configuration | Size | 24-Chunk PPL ↓ | Mean KLD ↓ | 99% KLD ↓ | RMS Δp ↓ | Same Top-1 ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive `Q4_K_M` + `q4_0` KV *(baseline)* | `15.84 GiB` | `2.1832` | `0.02903` | `0.43628` | `5.94%` | `93.79%` |
| Naive `Q4_K_M` + `q8_0` KV *(KV ablation)* | `15.84 GiB` | — | `0.02653` | `0.42919` | `5.42%` | `94.25%` |
| **`Q4_K_M-imatrix` + `q8_0` KV** | `17.24 GiB` | `2.1696` | **`0.01200`** *(−58.7%)* | **`0.16720`** | **`3.56%`** | **`96.21%`** |
| **`Q6_K-imatrix` + `q8_0` KV** | `21.61 GiB` | **`2.1395`** | **`0.00187`** *(−93.5%)* | **`0.02305`** | **`1.45%`** | **`97.45%`** |

### 2. End-to-End 20-Task Coding, Debugging, Math, Tool-Schema & 5.5K Long-Context Benchmark

![End-to-End 20-Task Agentic Benchmark and Throughput](assets/benchmark-accuracy-speed.png)

- **Default (`Q4_K_M-imatrix`, `effort=low`, `reasoning_budget_tokens=768`):** **`17/20 (85.0%)`** — `100%` Coding (`5/5`), `100%` Tools & 5.5K Long-Context (`5/5`), **`0/20` truncations**, **`231.1 tok/s`** long-context prefill (**2.14×** over `ub128` baseline).
- **Escalated (`Q6_K-imatrix`, `effort=high` → `xhigh`, `reasoning_budget_tokens=2048`):** Solved **`3/3 (100%)`** of the remaining hard misses (`bug_utf8_prefix`, `math_vm_trace`, `math_combinatorics`) + `2/2` regression checks.

---

## Quick Usage

### With Luma (Recommended — Linux & Windows)

```bash
# Install Luma (Rust local coding agent with auto-routing between Q4_K_M-imatrix & Q6_K-imatrix)
git clone https://github.com/zhengbingquant/local-desktop-assistant.git
cd local-desktop-assistant
cargo install --locked --path . --root "$HOME/.local"   # Linux
# cargo build --release --locked                        # Windows (then: luma download 27b)
```

### Direct `llama-server` (`llama.cpp b12927+`)

```bash
llama-server \
  --model Qwen3.8-27B-Q4_K_M-imatrix.gguf \
  --host 127.0.0.1 --port 8080 --jinja --offline \
  --ctx-size 16384 --batch-size 512 --ubatch-size 512 \
  --threads 8 --threads-batch 12 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
  --fit on --fit-target 400 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --no-reasoning-preserve
```

### Recommended Sampling & Bounded Reasoning

- **Thinking mode (`effort=low` / `medium` / `high`):** `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `presence_penalty = 0.0`, plus explicit `reasoning_budget_tokens` (`768` / `2048` / `4096`) and `reasoning_effort = "xhigh"` for deep reasoning. Avoid `temperature = 0.0` in thinking mode (triggers `<think>` repetition loops).
- **Non-thinking fast mode (`enable_thinking = false`):** `temperature = 0.6`, `top_p = 0.90`, `top_k = 20`, `presence_penalty = 0.0`.
- **KV cache:** Always prefer `q8_0` over `q4_0` on `Qwen3.8-27B` — because only 16 of 64 layers hold KV caches, `q8_0` fits the same GPU layers on 6 GB VRAM while cutting KLD by 8.6%.

---

## License & Provenance

- **Model License:** [Apache 2.0](https://huggingface.co/Qwen/Qwen3.8-27B) (inherited from `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`).
- **Harness Code:** [MIT License](https://github.com/zhengbingquant/local-desktop-assistant/blob/main/LICENSE) · [`zhengbingquant/local-desktop-assistant`](https://github.com/zhengbingquant/local-desktop-assistant).
