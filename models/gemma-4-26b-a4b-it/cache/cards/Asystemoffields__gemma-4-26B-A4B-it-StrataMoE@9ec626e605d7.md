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
language:
  - en
---

# Gemma 4 26B-A4B-it · StrataMoE Zero-Duplication 3-Plane Bundle

Run **Google DeepMind's 26B sparse MoE (`gemma-4-26B-A4B-it`, 128 experts, 3.8B active)** at **4.7–7.7 tok/s** on a plain **8 GB RAM laptop with no discrete GPU** — with **0 MiB of OS page-cache bloat**, **0% weight duplication**, and **100% bit-exact lossless `Q4_0` reconstruction**.

This repository ships the **zero-duplication StrataMoE v2/v3 pair** (`.spine.gguf` + `.v2.stmoe` with pre-baked `CLIQ0001` co-activation cliques): **14.46 GB total** — the exact same disk & download footprint as the upstream QAT `Q4_0` GGUF, with **zero local repacking wait**.

- **Runtime & source code:** [github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Source weights:** [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) (official Google QAT `Q4_0`, Apache-2.0)

---

## The model

**Gemma 4 26B-A4B-it** is Google DeepMind's 26B Mixture-of-Experts model (**30 layers, 128 routed experts, top-8 active + parallel shared MLP**, 256K context window, 262K vocab). Normally, a `14.44 GB` GGUF cannot run smoothly on an 8 GB laptop: `mmap` thrashes Linux page cache, swaps out the desktop, and stalls around `1–2 tok/s` (or OOM-freezes the OS).

> **Scope of this artifact:** text generation & coding stack in StrataMoE-patched `llama.cpp` (`CPU_STRATAMOE`). All non-expert weights are byte-exact copies from Google's official QAT `Q4_0` GGUF; all routed expert weights are stored in exact-lossless progressive 3-plane `MSB-Q4_0`.

---

## Why this build (StrataMoE)

Instead of keeping a 14.4 GB file in `mmap` or storing lossy duplicate lower-bit copies, **StrataMoE** decomposes every `Q4_0` expert weight nibble `[b3 b2 b1 b0]` into **3 progressive bitplanes** on 4 KiB-aligned NVMe blocks (**0.0% disk bloat**):

| Bitplane | Storage per Block | Cumulative Bits | Purpose |
|---|---:|---:|---|
| **`Base(2b)`** | 10 B (FP16 scale + `b3, b2`) | **2-bit** | Cached in Pool A; read first for cold/tail experts |
| **`P1(1b)`** | 4 B (`b1`) | **3-bit** | Cached in Pool B; streamed on demand via `io_uring READV` |
| **`P0(1b)`** | 4 B (`b0`) | **4-bit (bit-exact `Q4_0`)** | Reconstructs the **100% lossless** original Q4_0 weight (`max_err < 1e-6`) |

Combined with **Linux `io_uring` + `O_DIRECT`** (zero OS page-cache pollution), a **Dual-Pool Suffix-First `BitplaneCache` + Elastic OS Memory Governor**, **`CLIQ0001` co-activation cliques** (co-locating co-firing experts on NVMe), and **`BitAudit`** (logit-margin verification with automatic full-precision rollback on ambiguous tokens), an 8 GB laptop streams cold experts straight from NVMe while keeping the desktop completely responsive.

---

## Headline benchmarks (8 GB laptop, zero dGPU)

Measured on a **Dell Inspiron 14 7435 2-in-1** (**AMD Ryzen 5 7530U** 6c/12t Zen 3 AVX2, **8 GiB soldered LPDDR4X / 7.03 GiB usable**, **no dGPU**, KIOXIA BG5 DRAM-less Gen3 x4 NVMe, Linux):

| Mode / Workload | Prompt (`pp`) | Decode (`tg`) | NVMe Read/tok | Quality / Fidelity | Desktop RAM Safety |
|---|---:|---:|---:|---|---|
| **StrataMoE `adaptive`** (`llama-bench`, `tg64`) | **17.73 t/s** | **7.66 t/s** | `107.4 MiB` | 0 skipped experts (`2.5–3.0b` avg) | `0` OOM, `0 MiB` page-cache bloat |
| **StrataMoE `bitaudit` + `ngram-simple` (`m=6`)** (coding) | — | **7.1–7.3 t/s** | — | **100% token-identical** to `exact` | `0 MiB` extra drafter RAM |
| **StrataMoE `bitaudit`** (`M=1` coding) | — | **6.5 t/s** | `~115 MiB` | **Margin-certified lossless** (`2.2–4.9%` rollbacks) | `GovShrinks=0` |
| **StrataMoE `exact`** (100% 4-bit lossless) | **17.7 t/s** | **~5.4 t/s** | — | **100% bit-exact** `Q4_0` | `0 MiB` page-cache bloat |
| **Live Web Chat UI** (`stratamoe serve`, browser open, 2,311-tok coding gen) | — | **4.66–5.38 t/s** | — | Complete responsive live HTML editor in 1 shot | `Swap` flat, zero desktop lag |

---

## Which files?

Both files belong in the **same directory** (zero duplication — total size is `14.46 GB`):

1. **`gemma-4-26B_q4_0-it.spine.gguf`** (`1.484 GiB` / `1.593 GB`) — Complete GGUF v3 header, tokenizer, embeddings, attention, norms, shared MLPs, and routers (`598` tensors). Routed expert tensors (`blk.*.ffn_*_exps.weight`) are stripped from the tail and marked with `stratamoe.spine_only = true`.
2. **`gemma-4-26B_q4_0-it.v2.stmoe`** (`11.982 GiB` / `12.866 GB`) — All `30 × 128` routed experts pre-packed into 4 KiB-aligned lossless 3-plane `MSB-Q4_0` with **`CLIQ0001` co-activation cliques** pre-baked.

> **Note:** Because routed experts live in `.v2.stmoe`, run `.spine.gguf` via **StrataMoE** (standard `llama.cpp` without `CPU_STRATAMOE` cannot load `.spine.gguf`).

---

## Quick start

### 1. Install StrataMoE (Linux x86_64 AVX2, builds patched `llama.cpp` in ~2 min)

```bash
git clone https://github.com/asystemoffields/stratamoe.git
cd stratamoe
./install.sh
```

### 2. Pull this zero-duplication bundle (resumable, zero page-cache bloat)

```bash
stratamoe pull Asystemoffields/gemma-4-26B-A4B-it-StrataMoE --dir ./models
```

### 3. Chat in your browser or terminal (zero packing wait!)

```bash
# OpenAI-compatible API + built-in Web Chat UI at http://127.0.0.1:8080
stratamoe serve ./models/gemma-4-26B_q4_0-it.spine.gguf \
  --preset adaptive --ctx 4096 --reserve 900 --reasoning off --temp 0.6

# Or margin-certified lossless coding mode in CLI
stratamoe run ./models/gemma-4-26B_q4_0-it.spine.gguf \
  --preset bitaudit --ctx 8192 --reserve 900
```

> **Tip for 16 GB+ laptops:** leave `--cache auto` — StrataMoE automatically expands Pool A + Pool B to cache nearly the entire active working set in RAM for `15–25+ tok/s`.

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
- **Verified against:** StrataMoE v3 (`llama.cpp` base `d2b107c`)

---

## Citation & links

- **StrataMoE GitHub & technical design report:** [https://github.com/asystemoffields/stratamoe](https://github.com/asystemoffields/stratamoe)
- **Upstream model:** [https://huggingface.co/google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- **License:** Apache-2.0 (matching upstream `google/gemma-4-26B-A4B-it`).
