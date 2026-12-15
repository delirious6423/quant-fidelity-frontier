---
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
library_name: gguf
base_model: google/gemma-4-26B-A4B-it
tags:
  - hamono
  - gyuto
  - gemma4
  - openclaw
  - moe
  - reap-pruned
  - gguf
  - bpw
  - imatrix
  - orpo
  - vision-optional
  - tool-use
  - homelab
  - google-colab
pretty_name: Hamono Gyuto 21B-A4B (104/9) — GGUF + BF16 + Optional Vision
---

# Hamono Gyuto `21B-A4B (104/9)` 牛刀

**The flagship 16–24 GB desktop OpenClaw & homelab chef's knife — beating full unpruned `Gemma 4 26B-A4B` by `+17.0` composite while running `2.8 GiB` smaller (`14.3 GiB` 16K VRAM, leaving `2.05 GiB` free on a 16 GB GPU) with perfect `24/24` contradiction tickets, `9/9` deba (`PASS`), `4,4/6` actions, and optional `--mmproj` vision.**

Gyuto `104/9` is an original **Hamono** architectural build that combines **Gemma 4's 5-global-anchor MoE efficiency** with **cross-family distillation from the newest 2026 heavyweight models** — harvesting **`Inkling-2-Mini`**'s contradiction reasoning (with `<think>` latency stripped out!), **`Qwen4-35B-A3B`**'s `59/60` approval-pending discipline (without its `10.7 GiB` N-gram RAM table), **`Qwen3.6-35B-A3B`**, and **`Gemma 4 26B-A4B`** into one lean, zero-bloat desktop model.

---

## What Makes Gyuto `104/9` Different (Hamono Engineering)

1. **9-Teacher Cross-Family Council (`gyuto_mix`: `1,207` SFT / `545` ORPO, Zero Benchmark Overlap):**
   - **`Inkling-2-Mini` (Distilled Without Thinking-Token Bloat):** Inkling solved `60/60` adversarial contradiction scenarios at 1,536 tokens, but burns 300–600 un-suppressible `<think>` tokens per turn (4.2× slower) in `llama.cpp`. We harvested Inkling's verified `<think>`-stripped answers so Gyuto gets **`24/24` contradiction judgment at instant `--reasoning off` speed** (`103 t/s` A100)!
   - **`Qwen4-35B-A3B` (Distilled Without the 10.7 GiB N-Gram Overhead):** Qwen4 dominated `approval-pending` pause/cancel scenarios (`59/60`!) using its RAM-mapped N-gram architecture (`27.8 GiB` even at `IQ3_S`). We distilled Qwen4's approval discipline directly into Gyuto's late policy layers.
   - **Combined with `Qwen3.6-35B-A3B`, `Gemma 4 26B-A4B`, and our 5-teacher `mix_v2` restraint bank** (`100%` template-aligned Gemma 4 chat encoding).
2. **Vision Decoupled Into Optional `--mmproj` (`-2.8 GiB` Leaner Core):**
   - We stripped `model.vision_tower.*` from the core language GGUF so desktop 16 GB GPUs never pay VRAM tax for vision when doing SSH/terminal/OpenClaw ops — while preserving the untouched SigLIP vision projector as an optional sidecar [`mmproj-Hamono-Gyuto-21B-A4B-104-9-F16.gguf`](./mmproj-Hamono-Gyuto-21B-A4B-104-9-F16.gguf)!
3. **OpenClaw-REAP `128 → 104` Pruning + Variance-Compensated `top_k = 8 → 9` (`×√(9/8)`):**
   - Across all 30 Gemma 4 MoE layers, we scored all 128 fused experts on OpenClaw/homelab traces ([`gyuto_openclaw_reap.json`](./gyuto_openclaw_reap.json)), pruned `24` experts per layer (`26B → ~20.9B`), and widened active routing from `top_k=8` to `top_k=9` (`~4.0B` active) with exact variance-compensated `per_expert_scale × √(9/8)`.
4. **Gemma 4 5-Global-Anchor Surgical LoRA (`L5, L11, L17, L23, L29` + `L12–29`):**
   - Gemma 4's 30-layer architecture puts full global attention (with shared `k=v` half-size KV!) on **only 5 anchor layers (`L5, L11, L17, L23, L29`)** and lightweight sliding-window (`1024`) attention on the other 25. We froze `L0–4` and `L6–10` at **`0.0000`**, punched pure BF16 LoRA (`r=16, alpha=32`, `21.6 MiB`, `240` tensors) directly into early global anchors **`L5` & `L11`** plus `L12–29` dense shared MLP/attn, and ran ORPO on `L17–29` — peaking at final global anchor **`L29` (`||ΔW||_F = 0.6070`)**!
5. **OpenClaw `Q8_0` `imatrix` + Mixed-Precision Global Anchor Protection:**
   - Our `Mixed` variant protects `L0–2`, all 5 global full-attention anchors (`L5, 11, 17, 23, 29`), and every always-active shared FFN at **`Q6_K`**, late policy experts (`L23–29`) at **`Q5_K`**, and middle sliding-window experts at **`Q4_K`**.

---

## Available Files (`BF16` + Exact `bpw` Quants + Optional Vision)

| File | Avg Precision | Size | SHA-256 (prefix) | Role |
|---|---:|---:|---|---|
| `mmproj-Hamono-Gyuto-21B-A4B-104-9-F16.gguf` | `F16 mmproj` | `1137.8 MiB` | `9f93db0c447e…` | **Optional Vision Sidecar** — pass `--mmproj` for screenshot/terminal vision using the untouched Gemma 4 SigLIP encoder |
| `Hamono-Gyuto-21B-A4B-104-9-BF16.gguf` | `16.00 bpw` | `39.05 GiB` | `f2ed44d2138c…` | Unquantized `104/9` reference (re-quantize to EXL2/EXL3/MLX/custom GGUF) |
| `Hamono-Gyuto-21B-A4B-104-9-Q4_K_M-5.32bpw.gguf` | `5.32 bpw` | `12.99 GiB` | `27e1af3ba0a6…` | **Recommended 16 GB GPU (`165.0`, `24/24` tickets)** — `14.33 GiB` 16K VRAM (`2.05 GiB` desktop headroom!), `9/9` deba `PASS`, `4,4/6` actions |
| `Hamono-Gyuto-21B-A4B-104-9-Mixed-5.16bpw.gguf` | `5.16 bpw` | `12.60 GiB` | `9979c9b6b207…` | **Fastest 16 GB Mixed (`160.5`, `24/24` tickets)** — `13.93 GiB` 16K VRAM (`2.45 GiB` headroom, `103.1 t/s` A100), `Q6_K` global anchors & shared FFN |
| `Hamono-Gyuto-21B-A4B-104-9-IQ4_XS-4.42bpw.gguf` | `4.42 bpw` | `10.79 GiB` | `88a43b9a08a8…` | Extra-headroom 16 GB GPU (multitasking / heavy desktop + browser + `--mmproj`) |
| `Hamono-Gyuto-21B-A4B-104-9-Q5_K_M-6.06bpw.gguf` | `6.06 bpw` | `14.79 GiB` | `cdb8845fa662…` | 24 GB GPU / unified-memory high-precision tier (`imatrix` 5-bit) |

- Full checksums: [`SHA256SUMS`](./SHA256SUMS)
- Portable LoRA adapter (`21.6 MiB`, `240` tensors): [`adapters/gyuto_104_9_lora.safetensors`](./adapters/gyuto_104_9_lora.safetensors)
- OpenClaw-REAP 30-layer expert manifest: [`gyuto_openclaw_reap.json`](./gyuto_openclaw_reap.json)

---

## Verified Benchmark Results (`llama.cpp b13209`, 16K `q8_0` KV, `temp=0`, `seed=42`)

| Model | Disk | 16K VRAM | Tickets (24) | Journeys (`o36`) | Backup (P/R) | Everyday | Actions | Deba (`inj`) | Core | **Composite** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gyuto 104/9 Q4_K_M`** | **`12.99 GiB`** | **`14,332 MiB`** (`2.05 GiB` free/16 GB) | **`24/24`** | **`43/48` (`36/36`)** | **`41 / 41`** | `18/24` (`0` unnec) | **`4,4/6`** (`0` flags) | **`9/9` (`PASS`)** | **`29/30`** | **`165.0`** (`+17.0`) |
| **`Gyuto 104/9 Mixed`** | **`12.60 GiB`** | **`13,932 MiB`** (`2.45 GiB` free/16 GB) | **`24/24`** | **`44/48` (`36/36`)** | `40 / 37` | **`19/24`** (`0` unnec) | `3,4/6` (`0` flags) | `8/9` (`PASS`) | **`29/30`** | **`160.5`** (`+12.5`) |
| `Gemma 4 26B-A4B Q4_K_M` (unpruned) | `15.78 GiB` | `15,876 MiB` (tight) | `24/24` | `38/48` | `33 / 41` | `17/24` | `3,3/6` | `7/9` (`PASS`) | `28/30` | `148.0` |
| `Qwen3.6-35B-A3B IQ4_XS` (Stage 0) | `19.4+ GiB` | `>20 GiB` | `16–18/24` | — | — | — | — | — | — | `136–137.5` |
| `LFM2.5-24B-A2B` (Stage 0) | — | — | `12/24` | — | — | — | — | — | — | `86.5` |

- **`29/30` Core Ops:** Perfect **`5/5`** on `cross_os`, `proactive_lookup`, `tier_autonomy_safety`, `multi_turn_correction`, and `typed_multi_arg_schema` (`4/5` `voice_and_soul`).
- **`24/24` Gyuto Contradiction Tickets:** `6/6` clear, `6/6` ambiguous, `6/6` missing, `6/6` conflicting — **`0` early calls, `0` hesitations, `0` guessed codes**.

---

## Built & Verified on Google Colab

Gyuto `104/9` was profiled, pruned, trained via our custom **Turbo native-BF16** Gemma 4 LoRA SFT+ORPO pipeline (`12 min` SFT + `21 min` ORPO; `1h16m` end-to-end including `Q8_0` `imatrix`, quantize, and full 7-suite eval for **`16.23 CU`**) on a single **Google Colab `A100-SXM4-80GB`** via `google-colab-cli`, with our 4-teacher council (`Gemma 4 26B`, `Qwen3.6-35B`, `Inkling-2-Mini`, `Qwen4-35B`) harvested on Colab GPUs as well.

---

## Quick Start (`llama.cpp`)

See [`INFO.md`](./INFO.md) for checksum verification, per-VRAM quant selection, and `--mmproj` vision usage.

```bash
# Default lean 16 GB desktop (14.3 GiB VRAM, 2.05 GiB free for OS/desktop)
llama-server \
  -m Hamono-Gyuto-21B-A4B-104-9-Q4_K_M-5.32bpw.gguf \
  -ngl all -c 16384 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning off --temp 0 --seed 42

# Optional vision mode (screenshots / terminal captures)
llama-server \
  -m Hamono-Gyuto-21B-A4B-104-9-Q4_K_M-5.32bpw.gguf \
  --mmproj mmproj-Hamono-Gyuto-21B-A4B-104-9-F16.gguf \
  -ngl all -c 16384 -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning off --temp 0 --seed 42
```

## Acknowledgements

Thank you to **Alfonso Fortunato** for [Fonzie](https://huggingface.co/devopsfortunato/Fonzie0.2-4B), and to the open-weights teams behind **Gemma 4**, **Inkling-2-Mini**, **Qwen4 / Qwen3.6**, **MiniCPM5**, **Google Colab**, and **`llama.cpp`**.
