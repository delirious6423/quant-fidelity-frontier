---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- hyperflare
- vision
- multimodal
- trellismx
- procedural-npk
- e2m1
- e4m3
- mxfp8
- nvfp4
- fp8
- csf
- gb202
- tp1
- single-gpu
- offload
- ram-offload
---

# DeepSeek-V4.1-Flash-1017 Hybrid TrellisMX 2.35 bpw (`TP=1` Single-GPU RAM-Offload Multimodal FLARE Core)

This repository publishes a production-signed **Hyperflare (Flare)** **single-GPU (`TP=1`)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5). It serves the **full 40-layer, 384-expert/layer** model (**zero expert pruning**) with **full multimodal Vision enabled** on a **single NVIDIA SM120 GPU** (tested on **1× 96 GB RTX PRO 6000 Blackwell** and verified under a **32 GB RTX 5090** VRAM cap) using zero-copy variable-rate RAM→VRAM expert offloading and our `v3_full` dual-horizon learned offload predictor — on **unmodified upstream Flare `v0.6.0`**.

> **Have 2× 96 GB GPUs?** See our sibling pure-VRAM TP=2 release: [`local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE) (identical quantized weights & KLD, up to `341.8 tok/s` C=1 / `971.6 tok/s` C=16).
>
> **Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-Offload-FLARE/tree/gb202) revision. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### Highlights (`gb202` — 1× SM120 GPU, TP=1 Zero-Copy RAM Offload, Multimodal Vision Enabled)

- **Identical Weight Quality to TP=2 (`0` Re-Quantization):** Same mathematically identical 2.350 bpw Hybrid TrellisMX + QAD-v5 weights merged from TP=2 to TP=1 (`0.106979` FP64 B200 KLD on `128 × 8,192` / `Top-1 = 90.34%`; `0.067734` on `512 × 2,048` / `Top-1 = 91.10%`).
- **1× 96 GB RTX PRO 6000 Blackwell (`--pool-vram-memory 70400M --pool-ram-memory 160G`, `2.16M` KV Cache, `0.00 GiB` SSD Reads):**
  - **Adaptive `C=1`:** **`110.19 tok/s`** per-user (`96.62 tok/s` sustained aggregate)
  - **Adaptive `C=4`:** **`109.86 tok/s`** aggregate (`38.27 tok/s` per-user)
  - **Fixed-W8 `C=1`:** **`106.12 tok/s`** decode (`94.14 tok/s` sustained)
  - **Realistic `9K` Long-Context Decode:** **`104.06 tok/s`** mean (up to **`114.99 tok/s`** on `10.2K`-token code analysis)
  - **Cold Prefill (`0%` prefix hit):** **`6,297 tok/s`** (`11.7K`) · **`7,072 tok/s`** (`46.7K`) · **`7,238 tok/s`** (`93.5K`)
  - **100% Live Functional Verification:** Multimodal Vision E2E `12/12`, Tool-Calling + Multi-Turn `14/14`, `longctx_needle` (8K/24K/48K) `24/24`.
- **Flexible Runtime Sizing (No Re-Export Required):**
  - **Need more KV cache on 96 GB?** Pass `--pool-vram-memory 64G` for **`7.89M` KV tokens** (`6.59 GiB` KV) or `44G` for **`32.0M` KV tokens**.
  - **Have 192–256 GB host RAM?** Use `--embedding-table-storage disk --embedding-table-cache-size 16G` to drop host RAM from `~340 GiB` to **`~170–185 GiB`** while keeping all `148.71 GiB` of routed experts 100% RAM-resident (`0 B` MoE SSD reads).
  - **Single 32 GB RTX 5090 (`--memory-limit 32000M --pool-vram-memory 6000M`):** Verified booting inside **`31,745 MiB` VRAM** (`< 32,607 MiB` RTX 5090 limit) with **`1.11M` KV tokens (`1,110,144`)**, **`~17.4 tok/s`** C=1 decode and **`3,600 tok/s`** 93.5K cold prefill on SM120 PCIe Gen5.
- **Zero-Copy Variable-Rate P8 Offload + `v3_full` Predictor:** Byte-weighted knapsack (`hit_rate / expert_bytes` trained on `962K` exact `2.35 bpw` + `4K–16K` long-context tokens), dual-horizon `k=4` `ram_far_dma` + unlocked `embed_L1..L3`, and live DSpark `draft_confidence` admitted-token survival weights.
- **Standard Flare Compatibility:** Built on unmodified upstream `NVIDIA/hyperflare-inference@main` (`v0.6.0`) and runs directly on `ghcr.io/local-inference-lab/flare:release`.

---

## Quick Start (`gb202`, 1× SM120 GPU)

### 1× 96 GB RTX PRO 6000 Blackwell (`2.16M` KV Cache, 100% RAM-Resident, `0 B` SSD Reads)

For hosts with `>= 384 GiB` host RAM (keeps both `148.71 GiB` routed experts and `188.8 GiB` Engram tables in RAM — `~340 GiB` RSS):

```sh
docker run --pull=always --rm -it \
  --gpus '"device=0"' --ulimit memlock=-1:-1 \
  -p 127.0.0.1:8000:8000 \
  -v flare-home:/home/flare \
  ghcr.io/local-inference-lab/flare:release \
  run local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-Offload-FLARE \
  --gpus 0 --pool-vram-memory 70400M --pool-ram-memory 160G \
  --embedding-table-storage ram \
  --max-concurrency 16 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification-alpha 1.0 --scheduler-policy balanced \
  --prefix-cache-memory 0 --kv-cache-limit memory \
  --host 0.0.0.0 --port 8000
```

> **Hosts with 192–256 GB host RAM:** Replace `--embedding-table-storage ram` with `--embedding-table-storage disk --embedding-table-cache-size 16G` (and add `--security-opt seccomp=unconfined` in Docker for direct-IO Engram) to bring host RAM down to `~170–185 GiB` while keeping 100% of MoE experts in RAM.
>
> **32 GB RTX 5090 (`1.11M` KV cache):** Change `--pool-vram-memory 70400M` to `--pool-vram-memory 6000M` (and add `--memory-limit 32000M` if testing on a larger GPU).

See the [`gb202` branch README](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-Offload-FLARE/blob/gb202/README.md) for native `flare run`, download-only commands, full memory breakdowns, offline predictor ablations, and complete benchmark telemetry.

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + QAD-v5, TP=1 Offload + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` |
| *Reference: 4-card K4 (pre-QAD, 4×96 GB)* | *`0.1097`* | *—* | *—* | *`0.0498`* | *—* |

---

## Offload Predictor `v3_full` & Live Throughput (`1× RTX PRO 6000 Blackwell 96 GB`, `2.16M` KV)

Measured live on a single 96 GB RTX PRO 6000 Blackwell (`--pool-vram-memory 70400M --pool-ram-memory 160G --embedding-table-storage ram`, `2,155,392` KV tokens, `6,616 / 15,360` resident VRAM experts, `0.0000 GiB` SSD reads):

| Workload | Throughput | Latency / Telemetry |
| :--- | ---: | :--- |
| **Adaptive `C=1`** | **`110.19 tok/s`** per-user (`96.62` agg) | `23.39 ms/step` · `189.8 GiB H2D / 1k tok` · `0.00 GiB SSD` |
| **Adaptive `C=4`** | **`109.86 tok/s`** agg (`38.27` per-user) | `42.16 ms/step` · `276.6 GiB H2D / 1k tok` · `34.0 GB/s PCIe RX` |
| **Adaptive `C=8`** | **`99.00 tok/s`** agg (`15.97` per-user) | `89.77 ms/step` · `341.8 GiB H2D / 1k tok` · `39.5 GB/s PCIe RX` |
| **Adaptive `C=16`** | **`98.00 tok/s`** agg (`8.21` per-user) | `182.50 ms/step` · `370.7 GiB H2D / 1k tok` · `43.0 GB/s PCIe RX` |
| **Fixed-W8 `C=1`** | **`106.12 tok/s`** decode (`94.14` sustained) | `23.39 ms/step` · `182.9 GiB H2D / 1k tok` · `17.0 GB/s PCIe RX` |
| **Realistic `9K` Long-Ctx Decode (Fixed-W8)** | **`104.06 tok/s`** mean (peak `114.99 tok/s`) | `28.11 ms/step` · `29.5 GB/s PCIe RX` |
| **Cold Prefill (`11.7K` / `46.7K` / `93.5K`, `0%` hit)** | **`6,297` / `7,072` / `7,238 tok/s`** | TTFT: `1.86s` / `6.60s` / `12.91s` |
| **32 GB RTX 5090 Simulation (`1.11M` KV, `31,745 MiB` VRAM)** | **`17.40 tok/s`** C=1 · **`3,600 tok/s`** 93.5K prefill | `5.86 GiB` VRAM pool · `41.2 GB/s PCIe RX` · `0.00 GiB SSD` |
| **Live E2E Verification** | **Vision `12/12` · Parity `14/14` · Needle `24/24`** | `0.0000 GiB` D2D & D2H across all workloads |

---

## License & Attribution

Released under the **MIT License** (inherited from `deepseek-ai/DeepSeek-V4.1-Flash-1017`). See [`CREDITS.md`](CREDITS.md) for full attribution to DeepSeek, Brandon M. Music (`brandonmusic`), Joshua Cartu (`jcartu`), Luke Alonso, Martin Vit, NVIDIA Hyperflare, and Local Inference Lab.
