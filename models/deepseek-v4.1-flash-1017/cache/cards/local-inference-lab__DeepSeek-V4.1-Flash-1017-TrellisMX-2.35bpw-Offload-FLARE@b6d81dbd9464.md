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

This repository publishes a production-signed **Hyperflare (Flare)** **single-GPU (`TP=1`)** multimodal runtime package for **DeepSeek-V4.1-Flash-1017**, compressed to **2.350 bpw Hybrid TrellisMX** (`2.389 bpw` with lossless inline CSF scales) with full-rank Quantization-Aware Distillation (QAD-v5). It serves the **full 40-layer, 384-expert/layer** model (**zero expert pruning**) with **full multimodal Vision enabled** on a **single NVIDIA SM120 GPU** (tested on **1× 96 GB RTX PRO 6000 Blackwell** and verified under a **32 GB RTX 5090** VRAM cap) using zero-copy variable-rate RAM→VRAM expert offloading, our `v3_full` dual-horizon learned offload predictor (INT8 Tensor Core `ShadowRecur` + deferred join + scan-resistant `slru` VRAM eviction), and **unmodified upstream Flare (`NVIDIA/hyperflare-inference@main >= 6de4d16`)**.

> **Have 2× 96 GB GPUs?** See our sibling pure-VRAM TP=2 release: [`local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE) (identical quantized weights & KLD, up to `341.8 tok/s` C=1 / `971.6 tok/s` C=16).
>
> **Runtime package only:** This repository publishes the signed Flare runtime core on the [`gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-Offload-FLARE/tree/gb202) revision. Flare is NVIDIA's native Rust inference runtime (no Python, no runtime compilation); Transformers, vLLM, SGLang, and llama.cpp cannot load this format.

### What's New (`2026-12-05` Core + `flare:release` Runtime Update)

- **`+8.8%` to `+15.6%` Faster Decode & `+94.6K` Extra KV Cache (`2.16M → 2.25M` KV)** with zero weight changes (`0.106979` B200 KLD unchanged):
  - **INT8 Tensor Core `ShadowRecur` + `defer_join`:** Quantizes the `v3_full` predictor's MLP/GRU projections to SM120 INT8 (`0.0001` offline PR-AUC delta), shrinking fixed GPU footprint by `~92 MiB` (**`+94.6K` extra KV tokens** at `70400M`) and overlapping predictor execution with PCIe H2D DMA.
  - **Scan-Resistant Bounded-LFU-LRU (`slru`) VRAM Eviction:** Protects hot working-set experts from bursty multi-request and speculative-draft eviction sweeps (**`+11.0%`–`+14.8%`** aggregate throughput at `C=4/C=8/C=16`, **`+11.4%`** on 8-domain high-churn, and **`110.28 tok/s`** mean / **`128.99 tok/s`** peak on adaptive `9K` long-context decode).
  - **Updated `ghcr.io/local-inference-lab/flare:release` (`6de4d16`):** Rebuilt from latest upstream `NVIDIA/hyperflare-inference@main` (multi-arch `amd64` + `arm64`), including serialized single-stream H2D offload transfers (`#749`, fixing SM120 dual-stream deadlock under heavy PCIe offload) and startup disk-scan progress bars (`#752`).

### Highlights (`gb202` — 1× SM120 GPU, TP=1 Zero-Copy RAM Offload, Multimodal Vision Enabled)

- **Identical Weight Quality to TP=2 (`0` Re-Quantization):** Same mathematically identical 2.350 bpw Hybrid TrellisMX + QAD-v5 weights merged from TP=2 to TP=1 (`0.106979` FP64 B200 KLD on `128 × 8,192` / `Top-1 = 90.34%`; `0.067734` on `512 × 2,048` / `Top-1 = 91.10%`).
- **1× 96 GB RTX PRO 6000 Blackwell (`--pool-vram-memory 70400M --pool-ram-memory 160G`, `2.25M` KV Cache, `0.00 GiB` SSD Reads):**
  - **Adaptive `C=1`:** **`119.84 tok/s`** per-user (`104.52 tok/s` sustained aggregate, `20.28 ms/step`) — **`+8.8%`** vs initial release
  - **Adaptive `C=4`:** **`121.93 tok/s`** aggregate (`44.25 tok/s` per-user, `37.35 ms/step`) — **`+11.0%` agg / `+15.6%` per-user**
  - **Adaptive `C=8`:** **`113.70 tok/s`** aggregate (`18.85 tok/s` per-user, `58.08 ms/step`) — **`+14.8%` agg / `-35.3%` step latency**
  - **Adaptive `C=16`:** **`108.88 tok/s`** aggregate (`9.17 tok/s` per-user) — **`+11.1%`**
  - **Fixed-W8 `C=1`:** **`112.04 tok/s`** decode (`99.48 tok/s` sustained, `21.07 ms/step`) — **`+5.6%`**
  - **Realistic `9K` Long-Context Decode:** **`110.28 tok/s`** mean (peak **`128.99 tok/s`**) in Adaptive mode · **`109.48 tok/s`** mean (peak **`116.65 tok/s`**) in Fixed-W8
  - **Cold Prefill (`0%` prefix hit):** **`6,290 tok/s`** (`11.7K`) · **`7,062 tok/s`** (`46.7K`) · **`7,217 tok/s`** (`93.5K`)
  - **100% Live Functional Verification:** Tool-Calling + Multi-Turn `14/14` (`0` transfer errors), Multimodal Vision E2E `12/12`, `longctx_needle` (8K/24K/48K) `24/24`.
- **Flexible Runtime Sizing (No Re-Export Required):**
  - **Need more KV cache on 96 GB?** Pass `--pool-vram-memory 64G` for **`~7.98M` KV tokens** or `44G` for **`~32.1M` KV tokens**.
  - **Have 192–256 GB host RAM?** Use `--embedding-table-storage disk --embedding-table-cache-size 16G` to drop host RAM from `~340 GiB` to **`~170–185 GiB`** while keeping all `148.71 GiB` of routed experts 100% RAM-resident (`0 B` MoE SSD reads).
  - **Single 32 GB RTX 5090 (`--memory-limit 32000M --pool-vram-memory 6000M`):** Verified booting inside **`31,745 MiB` VRAM** (`< 32,607 MiB` RTX 5090 limit) with **`1.11M+` KV tokens** on SM120 PCIe Gen5.
- **Zero-Copy Variable-Rate P8 Offload + `v3_full` Predictor:** Byte-weighted knapsack (`hit_rate / expert_bytes` trained on `962K` exact `2.35 bpw` + `4K–16K` long-context tokens), INT8 Tensor Core `ShadowRecur` + `defer_join`, `slru` eviction, dual-horizon `k=4` `ram_far_dma` + unlocked `embed_L1..L3`, and live DSpark `draft_confidence` admitted-token survival weights.
- **Standard Flare Compatibility:** Built on unmodified upstream `NVIDIA/hyperflare-inference@main` (`>= 6de4d16`) and runs directly on `ghcr.io/local-inference-lab/flare:release` (pull fresh image via `--pull=always`).

---

## Quick Start (`gb202`, 1× SM120 GPU)

### 1× 96 GB RTX PRO 6000 Blackwell (`2.25M` KV Cache, 100% RAM-Resident, `0 B` SSD Reads)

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
> **32 GB RTX 5090 (`1.11M+` KV cache):** Change `--pool-vram-memory 70400M` to `--pool-vram-memory 6000M` (and add `--memory-limit 32000M` if testing on a larger GPU).

See the [`gb202` branch README](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-Offload-FLARE/blob/gb202/README.md) for native `flare run`, download-only commands, full memory breakdowns, signed core metadata, and complete benchmark telemetry.

---

## Official FP64 B200 KLD Evaluation

Evaluated directly from the merged on-disk checkpoint and lossless-CSF sidecars in exact **FP64 full-vocabulary arithmetic** (`129,280` vocab) against the sealed B200 teacher logits published by Brandon M. Music (`brandonmusic/DeepSeek-V4.1-Flash-1017-Teacher-Logits`, rev `68379d81e1d7c4fd7569b8499adc3ff7c7179362`):

| Model / Configuration | `windows-8192` KLD (`128×8K`) | `windows-8192` Top-1 | `windows-8192` `p99 / p99.9` | `cuts-2048` KLD (`512×2K`) | `cuts-2048` Top-1 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| **This Release (`2.350 bpw` Hybrid TrellisMX + QAD-v5, TP=1 Offload + Vision)** | **`0.106979`** (`[0.0826, 0.1333]`) | **`90.34%`** | **`1.845 / 4.622`** | **`0.067734`** (`[0.0621, 0.0736]`) | **`91.10%`** |
| Brandon Music `tr3-qec-flare` (`2.25 bpw` pure E2M1, rank-32 LoRA, TP=2) | `0.1264` (`[0.1001, 0.1582]`) | `89.51%` | `2.10 / 5.44` | `0.0790` | `90.68%` |
| *Reference: 4-card K4 (pre-QAD, 4×96 GB)* | *`0.1097`* | *—* | *—* | *`0.0498`* | *—* |

---

## Offload Predictor `v3_full` (INT8 + `defer_join` + `slru`) & Live Throughput (`1× RTX PRO 6000 Blackwell 96 GB`, `2.25M` KV)

Measured live on a single 96 GB RTX PRO 6000 Blackwell (`--pool-vram-memory 70400M --pool-ram-memory 160G --embedding-table-storage ram`, `2,249,984` KV tokens, `6,616 / 15,360` resident VRAM experts, `0.0000 GiB` SSD reads, `NVIDIA/hyperflare-inference@6de4d16`):

| Workload | New Throughput (`2026-12-05`) | Delta vs Initial Release | Latency / Telemetry |
| :--- | ---: | ---: | :--- |
| **Adaptive `C=1`** | **`119.84 tok/s`** per-user (`104.52` agg) | **`+8.8%` / `+8.2%`** | `20.28 ms/step` · `188.2 GiB H2D / 1k` · `57.7 GB/s` peak PCIe RX |
| **Adaptive `C=4`** | **`121.93 tok/s`** agg (`44.25` per-user) | **`+11.0%` / `+15.6%`** | `37.35 ms/step` · `256.0 GiB H2D / 1k` · `36.1 GB/s` mean PCIe RX |
| **Adaptive `C=8`** | **`113.70 tok/s`** agg (`18.85` per-user) | **`+14.8%` / `+18.0%`** | `58.08 ms/step` (`-35.3%`) · `301.1 GiB H2D / 1k` · `58.2 GB/s` peak |
| **Adaptive `C=16`** | **`108.88 tok/s`** agg (`9.17` per-user) | **`+11.1%` / `+11.7%`** | `155.08 ms/step` · `338.1 GiB H2D / 1k` · `45.1 GB/s` mean PCIe RX |
| **Fixed-W8 `C=1`** | **`112.04 tok/s`** decode (`99.48` sustained) | **`+5.6%` / `+5.7%`** | `21.07 ms/step` · `195.8 GiB H2D / 1k` · `52.7 GB/s` peak PCIe RX |
| **8-Domain High-Churn `C=1` / `C=4`** | **`87.27`** (`106.99` pu) / **`112.08 tok/s`** | **`+11.4%` / `+10.7%`** | `19.94` / `47.17 ms/step` · `253.6` / `304.3 GiB H2D / 1k` |
| **Realistic `9K` Long-Ctx (Adaptive)** | **`110.28 tok/s`** mean (peak **`128.99 tok/s`**) | **`+20.8%`** | `23.84 ms/step` · `36.0 GB/s` mean / `51.5 GB/s` peak PCIe RX |
| **Realistic `9K` Long-Ctx (Fixed-W8)** | **`109.48 tok/s`** mean (peak **`116.65 tok/s`**) | **`+5.2%`** | `24.90 ms/step` · `31.5 GB/s` mean / `50.2 GB/s` peak PCIe RX |
| **Cold Prefill (`11.7K` / `46.7K` / `93.5K`, `0%` hit)** | **`6,290` / `7,062` / `7,217 tok/s`** | `0%` (unchanged) | TTFT: `1.86s` / `6.61s` / `12.95s` |
| **Live E2E Verification** | **Tool+MT `14/14` · Vision `12/12` · Needle `24/24`** | `100%` | `0.0000 GiB` D2D & D2H · `0` async transfer errors |

---

## License & Attribution

Released under the **MIT License** (inherited from `deepseek-ai/DeepSeek-V4.1-Flash-1017`). See [`CREDITS.md`](CREDITS.md) for full attribution to DeepSeek, Brandon M. Music (`brandonmusic`), Joshua Cartu (`jcartu`), Luke Alonso, Martin Vit, NVIDIA Hyperflare, and Local Inference Lab.
