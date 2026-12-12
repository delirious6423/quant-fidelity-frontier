---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
library_name: qwegn
pipeline_tag: text-generation
tags:
  - qwegn
  - apple-silicon
  - metal
  - quantized
  - shvq
  - moe
  - mla
  - long-context
---

# GLM-5.3-Flash · `SHVQ4_G32 + SHVQ2_G64 + SHVQ3_G64` · Qwegn native pack

A native weight pack for the **[Qwegn inference engine](https://github.com/qwegnai/qwegn)** (`v0.52.0+` recommended, `v0.14.0+` minimum), a Swift + Metal 4 runtime for Apple Silicon. Spherical Hadamard Vector Quantization (`SHVQ`, `arXiv:2611.09501`) compresses all **321.32 B parameters** into **100.63 GiB (`2.69 bits/param`, `-33.74 GiB` / `-25.1%` vs `HQ4+HQ3`)**, allowing all `288/288` experts per layer to reside **100% in unified memory on a 128 GB Mac through `1M` context (`100.47 GiB` planned / `103.01 GiB` RAM)** with **zero SSD expert misses, zero OS swap, `839.6 tok/s` GPU prefill @4.6K (`824.8` @18K · `802.9` unseen srv), `55.6 tok/s` exact NextN predictable decode (`49.2 tok/s` forced-192 srv · `50.10 tok/s` CLI `18K` · `41.68 tok/s` paired serial · `78.0 tok/s` `B=8` decodeSum), `1,348.6×` warm cache (`9 ms`), `291/291 (100%)` API conformance, `97.3%` capability, `70/88 (79.5%)` agentic, `78/100` `Code-100`, `8/10` `Core-10` (`2/2` AIME 2025), and `3/3` needle recall through `259K`**.

<p align="center"><img src="media/qwegn_model_glm53_flash.png" alt="GLM-5.3-Flash SHVQ4/2/3 on Qwegn" width="960"></p>

<p align="center"><img src="media/qwegn_lsa_scaling.png" alt="GLM-5.3-Flash scaling on Qwegn" width="960"></p>

> This pack uses Qwegn's own `QWP1` container and loads only in Qwegn (`v0.14.0+`). It is not a safetensors, GGUF or MLX checkpoint.

## At a glance

| Property | Value |
| :--- | :--- |
| Upstream model | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) @ `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` |
| Parameters | 321.32 B total (~18 B active) |
| Architecture | 45-layer hybrid MoE (3 dense + 42 MoE × 288 experts, 8 routed + 1 shared active), 11 NoPE MLA (`512-d` latent KV + Key-Pool(4)) + 34 KDA linear attention, 4-stream Sinkhorn-20 mHC, NextN MTP (Layer 45), 24-block vision tower |
| Pack size | **100.63 GiB** (`108,051,337,284` bytes; `-33.74 GiB` vs `134.37 GiB` `HQ4_G32 + HQ3_G64`) |
| Weights | `SHVQ4_G32` + `SHVQ2_G64` + `SHVQ3_G64` + `BF16`, **2.69 bits/param** |
| UMA residency (128 GB Mac) | **100% resident through `1M`** (`288/288` experts/layer, `99.39 GiB` base RAM / `103.01 GiB` RAM at `1M`, `0` SSD misses) |
| Native context | 202,752 tokens (`1M` UMA-capable); MLA Key-Pool(4) sparse indexer (`k = 2048`) + `e-means-4096` |

## Performance on Qwegn (`v0.52.0+`)

Apple M5 Max (`Mac17,6`, 128 GB unified memory, 40-core Apple10 NAX GPU, 585 GB/s), `paired_perf --strict`, `llmprobe` (`--full` + `Code-100` + `Core-10`), & quiet-GPU `15.9K–259K` + `1M` scaling, `--kv-mode q4 --temperature 0 --no-profile`.

| Metric | Result |
| :--- | :---: |
| Prefill (`4.6K` / `18K` CLI / `6.8K` unseen `serve` / `65.7K` `serve`) | **839.6 tok/s** GPU @4.6K / **824.8** @18K / **802.9** unseen (`798.2` `@9.4K`) / **796 tok/s** (`@65.7K`) |
| Cold TTFT / Warm prefix-cache TTFT | `291 ms` / **9 ms (`1,348.6×`, `12,137 → 9 ms`, `9,655/9,655` cached)** |
| Decode throughput (CLI serial `d=0`, paired A/B) | **41.68 tok/s** (`43.47 tok/s` @1M short, `100%` SHA-256 exact) |
| Speculative decode (exact NextN MTP-1) | **55.6 tok/s predictable** (`1.98 tok/step`) · **49.2 tok/s** forced-192 `serve` (`51.6–52.3` across `0.5K–65.7K`) · **50.10 tok/s** CLI `18K` · `B=4` **64.1** / `B=8` **78.0 tok/s** decodeSum |
| Sustained 21-minute thermal stability (`llmprobe --full`) | **Steady `+5.7%` (`49.2 → 52.0 tok/s`)** (`>= 75%` UMA auto scratch eviction) |
| Long-context 3-needle (`15.9K` / `63.3K` / `259K`) | **799.1 / 37.62** (`15.9K`) · **739.5 / 36.84** (`63.3K`) · **660.6 / 36.81 tok/s** (**`259K`, `3/3` needle**) |
| `1M` (`1,048,576` tok) UMA residency (`3,696 B/tok` `q4` MLA KV) | **100% resident** (`100.47 GiB` plan / **`103.01 GiB` RAM**, `0` SSD misses, `0` allocs) |
| API conformance / Model capability / Agentic (`llmprobe --full`) | **291 / 291 (`100%`)** · **36 / 37 (`97.3%`, `strong`)** · **70 / 88 (`79.5%`)** |
| Engine fidelity & Law 28 QA | **99.23%** (`36` items, `firstDivergence: null`) · **`9/9 PASS`** Law 28 `S1–S9` (`0` errors) |
| Coding (`Code-100`) & Reasoning (`Core-10`) | **78 / 100** (`44/50` `88%` HumanEval · `34/50` `68%` MBPP) · **8 / 10 `Core-10`** (**`2/2` AIME 2025**) |

## Mixed Spherical Hadamard Vector Quantization (`SHVQ`)

**2.69 bits per parameter overall.** Each weight group is rotated by an orthonormal Walsh–Hadamard transform and vector-quantized in 4D spherical coordinates via capacity-balanced deep `e-means` codebooks (`arXiv:2611.09501`), with asymmetric precision protecting sensitive projection classes:

| Tensor class | Format | Effective bpw | Share of parameters |
| :--- | :--- | :---: | :---: |
| Routed experts — `gate_proj` & `up_proj` (`24,768` planes) | `SHVQ2_G64` | 2.25 bpw | **64.66%** (`207.77 B`) |
| Routed experts — `down_proj` (`12,384` planes) | `SHVQ3_G64` | 3.25 bpw | **32.33%** (`103.88 B`) |
| Dense layers, NoPE MLA, KDA, shared experts, NextN MTP, `lm_head` (`462` planes) | `SHVQ4_G32` | 4.50 bpw | **2.58%** (`8.30 B`) |
| Token embeddings, vision tower, router gates & norms (`1,156` tensors) | `BF16` | 16.00 bpw | **0.43%** (`1.37 B`) |

### Why this layout works on Apple Silicon

- **Eliminates NVMe paging on 128 GB Macs:** Compressing routed experts from `3.50 bpw` (`HQ3_G64`, `134.37 GiB`) to `2.25 bpw` (`gate_up`) + `3.25 bpw` (`down_proj`) saves **`33.74 GiB`**, bringing the entire 321B pack plus `1M` `q4` KV inside 128 GB unified memory (`103.01 GiB` RAM) while `QWResidencyAdmission` automatically clamps server `PrefixCache` warm RAM to safe post-load headroom.
- **Threadgroup SRAM codebook staging (`ShvqTgLut<2|3>`) + merged KDA decode:** Dense decode, merged KDA `qkv+fgb` `T=1` GEMV, greedy argmax, and routed MoE kernels cooperatively stage the `4 KiB` (`SHVQ2`) and `2 KiB` (`SHVQ3`) codebooks into `threadgroup` SRAM once per threadgroup, eliminating divergent `constant`-cache serialization on Apple AGX GPUs.
- **Asymmetric `down_proj` protection:** Keeping `down_proj` at `SHVQ3_G64` (`3.25 bpw`) and all dense/MLA/KDA/shared/MTP weights at `SHVQ4_G32` (`4.50 bpw` direct 32 KiB half-LUT) preserves residual-stream injection fidelity (`2/2` AIME 2025, `6/6` JSON discipline).

## Memory footprint & residency flags

| Configuration (`q4` KV) | Planned Total | Resident RAM | Notes |
| :--- | :---: | :---: | :--- |
| Short prompt (`--[no-]load-vision`) | `97.56 GiB` | `99.39 GiB` | `SHA-256` bit-identical (`4be75cba6092`), `288/288` experts resident |
| `16K`–`63K` (`d=0` / `d=1`) | `99.91 / 102.38 GiB` | `101.93 / 104.42 GiB` | `3/3` passkeys, `0` SSD misses |
| `1M` (`1,048,576` tok, `q4` KV) | `100.47 GiB` | **`103.01 GiB`** | 100% UMA resident (`0` swap, `0` steady-state allocs) |

Steady-state decode executes with **0 heap and 0 Metal buffer allocations**.

## Quick start

Install Qwegn (`v0.52.0+` recommended, `v0.17.1+` minimum) from [https://github.com/qwegnai/qwegn](https://github.com/qwegnai/qwegn), then:

```bash
# Download the pack
qwg pull qwegnai/GLM-5.3-Flash-QWP-Mixed

# OpenAI / Anthropic / Ollama server on 128 GB Apple Silicon
qwg serve ~/.qwg/models/GLM-5.3-Flash-QWP-Mixed \
  --kv-mode q4 --context-tokens 65536 --no-load-vision

# Single-shot CLI run
qwg run ~/.qwg/models/GLM-5.3-Flash-QWP-Mixed \
  --kv-mode q4 --prompt "Derive the complexity of Sinkhorn-Knopp matrix balancing."
```

## Requirements

- macOS 26.2+ on Apple Silicon (M5 Max 128 GB recommended for 100% UMA residency; Macs with smaller unified memory automatically engage Qwegn's `ColdEventPipeline` NVMe expert streaming)
- **Qwegn 0.14.0 or newer** (`v0.52.0+` recommended for merged KDA decode, generalized `SHVQ`/`q4` NoPE MLA NAX acceleration, `>= 75%` UMA scratch eviction, and parallel tool calling)

## Files

| File | Contents |
| :--- | :--- |
| `model.qwp` | Weights in Qwegn's `QWP1` container (`100.63 GiB`, `38,770` tensors) |
| `model.qwp.sha256` | SHA-256 of `model.qwp` |
| `README.md` | This model card |
| `media/` | Per-model Qwegn infographics (SVG + PNG) |
| `LICENSE` | Upstream MIT license |
| `assets/` | Upstream `config.json`, `tokenizer.json`, `chat_template.jinja`, `README.md` and `LICENSE` (`manifest.json` lists SHA-256 digests) |

## License and attribution

MIT, inherited from [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash). Quantized by the Qwegn team; all credit for the base model belongs to its original authors.
