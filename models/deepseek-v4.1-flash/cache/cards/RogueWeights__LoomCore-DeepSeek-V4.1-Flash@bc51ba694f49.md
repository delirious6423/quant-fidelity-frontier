---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
library_name: mlx
tags:
  - loom
  - loomcore
  - scry
  - moe-core
  - mla
  - mhc
  - mechanistic-interpretability
  - mlx
  - rogueweights
---

# LoomCore-DeepSeek-V4.1-Flash

**The extracted `12.33 GB` Core OS of `deepseek-ai/DeepSeek-V4.1-Flash` (`41.5×` smaller than `511.9 GB`) — streamed straight off Hugging Face over HTTP-206 in `151s` (`81.6 MB/s`, `< 256 MB` RAM) with zero full checkpoint download.**

Drops `196.6 GB` of `L01`/`L14` Engram lookup tables and all `15,360` routed MoE FFN experts, retaining the intact 40-layer 64-head MLA attention, 4-stream Sinkhorn `mHC` (`99.75%` $S_4$-equivariant), and 40 `MXFP8` `shared_experts`.

## Current Status: Live in `loom serve` (Research / Bare-OS Benchmark)

| Property | Value |
|---|---|
| **Footprint / Load** | `12.32 GB` (`1,480` tensors, `BF16 + MXFP8`) · loads `strict=True` in **`0.99s`** |
| **Live Speed (`loom serve`)** | **`29.7 tok/s`** bare (`11.03 GB` MLX RAM) · **`23.3 tok/s`** with mounted MXFP4 cartridge |
| **Verified Bare Retrieval (`0` experts, `0` Engrams)** | Solves 3-hop retrieval bare (`Mira → Oslo → Norway → "Norway currency is the krone."`), extracts structured fields (`31 years`, `17.23.`). |
| **MXFP4 Cartridge Proof** | Mounts streamed `k=200` MXFP4 cartridges in `226 ms` (drops PPL `4,363 → 4,105` vs `4,178` ctrl, retrieves target facts). |

## Scope & Limits

- **Granularity & Missing-Engram Law:** Bigger bare core size reflects hidden width (`H=5120`) and `BF16 + MXFP8` precision, not self-contained fluency. Removing `196.6 GB` of Engram tables plus wide `18.8 MB/expert` routed FFNs leaves bare generation repetitive (`PPL 4,363`) until paired with a Round-Trip host driver or larger dynamic expert sets.
- Best suited right now for **live `scry` / `mHC` bus-equivariance studies, bare-OS retrieval experiments, and MXFP4 sparse-mount prototyping**.

## Quick Start

```bash
hf download RogueWeights/LoomCore-DeepSeek-V4.1-Flash
loom serve --core ./LoomCore-DeepSeek-V4.1-Flash
```

## Links & Attribution

- **Tools:** [rogueweights/scry](https://github.com/rogueweights/scry) · [rogueweights/loom](https://github.com/rogueweights/loom) · [rogueweights.com](https://rogueweights.com/)
- **Paper #2:** *The Hidden Operating System Inside Large Language Models* ([DOI: 10.5281/zenodo.25676413](https://doi.org/10.5281/zenodo.25676413))
- **Upstream Model:** `deepseek-ai/DeepSeek-V4.1-Flash` (MIT) via `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`. Independent RogueWeights derivative; not affiliated with or endorsed by DeepSeek.
