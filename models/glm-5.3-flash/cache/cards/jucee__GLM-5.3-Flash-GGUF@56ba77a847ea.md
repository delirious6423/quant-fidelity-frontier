---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
tags:
- gguf
- jucee
- apple-silicon
- metal
- vision
---

# GLM-5.3 Flash for Jucee

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)** — free, open-source macOS app for running large models on one Mac or a Thunderbolt 5 RDMA cluster.
> **[Download Jucee for macOS](https://jucee.ai)** · **[GitHub Releases (DMG)](https://github.com/bitnautlabs/jucee/releases/latest)** · **[Source on GitHub](https://github.com/bitnautlabs/jucee)**
> Open **Models → Downloads** in Jucee and it downloads, verifies, and launches these weights automatically.

## Benchmarks (Jucee v0.1.0)

![GLM-5.3 Flash Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (`Q4_K-AttnQ8` + DFly2), **exo 0.3.70**, and **DwarfStar (`b3f50180`)**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified.

| Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **TB5 Tensor · 32K** | **71.0 tok/s** dec · **2,025** PF | exo TB5 Tensor: **OOM crash at 4K** *(50/50 split puts 102 GB on 128 GB MBP)* |
| **TB5 Pipeline · 4K** | **64.9 tok/s** dec · **1,507** PF (**2.6×**) | exo TB5 Pipeline (30+15 layers): 25.0 tok/s dec · 576 PF |
| **1× Mac Studio · 16K** | **72.5 tok/s** dec · **2,084** PF (**2.4×**) | exo 1× Studio: 30.0 tok/s dec · 823 PF |
| **1× Mac Studio · 19,988** | **71.2 tok/s** dec · **1,980** PF (**2.4×**) | DwarfStar (same GGUF, `--mtp`): 29.5 tok/s dec · 612 PF |

## Files

| Jucee tier | File | Size on disk | Runs on | Source |
|---|---|---|---|---|
| <img src="./tier-fresh.svg" width="18" height="18" valign="middle" alt="Fresh"> **Fresh** · *Balanced* | `GLM-5.3-Flash-Q4_K-AttnQ8.gguf` | 173 GiB | one 256 GB Mac, or two Macs together | Jucee recipe (`recipes/glm53-flash-q4-q8attn.sh`) |
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `GLM-5.3-Flash-Q2.gguf` | 90 GiB | one 128 GB Mac | Mirror of `antirez/glm-5.3-flash-gguf` |
| — | `GLM-5.3-Flash-Vision-Encoder.gguf` | 1.1 GiB | Vision sidecar | Mirror of `antirez/glm-5.3-flash-gguf` |

## `GLM-5.3-Flash-Q4_K-AttnQ8.gguf`

The upstream GLM-5.3 Flash Q4 keeps its KDA attention projections and output head in BF16 (11.4 GiB read per decoded token — more than all routed experts combined). This file stores those 137 tensors as Q8_0 and is 4.54 GiB smaller. Because they are BF16 in the official checkpoint too, the result matches a rebuild from source.

Quality scored against Z.AI's FP8 model (lower NLL is better): 100 cases at 4096 context, `0.30056` for upstream Q4 vs `0.29965` for this file; 8 long code cases at 8192 context, `0.50915` vs `0.51445` (within per-case spread).

Built from `GLM-5.3-Flash-Q4_K.gguf` in [antirez/glm-5.3-flash-gguf](https://huggingface.co/antirez/glm-5.3-flash-gguf) using [`recipes/glm53-flash-q4-q8attn.sh`](https://github.com/bitnautlabs/jucee/blob/main/recipes/glm53-flash-q4-q8attn.sh).

## Speculative Decoding

Jucee drafts GLM-5.3 Flash with lossless **DFly2** from [jucee/GLM-5.3-Flash-DFly2](https://huggingface.co/jucee/GLM-5.3-Flash-DFly2) (built from [AngelSlim/GLM-5.3-Flash-DFly2-B6](https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6), Apache 2.0), and also mirrors the **DFlash 2** drafter at [jucee/GLM-5.3-Flash-DFlash2](https://huggingface.co/jucee/GLM-5.3-Flash-DFlash2).

## License & Attribution

Base model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by Z.AI, licensed under the **MIT License**.
Original GGUF conversion by [antirez/glm-5.3-flash-gguf](https://huggingface.co/antirez/glm-5.3-flash-gguf).
Jucee and its recipes are Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
