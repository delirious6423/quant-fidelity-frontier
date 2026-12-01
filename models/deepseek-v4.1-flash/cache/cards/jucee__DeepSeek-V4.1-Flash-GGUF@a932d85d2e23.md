---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
tags:
- gguf
- jucee
- apple-silicon
- metal
- vision
---

# DeepSeek V4.1 Flash for Jucee

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)** — free, open-source macOS app for running large models on one Mac or a Thunderbolt 5 RDMA cluster.
> **[Download Jucee for macOS](https://jucee.ai)** · **[GitHub Releases (DMG)](https://github.com/bitnautlabs/jucee/releases/latest)** · **[Source on GitHub](https://github.com/bitnautlabs/jucee)**
> Open **Models → Downloads** in Jucee and it downloads, verifies, and launches these weights automatically.

## Benchmarks (Jucee v0.1.0)

![DeepSeek V4.1 Flash Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (with DFly2) and **DwarfStar (`b3f50180`)**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified.

| Quant / Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **Q2 · 1× Mac Studio · 20,319** | **70.2 tok/s** dec · **2,193** PF (**1.6×** PF · **1.2×** dec) | DwarfStar (same GGUF): 57.4 tok/s dec · 1,406 PF |
| **Q2 · 1× Mac Studio · 4K / 16K / 32K** | **68.8 / 70.8 / 71.5 tok/s** dec · **1,860 / 2,339 / 2,769** PF | 152 GiB resident *(Engram streamed from disk)* |
| **MXFP4 (278 GiB) · TB5 Tensor · 16K / 32K** | **64.8 / 50.9 tok/s** dec · **2,209 / 2,446** PF | Asymmetric TB5 RDMA split across Studio + 128 GB MBP |

## Files

| Jucee tier | File | On disk | Resident weights | Runs on |
|---|---|---|---|---|
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf` | 341 GiB | 152 GiB *(Engram on disk)* | one 192/256 GB Mac, SSD streaming on 128 GB, or two Macs |
| <img src="./tier-pure.svg" width="18" height="18" valign="middle" alt="Pure"> **Pure** · *Full strength* | `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` … `-00009-of-00009.gguf` | 467 GiB joined | 278 GiB *(Engram on disk)* | two Macs together (or 512 GB Mac) |
| — | `DeepSeek-V4.1-Flash-Vision.gguf` | 0.9 GiB | 0.9 GiB | Vision sidecar |
| — | `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` | 7.4 GiB | 7.4 GiB | DSpark speculative drafter (mirror of `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`) |

The 9 MXFP4 shards are joined automatically into `DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf` by Jucee after download.

## Speculative Decoding

Jucee drafts DeepSeek V4.1 Flash with lossless **DFly2** from [jucee/DeepSeek-V4.1-Flash-DFly2](https://huggingface.co/jucee/DeepSeek-V4.1-Flash-DFly2) (built from [AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6), Apache 2.0).

## License & Attribution

Base model: [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) by DeepSeek, licensed under the **MIT License** (see [`LICENSE`](./LICENSE)).
Original GGUF conversions by [antirez/deepseek-v4.1-flash-gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf) (weights and vision) and [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (DSpark Q8_0 drafter).
Jucee is Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
