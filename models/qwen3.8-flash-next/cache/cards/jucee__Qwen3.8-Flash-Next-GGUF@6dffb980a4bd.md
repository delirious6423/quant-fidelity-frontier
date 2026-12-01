---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- gguf
- jucee
- apple-silicon
- metal
- vision
---

# Qwen3.8 Flash Next for Jucee

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)** — free, open-source macOS app for running large models on one Mac or a Thunderbolt 5 RDMA cluster.
> **[Download Jucee for macOS](https://jucee.ai)** · **[GitHub Releases (DMG)](https://github.com/bitnautlabs/jucee/releases/latest)** · **[Source on GitHub](https://github.com/bitnautlabs/jucee)**
> Open **Models → Downloads** in Jucee and it downloads, verifies, and launches these weights automatically (with built-in MTP speculative decoding enabled).

## Benchmarks (Jucee v0.1.0)

![Qwen3.8 Flash Next Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (`Q4`, built-in MTP) and **exo 0.3.70**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified.

| Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **TB5 Co-Prefill · 32K** | **5,323 tok/s** PF · **108.7** dec (**3.3×** PF) | exo TB5 Tensor: 1,620 tok/s PF · 38.8 dec |
| **1× Mac Studio · 16K** | **121.6 tok/s** dec · **4,864** PF (**2.8×**) | exo 1× Studio: 43.5 tok/s dec · 2,693 PF |
| **1× MacBook Pro (128 GB) · 4K / 16K / 32K** | **80.5 / 73.2 / 65.2 tok/s** dec · **1,822 / 1,796 / 1,769** PF | Fits in RAM on 128 GB MacBook Pro |

## Files

| Jucee tier | File | On disk | Resident weights | Runs on | Source |
|---|---|---|---|---|---|
| <img src="./tier-fresh.svg" width="18" height="18" valign="middle" alt="Fresh"> **Fresh** · *Balanced* | `Qwen3.8-Flash-Next-Q4.gguf` | 165 GiB | 69.7 GiB *(95.4 GiB n-grams on disk)* | one 96/128 GB Mac or larger | Mirror of `antirez/qwen3.8-flash-next-gguf` |
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `Qwen3.8-Flash-Next-Q2.gguf` | 137 GiB | 41.7 GiB *(95.4 GiB n-grams on disk)* | one 64 GB Mac or larger | Mirror of `antirez/qwen3.8-flash-next-gguf` |
| — | `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 0.6 GiB | 0.6 GiB | Vision sidecar | Mirror of `ggml-org/Qwen3.8-Flash-Next-GGUF` |

## License & Attribution

Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen, licensed under the **Qwen Community License 1.0** — see [`LICENSE`](./LICENSE).
Original GGUF conversions by [antirez/qwen3.8-flash-next-gguf](https://huggingface.co/antirez/qwen3.8-flash-next-gguf) and [ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF).
Jucee is Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
