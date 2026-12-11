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

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)**, a free, open-source Mac app that runs large models on one Mac or on several Macs together.
>
> **Install** on an Apple Silicon Mac with macOS 15 or later: `curl -fsSL https://jucee.ai/install.sh | sh`, or download the DMG from [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest). There is nothing else to install: no Xcode Command Line Tools, Homebrew, Python or `hf` CLI. Source: [github.com/bitnautlabs/jucee](https://github.com/bitnautlabs/jucee).
>
> Then open **Models → Downloads**. Jucee downloads, verifies and launches these files together with the DFly2 drafter and the vision encoder.

## Benchmarks (Jucee v0.1.0)

![GLM-5.3 Flash Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (`Q4_K-AttnQ8` + DFly2), **exo 0.3.70**, and **DwarfStar (`b3f50180`)**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified. *dec* is generation speed and *PF* is prompt reading (prefill) speed, both in tokens per second.

| Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **TB5 Tensor · 32K** | **71.0 tok/s** dec · **2,025** PF | exo TB5 Tensor: **OOM crash at 4K** *(50/50 split puts 102 GB on 128 GB MBP)* |
| **TB5 Pipeline · 4K** | **64.9 tok/s** dec · **1,507** PF (**2.6×**) | exo TB5 Pipeline (30+15 layers): 25.0 tok/s dec · 576 PF |
| **1× Mac Studio · 16K** | **72.5 tok/s** dec · **2,084** PF (**2.4×**) | exo 1× Studio: 30.0 tok/s dec · 823 PF |
| **1× Mac Studio · 19,988** | **71.2 tok/s** dec · **1,980** PF (**2.4×**) | DwarfStar (same GGUF, `--mtp`): 29.5 tok/s dec · 612 PF |

## Files

"In memory" counts the weights only; context and KV cache come on top.

| Jucee tier | File | Download | In memory | Recommended memory | Target |
|---|---|---|---|---|---|
| <img src="./tier-fresh.svg" width="18" height="18" valign="middle" alt="Fresh"> **Fresh** · *Balanced* | `GLM-5.3-Flash-Q4_K-AttnQ8.gguf` | 173.23 GiB | about 173 GiB | 256 GB; 128 GB with SSD streaming; or two 128 GB Macs (Tensor) | `glm53-q4` |
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `GLM-5.3-Flash-Q2.gguf` | 89.88 GiB | about 90 GiB | 128 GB (a close fit: context size matters) | `glm53-q2` |
| Vision encoder | `GLM-5.3-Flash-Vision-Encoder.gguf` | 1.05 GiB | 1.05 GiB | Loaded beside either tier | `glm53-vision` |

Both tiers carry GLM-5.3 Flash's built-in MTP block.

## `GLM-5.3-Flash-Q4_K-AttnQ8.gguf`

The upstream GLM-5.3 Flash Q4 keeps its KDA attention projections and output head in BF16 (11.4 GiB read per decoded token, more than all routed experts combined). This file stores those 137 tensors as Q8_0 and is 4.54 GiB smaller. Because they are BF16 in the official checkpoint too, the result matches a rebuild from source.

Quality scored against Z.AI's FP8 model (lower NLL is better): 100 cases at 4096 context, `0.30056` for upstream Q4 vs `0.29965` for this file; 8 long code cases at 8192 context, `0.50915` vs `0.51445` (within per-case spread).

Built from `GLM-5.3-Flash-Q4_K.gguf` in [antirez/glm-5.3-flash-gguf](https://huggingface.co/antirez/glm-5.3-flash-gguf) using [`recipes/glm53-flash-q4-q8attn.sh`](https://github.com/bitnautlabs/jucee/blob/main/recipes/glm53-flash-q4-q8attn.sh).

## Speculative Decoding

Jucee drafts GLM-5.3 Flash with lossless **DFly2** from [jucee/GLM-5.3-Flash-DFly2](https://huggingface.co/jucee/GLM-5.3-Flash-DFly2) (5.47 GiB, built from [AngelSlim/GLM-5.3-Flash-DFly2-B6](https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6), Apache 2.0). GLM-5.3 Flash also has its own built-in MTP block. The target model verifies every drafted token, so the output is the same as decoding without a drafter.

## Command line (source checkout)

The app does all of this for you. To fetch the same files from a clone of the [Jucee source](https://github.com/bitnautlabs/jucee) instead:

```sh
git clone https://github.com/bitnautlabs/jucee.git
cd jucee/ds4
./download_model.sh glm53-q4 --dir ~/Models        # Fresh, 173.23 GiB
./download_model.sh glm53-q2 --dir ~/Models        # Squeezed, 89.88 GiB
./download_model.sh glm53-vision --dir ~/Models    # vision encoder, 1.05 GiB
./download_model.sh glm53-dfly2 --dir ~/Models     # DFly2 drafter, 5.47 GiB
```

The form is `./download_model.sh <target> [--dir <path>]`. `--dir` is optional: without it the files go to `ds4/gguf`, and a relative path is taken from the `ds4` folder. The script uses `curl` (or the `hf` CLI when it is installed), checks every file against its pinned size and SHA-256, and resumes an interrupted download when you run the same command again. `./download_model.sh --help` lists every target.

<details>
<summary>File sizes and SHA-256</summary>

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `GLM-5.3-Flash-Q4_K-AttnQ8.gguf` | 186,002,597,184 | `5d4fbd9d633497e1de5557496081bb28c727e1f104353a27ca87d23c12646fce` |
| `GLM-5.3-Flash-Q2.gguf` | 96,505,816,384 | `e81fd6241c6e55a64e1e14e47a3eab61a173fa8d7e4b5c1d1848827119705b32` |
| `GLM-5.3-Flash-Vision-Encoder.gguf` | 1,127,280,960 | `ae23e14c6979e889051b2e4a39351abcdafb161e18e606fae4d8c40095a4bf3a` |

</details>

## License & Attribution

- **Base model:** [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by Z.AI, licensed under the **MIT License**.
- **`GLM-5.3-Flash-Q2.gguf` and `GLM-5.3-Flash-Vision-Encoder.gguf`:** identical copies (same SHA-256) of the files in [antirez/glm-5.3-flash-gguf](https://huggingface.co/antirez/glm-5.3-flash-gguf).
- **`GLM-5.3-Flash-Q4_K-AttnQ8.gguf`:** built by the Jucee recipe above from antirez's `GLM-5.3-Flash-Q4_K.gguf`.
- **Jucee** and its recipes are Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
