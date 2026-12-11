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

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)**, a free, open-source Mac app that runs large models on one Mac or on several Macs together.
>
> **Install** on an Apple Silicon Mac with macOS 15 or later: `curl -fsSL https://jucee.ai/install.sh | sh`, or download the DMG from [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest). There is nothing else to install: no Xcode Command Line Tools, Homebrew, Python or `hf` CLI. Source: [github.com/bitnautlabs/jucee](https://github.com/bitnautlabs/jucee).
>
> Then open **Models → Downloads**. Jucee downloads, verifies and launches these files together with the vision encoder, with the model's built-in MTP speculative decoding turned on (there is no separate drafter).

## Benchmarks (Jucee v0.1.0)

![Qwen3.8 Flash Next Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (`Q4`, built-in MTP) and **exo 0.3.70**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified. *dec* is generation speed and *PF* is prompt reading (prefill) speed, both in tokens per second.

| Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **TB5 Co-Prefill · 32K** | **5,323 tok/s** PF · **108.7** dec (**3.3×** PF) | exo TB5 Tensor: 1,620 tok/s PF · 38.8 dec |
| **1× Mac Studio · 16K** | **121.6 tok/s** dec · **4,864** PF (**2.8×**) | exo 1× Studio: 43.5 tok/s dec · 2,693 PF |
| **1× MacBook Pro (128 GB) · 4K / 16K / 32K** | **80.5 / 73.2 / 65.2 tok/s** dec · **1,822 / 1,796 / 1,769** PF | Fits in RAM on 128 GB MacBook Pro |

## Files

"In memory" counts the weights only; context and KV cache come on top. Each file also carries the model's original BF16 n-gram table (95.37 GiB), which stays on disk instead of being loaded into memory. Keep the file on a fast local SSD. SSD streaming of experts is not offered for this model.

| Jucee tier | File | Download | In memory | Recommended memory | Target |
|---|---|---|---|---|---|
| <img src="./tier-fresh.svg" width="18" height="18" valign="middle" alt="Fresh"> **Fresh** · *Balanced* | `Qwen3.8-Flash-Next-Q4.gguf` | 165.11 GiB | 69.74 GiB | 128 GB (runs the full 262K context) | `qwen38-q4k` |
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `Qwen3.8-Flash-Next-Q2.gguf` | 137.10 GiB | 41.73 GiB | 96 GB; 64 GB starting at 8K context | `qwen38-q2` |
| Vision encoder | `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 0.57 GiB | 0.57 GiB | Loaded beside either tier | `qwen38-vision` |

## Command line (source checkout)

The app does all of this for you. To fetch the same files from a clone of the [Jucee source](https://github.com/bitnautlabs/jucee) instead:

```sh
git clone https://github.com/bitnautlabs/jucee.git
cd jucee/ds4
./download_model.sh qwen38-q4k --dir ~/Models      # Fresh, 165.11 GiB
./download_model.sh qwen38-q2 --dir ~/Models       # Squeezed, 137.10 GiB
./download_model.sh qwen38-vision --dir ~/Models   # vision encoder, 0.57 GiB
```

The form is `./download_model.sh <target> [--dir <path>]`. `--dir` is optional: without it the files go to `ds4/gguf`, and a relative path is taken from the `ds4` folder. The script uses `curl` (or the `hf` CLI when it is installed), checks every file against its pinned size and SHA-256, and resumes an interrupted download when you run the same command again. `./download_model.sh --help` lists every target.

<details>
<summary>File sizes and SHA-256</summary>

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-Q4.gguf` | 177,280,286,720 | `680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a` |
| `Qwen3.8-Flash-Next-Q2.gguf` | 147,207,127,040 | `b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9` |
| `mmproj-Qwen3.8-Flash-Next-Q8_0.gguf` | 616,703,104 | `b2e9b5e4a44c107f8867e67dbf09b607fd99ae33c1a97a60a6720aeb252a9dad` |

</details>

## License & Attribution

- **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen, licensed under the **Qwen Community License 1.0** (see [`LICENSE`](./LICENSE)).
- **`Qwen3.8-Flash-Next-Q4.gguf` and `Qwen3.8-Flash-Next-Q2.gguf`:** identical copies (same SHA-256) of the files in [antirez/qwen3.8-flash-next-gguf](https://huggingface.co/antirez/qwen3.8-flash-next-gguf).
- **`mmproj-Qwen3.8-Flash-Next-Q8_0.gguf`:** an identical copy of the file in [ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF).
- **Jucee** is Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
