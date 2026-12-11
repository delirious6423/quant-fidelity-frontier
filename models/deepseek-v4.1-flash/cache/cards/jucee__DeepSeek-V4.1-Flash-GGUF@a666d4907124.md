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

> **Run this model on Apple Silicon with [Jucee](https://jucee.ai)**, a free, open-source Mac app that runs large models on one Mac or on several Macs together.
>
> **Install** on an Apple Silicon Mac with macOS 15 or later: `curl -fsSL https://jucee.ai/install.sh | sh`, or download the DMG from [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest). There is nothing else to install: no Xcode Command Line Tools, Homebrew, Python or `hf` CLI. Source: [github.com/bitnautlabs/jucee](https://github.com/bitnautlabs/jucee).
>
> Then open **Models → Downloads**. Jucee downloads, verifies, joins and launches these files together with the DFly2 drafter and the vision encoder.

## Benchmarks (Jucee v0.1.0)

![DeepSeek V4.1 Flash Benchmarks on Jucee v0.1.0](./benchmarks.png)

Measured on **Mac Studio (M5 Ultra, 256 GB)** and **MacBook Pro (M5 Max, 128 GB)** with **Jucee v0.1.0** (with DFly2) and **DwarfStar (`b3f50180`)**. Cold KV cache, 128 tokens out, Thunderbolt 5 RDMA verified. *dec* is generation speed and *PF* is prompt reading (prefill) speed, both in tokens per second.

| Quant / Mode / Prompt | Jucee v0.1.0 | Comparison |
|---|---|---|
| **Q2 · 1× Mac Studio · 20,319** | **70.2 tok/s** dec · **2,193** PF (**1.6×** PF · **1.2×** dec) | DwarfStar (same GGUF): 57.4 tok/s dec · 1,406 PF |
| **Q2 · 1× Mac Studio · 4K / 16K / 32K** | **68.8 / 70.8 / 71.5 tok/s** dec · **1,860 / 2,339 / 2,769** PF | 152 GiB resident *(Engram streamed from disk)* |
| **MXFP4 (278 GiB) · TB5 Tensor · 16K / 32K** | **64.8 / 50.9 tok/s** dec · **2,209 / 2,446** PF | Asymmetric TB5 RDMA split across Studio + 128 GB MBP |

## Files

"In memory" counts the weights only; context and KV cache come on top. Both quants carry 189 GiB of Engram tables that the engine reads from disk as needed, which is why each downloads more than it loads. Keep the files on a fast local SSD.

| Jucee tier | File | Download | In memory | Recommended memory | Target |
|---|---|---|---|---|---|
| <img src="./tier-pure.svg" width="18" height="18" valign="middle" alt="Pure"> **Pure** · *Full strength* | `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` to `-00009-of-00009.gguf` | 467.15 GiB (9 shards) | 278 GiB | A 256 GB + 128 GB pair (Tensor or Pipeline), 384 GB+ across Macs, or a 512 GB Mac | `ds41f-mxfp4` |
| <img src="./tier-squeezed.svg" width="18" height="18" valign="middle" alt="Squeezed"> **Squeezed** · *Compact* | `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf` | 340.60 GiB | 152 GiB | 256 GB; 128 GB with SSD streaming; or two 128 GB Macs (Tensor) | `ds41f-q2` |
| Vision encoder | `DeepSeek-V4.1-Flash-Vision.gguf` | 0.90 GiB | 0.90 GiB | Loaded beside either tier | `ds41f-vision` |

Jucee joins the 9 MXFP4 shards into `DeepSeek-V4.1-Flash-1017-MXFP4-experts.gguf` after download. Allow another 95 GiB of free disk while they are joined.

## Speculative Decoding

Jucee drafts DeepSeek V4.1 Flash with lossless **DFly2** from [jucee/DeepSeek-V4.1-Flash-DFly2](https://huggingface.co/jucee/DeepSeek-V4.1-Flash-DFly2) (7.53 GiB, built from [AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6), Apache 2.0). The target model verifies every drafted token, so the output is the same as decoding without a drafter.

## Command line (source checkout)

The app does all of this for you. To fetch the same files from a clone of the [Jucee source](https://github.com/bitnautlabs/jucee) instead:

```sh
git clone https://github.com/bitnautlabs/jucee.git
cd jucee/ds4
make ds4-gguf-join                                 # the shard joiner, for the MXFP4 target
./download_model.sh ds41f-mxfp4 --dir ~/Models     # Pure, 9 shards joined into one file
./download_model.sh ds41f-q2 --dir ~/Models        # Squeezed, 340.60 GiB
./download_model.sh ds41f-vision --dir ~/Models    # vision encoder, 0.90 GiB
./download_model.sh ds41f-dfly2 --dir ~/Models     # DFly2 drafter, 7.53 GiB
```

The form is `./download_model.sh <target> [--dir <path>]`. `--dir` is optional: without it the files go to `ds4/gguf`, and a relative path is taken from the `ds4` folder. The script uses `curl` (or the `hf` CLI when it is installed), checks every file against its pinned size and SHA-256, and resumes an interrupted download when you run the same command again. `./download_model.sh --help` lists every target.

Sharded targets are joined into one GGUF by `ds4-gguf-join`. Building it with `make ds4-gguf-join` needs the Xcode Command Line Tools; without it the script falls back to `gguf-tools/gguf_join_split.py`, which needs `python3`. The app ships its own joiner and needs neither.

<details>
<summary>File sizes and SHA-256</summary>

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` | 49,353,784,544 | `636918b09de6253bf41af29f06aac3ceeda220e46379d8a2058ef92c4e433ed8` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00002-of-00009.gguf` | 49,412,635,712 | `b26d3fc1e6ae1be6c52665542f3c1fee6a33791478f26e6cd90b5a75940a9f96` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00003-of-00009.gguf` | 49,582,960,352 | `20c7fe7adb0578336d8a5e5f9eed521aeb88e8c119ba46e0916cdaab28931c80` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00004-of-00009.gguf` | 49,418,206,432 | `67592ba15870c4292a615666adcc2736b53cc345b2cccb1c36710a0a6caf15b4` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00005-of-00009.gguf` | 49,412,829,632 | `ecd04e0aa71bfab8cfe79ea7fef7f35b6be0b6772455139e2081d6ce1dcc18ed` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00006-of-00009.gguf` | 49,257,603,776 | `88214e0cc80fbae578b80c114527e6ce725199684e0b6849475c7d00b3d0f54c` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00007-of-00009.gguf` | 2,406,482,112 | `38939faf3e4258f3ae333f0fa1954ce89515b75ceee90d37bf4ebe5fafe285e6` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00008-of-00009.gguf` | 101,377,628,544 | `a9d1634da2ac57459a64b10b69ddedfadda7dcde0e71ca6e55bea7c293c4a9f0` |
| `DeepSeek-V4.1-Flash-1017-MXFP4-experts-00009-of-00009.gguf` | 101,380,404,256 | `b9832b355288c005da6ef444d02424464dd27f6ebdefeadbec2244264eb65285` |
| `DeepSeek-V4.1-Flash-1017-IQ2_XXS-Q2_K-imatrix.gguf` | 365,713,686,528 | `5296e85ff64b42ecb62c8d0c0c54e1caa07e3df8e93112f2365ebbaed62ce93a` |
| `DeepSeek-V4.1-Flash-Vision.gguf` | 970,555,552 | `cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15` |

</details>

## License & Attribution

- **Base model:** [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) by DeepSeek, licensed under the **MIT License** (see [`LICENSE`](./LICENSE)).
- **GGUF files:** identical copies (same SHA-256) of the weights and vision encoder in [antirez/deepseek-v4.1-flash-gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf).
- **Jucee** is Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
