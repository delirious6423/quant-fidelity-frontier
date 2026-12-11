---
license: apache-2.0
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
- dfly2
- speculative-decoding
- gguf
- jucee
- apple-silicon
- metal
---

# DeepSeek-V4.1-Flash DFly2 Drafter (MXFP4 + Q8_0 Attention GGUF for Jucee)

> **This drafter runs inside [Jucee](https://jucee.ai)**, a free, open-source Mac app that runs large models on one Mac or on several Macs together.
>
> **Install** on an Apple Silicon Mac with macOS 15 or later: `curl -fsSL https://jucee.ai/install.sh | sh`, or download the DMG from [GitHub Releases](https://github.com/bitnautlabs/jucee/releases/latest). There is nothing else to install: no Xcode Command Line Tools, Homebrew, Python or `hf` CLI. Source: [github.com/bitnautlabs/jucee](https://github.com/bitnautlabs/jucee).
>
> When you download [DeepSeek V4.1 Flash](https://huggingface.co/jucee/DeepSeek-V4.1-Flash-GGUF) in **Models → Downloads**, Jucee fetches this drafter with it and turns it on.

Quantized GGUF conversion of [AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6) for [Jucee](https://jucee.ai).

## Model Details

- **Source checkpoint:** [AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6) (Tencent AngelSpec, [arXiv:2611.34776](https://arxiv.org/abs/2611.34776))
- **Target model:** [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- **File:** `DeepSeek-V4.1-Flash-DFly2-MXFP4-AttnQ8.gguf` (7.53 GiB / 8,089,815,872 bytes), download target `ds41f-dfly2`
- **SHA-256:** `f00d475c93a5f1ca9f9e7df647c3c2d01e3d2eb488296f31fa019c908972b499`
- **Architecture:** 3 sparse MoE draft layers (128 routed experts, 3 active, 1 shared expert, mHC-4 residual streams), paired with target latent-MQA layers `[28, 32, 36]` (sliding-window + sparse top-512 compressed KV sharing), block size 6, `slot0` MTP hidden fusion + gated attentive hidden correction, zero drafter KV cache, zero drafter prefill.
- **Quantization:** `MXFP4` routed experts (losslessly repacked from upstream FP4 E2M1 + E8M0), `Q8_0` attention / shared-expert / correction projections, `F16` mHC projections, `F32` norms / routers / sinks / biases (`93` tensors).
- **Reproducible recipe:** [`recipes/dsv41-dfly2/dsv41-dfly2.sh`](https://github.com/bitnautlabs/jucee/blob/main/recipes/dsv41-dfly2/dsv41-dfly2.sh) (`ds4/gguf-tools/dsv41_dfly2_convert.py`).

DFly2 is lossless speculative decoding: the target model verifies every drafted token (exact greedy match and exact rejection sampling).

## Command line (source checkout)

The app does this for you. To fetch the same file from a clone of the [Jucee source](https://github.com/bitnautlabs/jucee) instead:

```sh
git clone https://github.com/bitnautlabs/jucee.git
cd jucee/ds4
./download_model.sh ds41f-dfly2 --dir ~/Models
```

`--dir` is optional: without it the file goes to `ds4/gguf`, and a relative path is taken from the `ds4` folder. The script checks the file against its pinned size and SHA-256 and resumes an interrupted download when you run the same command again.

## License & Attribution

- **Drafter:** original DFly2 checkpoint by [AngelSlim/DS-V4.1-Flash-DFly2-B6](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6) (Tencent AngelSpec), licensed under **Apache 2.0** (see [`LICENSE`](./LICENSE)).
- **Target base model:** [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (MIT).
- **Jucee** is Apache 2.0. Jucee is a trademark of Bitnaut, LLC.
