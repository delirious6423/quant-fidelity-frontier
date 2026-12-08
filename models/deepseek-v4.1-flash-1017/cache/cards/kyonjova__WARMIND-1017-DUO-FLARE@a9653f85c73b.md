---
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- jcartu/WARMIND-1017-Steering-Sidecar
license: mit
library_name: flare
pipeline_tag: image-text-to-text
tags:
- flare
- warmind
- duo
- core-parameters
- per-request-steering
- mxfp4
- csf-expert-scales
- deepseek
- gb10
- dgx-spark
- tensor-parallel
---

# WARMIND-1017-DUO for Flare (4× DGX Spark `gb10`)

One resident TP4 **Flare** runtime core serving **both** unmodified stock
[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(`steering_scale = 0.0`, default) and **WARMIND-1017** (`steering_scale = 1.0`)
**per HTTP request** via Flare's `core_parameters` API, with parameter-salted KV
prefix-cache isolation so steered and unsteered requests can even run
concurrently in the same batch without cross-contaminating KV checkpoints.

WARMIND-1017-DUO does **not** use modified base weights — it is built from
unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1017`
(`1bae0e1088993b9b82de08f59de5be5a34e42170`) plus the standalone `668 KiB`
steering sidecar from
[`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar)
(`warmind-v1.1-orth4c-steering.safetensors`, SHA-256
`68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`).

Flare is a native Rust inference runtime that executes precompiled CUDA kernels
and captured execution graphs directly on the GPU. Transformers, vLLM, SGLang,
and llama.cpp cannot load this format.

## Available Revisions

| Revision | Target Hardware | TP | Capabilities | Details |
|---|---|---:|---|---|
| **[`gb10`](https://huggingface.co/kyonjova/WARMIND-1017-DUO-FLARE/tree/gb10)** | 4× NVIDIA DGX Spark (`SM121` / `GB10`) | 4 | Text + Vision, `C=32`, `1,048,576` max context, `MTP D=7` adaptive, `CSF` scales, fused Triton DUO steering | [gb10 README](https://huggingface.co/kyonjova/WARMIND-1017-DUO-FLARE/blob/gb10/README.md) |

## Per-Request DUO Switching

Pass top-level `"core_parameters": {"steering_scale": ...}` (float in `[0.0, 1.0]`,
default `0.0`) on any `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
or `/v1/messages` request:

- **`0.0` (default):** Stock unmodified `DeepSeek-V4.1-Flash-1017` behavior.
- **`1.0`:** Full `WARMIND-1017` orth4c subspace steering.

See the [`gb10` model card](https://huggingface.co/kyonjova/WARMIND-1017-DUO-FLARE/blob/gb10/README.md)
for full Orbit commands, `curl` examples, measured 4× DGX Spark benchmarks, and
reproduction flags.

## Publisher Verification

This repository includes `publisher.json` at the root of `main`. Flare verifies
the Ed25519 signature against `publisher.json` on download/load and prompts you
to review and accept the `kyonjova` publisher namespace and MIT license on first
use.

## Credits

- **Base model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT License)
- **WARMIND steering sidecar & DUO architecture:** [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) and [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202)
- **Runtime & recipes:** [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) and [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
