---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: mit
library_name: flare
pipeline_tag: image-text-to-text
tags:
- flare
- mxfp4
- csf-expert-scales
- deepseek
- gb10
- dgx-spark
- tensor-parallel
---

# DeepSeek V4.1 Flash 1017 for Flare

This repository publishes a community-signed **Flare** TP4 runtime core for
[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
(`1bae0e1088993b9b82de08f59de5be5a34e42170`) targeting **four NVIDIA DGX Sparks**
(`GB10` / `SM121`) over dual-rail 200 Gb/s ConnectX-7 RoCEv2.

Flare is a native Rust inference runtime that executes precompiled CUDA kernels
and captured execution graphs directly on the GPU — no Python, no model
conversion, and no runtime compilation. Transformers, vLLM, SGLang, and
llama.cpp cannot load this format.

## Available Revisions

| Revision | Target Hardware | TP | Capabilities | Details |
|---|---|---:|---|---|
| **[`gb10`](https://huggingface.co/kyonjova/DeepSeek-V4.1-Flash-1017-FLARE/tree/gb10)** | 4× NVIDIA DGX Spark (`SM121` / `GB10`) | 4 | Text + Vision, `C=32`, `1,048,576` max context, `MTP D=7` adaptive, `CSF` scales, row-sharded prefill & attention | [gb10 README](https://huggingface.co/kyonjova/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb10/README.md) |

> **Universal RoCEv2 core (`--roce-chain` export):** The `gb10` revision uses
> mesh-compatible collectives so the exact same signed core runs on **switched
> 200 Gb/s RoCEv2 clusters**, **switchless `--roce-ring --roce-proxy` rings**,
> and **ConnectX-7 hardware-hairpin `--roce-ring` rings**.

## Quick Start (`gb10`)

```sh
package_path=$(flare download kyonjova/DeepSeek-V4.1-Flash-1017-FLARE --revision gb10)

# Switched 200 Gb/s RoCEv2 cluster (omit --roce-ring --roce-proxy)
# Switchless 4-Spark ring (keep --roce-ring --roce-proxy):
flare orbit run "spark1:${package_path}" \
  --cluster sparks --name ds41f \
  --served-model-name DeepSeek-V4.1-Flash-1017 \
  --roce-ring --roce-proxy --detach \
  --max-concurrency 32 \
  --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --embedding-table-storage disk --embedding-table-resident-scales \
  --embedding-table-cache-size 22GiB --embedding-table-workers 4 \
  --scheduler-checkpoint-extra-work-fraction 0.05 \
  --memory-limit=-8GiB \
  --host 0.0.0.0 --port 8000
```

See the [`gb10` model card](https://huggingface.co/kyonjova/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb10/README.md)
for full prerequisites, measured benchmarks, KV cache sizing, and reproduction flags.

## Publisher Verification

This repository includes `publisher.json` at the root of `main`. Flare verifies
the Ed25519 signature against `publisher.json` on download/load and prompts you
to review and accept the `kyonjova` publisher namespace and MIT license on first
use.

## Credits

- **Base model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT License)
- **Runtime & recipes:** [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) and [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
- **Official reference build:** [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE)
