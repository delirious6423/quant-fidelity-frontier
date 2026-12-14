---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: mit
pipeline_tag: image-text-to-text
tags:
- flare
- mxfp4
- csf
- tensor-parallel
- unified-core
- tp3
- tp4
- gb10
- gb202
---

# DeepSeek V4.1 Flash 1017 for Flare

This repository publishes signed **Flare** runtime packages for
**DeepSeek V4.1 Flash 1017**, prepared for **3-GPU (`TP=3`) and 4-GPU (`TP=4`)**
tensor-parallel serving. Flare is a native Rust inference runtime. Each package
revision contains prepared weights, compiled kernels, captured execution graphs
and signed package metadata. Transformers, vLLM, SGLang and llama.cpp cannot
load this format.

The model handles text and images, accepts up to **1,048,576 tokens** per
request, and serves an OpenAI-compatible API under the model name
`DeepSeek-V4.1-Flash`.

## About Flare

Flare is [NVIDIA's open-source inference runtime](https://github.com/NVIDIA/flare-local-inference)
for local DGX and GPU systems. It is written in Rust and serves prepared,
signed packages directly on the GPU using precompiled kernels and captured
execution graphs, with no Python and no runtime compilation. It supports
tensor-parallel serving across multiple GPUs or hosts through Orbit, verifies
publisher signatures before loading, and exposes an OpenAI-compatible API. The
same packages run from a container image or from the `flare` executable
installed through the signed APT repository.

## The weights

The packages are built from
[`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017),
a mixture-of-experts text and image model released under the **MIT license**.
The checkpoint has 40 layers, hidden width 5,120, 64 attention heads, 384 routed
experts plus one shared expert, top-6 routing, 129,280 vocabulary entries, a
1,048,576-token context window, and three MTP draft layers. It stores MXFP4
expert weights with 32×32 blocks and E8M0 scales.

Flare prepares the checkpoint for each platform:

- **`gb202` (Unified `TP=3 + TP=4` Core, `LCM=12`, `481.3 GiB`)** keeps the
  checkpoint's losslessly compressed inline CSF expert scales and shares
  canonical `LCM=12` weight shards across both `gb202-tp4` (4× 96 GB, `C=64`,
  `21.96M` KV tokens, `89.1K` server prefill, `4,420 tok/s` `C=64` burst) and
  `gb202-tp3` (3× 96 GB, `C=16`, **`16,896`-token** prefill chunks, **`2.31M`
  KV tokens** fitting **`128K × C=16`** natively at `1,894 tok/s`, `67.6K`
  server prefill) in **one single signed package** — 100% compatible with
  unmodified `ghcr.io/local-inference-lab/flare:release` (`v0.7.4`).
- **`gb10`** also keeps inline CSF expert scales alongside SM121 `.cs`
  weight-streamed heads and overlapped RoCEv2 row-shard collectives.

Every revision is a signed, self-contained package: a `model.safetensors`
metadata primary, content-addressed companion files, and `publisher.json`. Keep
the primary, every companion and `publisher.json` together under their original
names. Do not mix files across revisions.

## Pick a platform

| Revision | Hardware | Deployments | Package | Platform setup |
| --- | --- | --- | --- | --- |
| `gb202` | Linux x86-64; **3× or 4× RTX PRO 6000 Blackwell 96 GB (SM120)** on one host | `gb202-tp4` (4× GPU, `C=64`, `21.96M` KV) + `gb202-tp3` (3× GPU, `C=16`, `2.31M` KV, `128K×C=16`) | ~481 GiB | [gb202 setup](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb202/README.md) |
| `gb10` | 4× DGX Spark (GB10, SM121) across four hosts | `gb10-tp4` | ~490 GB | [gb10 setup](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb10/README.md) |

### Fewer GPUs (1×–3× 96 GB) or Tiered MoE Offload?

If you want to run DeepSeek-V4.1-Flash-1017 on **1× or 2× 96 GB SM120 GPUs** — or
want **tiered CPU-RAM MoE offload** (including zero-NVMe-thrash disjoint RAM
placement on 128–192 GiB RAM workstations and huge KV budgets up to `28.7M`
tokens) — see our companion QAD-v5 Hybrid TrellisMX unified cores:

- **[3.00 bpw Hybrid TrellisMX (Unified `TP=1 / TP=2 / TP=3` + Offload)](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-3.00bpw-FLARE)** — 3× GPU resident (`20.45M` KV, `51.4K` prefill, `2,104–2,166 tok/s` `C=32`) + `TP=3-pool` (`28.69M` KV @ `60G`) + `TP=2-pool` (`15.18M` KV @ `68G`, `8.13M–8.27M` KV & `0 GB` MoE NVMe on 128–192 GB RAM rigs!) + `TP=1-pool` (`5.80M` KV @ `68G`).
- **[2.35 bpw Hybrid TrellisMX (Unified `TP=1 / TP=2` + Offload)](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE)** — 2× GPU resident (`7.03M` KV, `31.8K` prefill, `1,123–1,144 tok/s` `C=16`) + `TP=2-pool` (`25.72M` KV, `1,045 tok/s` `C=16`) + `TP=1-pool` (`11.45M–11.59M` KV, `243 tok/s` `C=16`).

The `main` revision holds this model card, the license and the publisher
profile. Download the revision for your hardware; its README covers
installation, launch (`--tp4` / `--tp3`), storage, benchmarks, and
troubleshooting for that platform.

## Flare fundamentals

### Install Flare

Use one of the two supported installations:

- **Ubuntu or DGX OS:** install the signed `flare-inference` APT package, which
  provides `/usr/bin/flare`. The [gb10 setup](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb10/README.md)
  shows the repository, key and fingerprint.
- **Container:** run `ghcr.io/local-inference-lab/flare:release` with the NVIDIA
  Container Toolkit. The [gb202 setup](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb202/README.md)
  shows the mounts and flags.

Source, guides and the Orbit multi-host reference live in
[`NVIDIA/flare-local-inference`](https://github.com/NVIDIA/flare-local-inference).

### Download and verify

Download with `flare download`, always naming an explicit revision and
`--tensor-parallel 4` or `--tensor-parallel 3` (on `gb202`, Flare downloads only
the shared canonical weights and the selected deployment's executables). Flare
verifies the package signature against `publisher.json`, then asks you to accept
the publisher and the model license. The writable trust store preserves license
acceptance between launches.

### Serve

> **Important for `gb202` (`TP=4` and `TP=3`) on `flare <= v0.7.4`:** Pass `CUDA_DEVICE_MAX_CONNECTIONS=32` (`-e CUDA_DEVICE_MAX_CONNECTIONS=32` in Docker) to prevent SM120 copy-engine/work-queue aliasing across overlapping Layer-0 PCIe DMA collectives. This becomes automatic once [`NVIDIA/hyperflare-inference#961`](https://github.com/NVIDIA/hyperflare-inference/pull/961) ships in `v0.7.5`.

Rank zero serves the OpenAI-compatible API at `/v1`, with health at `/health`;
clients use the model name `DeepSeek-V4.1-Flash`.

The prepared `gb202` deployments share these capabilities:

- **`gb202-tp4` (4× 96 GB):** up to **64 concurrent requests**, **16,384-token**
  prefill chunks, **MTP-7** adaptive verification (`budget 256`), **`21.96M` KV
  tokens (`73.6 GiB`)**, up to **`89.1K` server / `87.5K` client tok/s** cold
  prefill, and **`4,274–4,420 tok/s`** sustained `C=64` decode.
- **`gb202-tp3` (3× 96 GB):** up to **16 concurrent requests**, **`16,896`-token**
  prefill chunks, **MTP-5** adaptive verification (`budget 64`), **`2.31M` KV
  tokens (`5.9 GiB`)** all-resident fitting **`128K × C=16`** natively, **`67.6K`
  server / `66.8K` client tok/s** cold prefill, and **`1,894–1,945 tok/s`**
  sustained `C=16` decode across `0K–128K` context!
- **Text and images** through OpenAI `image_url` items (PNG, JPEG or static
  WebP), with a 4,096-visual-token budget per request (`image_concurrency=4`).
- **Engram embedding tables** held in system RAM (`--embedding-table-storage ram`,
  fastest, `>= 320 GiB` RAM) or read from local NVMe disk
  (`--embedding-table-storage disk`, `~70–150 GiB` RAM).

Concurrency, prefill chunk size and draft-token layout are properties of each
prepared deployment.

## Documentation

- [gb202 setup (`TP=4` & `TP=3`)](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb202/README.md):
  x86-64, 3× or 4× RTX PRO 6000 Blackwell GPUs, Docker & native launch, full benchmarks.
- [gb10 setup](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/blob/gb10/README.md):
  four DGX Sparks, APT install, agents and Orbit.
- [Flare multi-host guide](https://github.com/NVIDIA/flare-local-inference/blob/main/docs/multi-host.md)
  and [Orbit reference](https://github.com/NVIDIA/flare-local-inference/blob/main/docs/orbit.md).

## Acknowledgments

Special thanks to **NVIDIA Hyperflare**, **Luke Alonso**, **[JMNI-Labs](https://github.com/JMNI-labs) / [nero](https://github.com/nero-)**, **[FujitsuPolycom](https://github.com/FujitsuPolycom) (Dooner)**, **[AzallazA](https://github.com/AzallazA)**, **Joshua Cartu**, **Martin Vit**, and the **Local Inference Lab** community for kernel, collective, and recipe engineering across `SM120` (`GB202`) and `SM121` (`GB10`).
