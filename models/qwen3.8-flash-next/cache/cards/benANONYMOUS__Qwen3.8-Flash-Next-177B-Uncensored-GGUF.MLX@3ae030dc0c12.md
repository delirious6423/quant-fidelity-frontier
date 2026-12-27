---
library_name: transformers
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-Flash-Next
tags:
- abliterated
- uncensored
- huihui
- qwen3
- unsloth
- llama.cpp
- qwen3_8
- moe
- gsq
- rco
- reasoning
- efficient-thinking
- token-efficient
- post-training
- Strata
---


<p align="center">
  <img src="assets/banner.png" alt="Qwen 3.8 Flash Next 177B Uncensored banner" width="100%">
</p>

<h1 align="center">
  
[![Qwen 3.8](https://img.shields.io/badge/Qwen-3.8-6950EF?style=flat&logo=qwen&logoColor=white)](https://huggingface.co/)
![GGUF](https://img.shields.io/badge/GGUF-555555?style=flat&logo=ollama&logoColor=white)
![MLX](https://img.shields.io/badge/MLX-777777?style=flat&logo=apple&logoColor=white)
[![Discord](https://img.shields.io/badge/Discord-Join%20Community-5865F2?style=flat&logo=discord&logoColor=white)](https://discord.gg/nW6XkHmd3W)
[![YouTube](https://img.shields.io/badge/YouTube-Subscribe-FF0000?style=flat&logo=youtube&logoColor=white)](https://www.youtube.com/@frozennorthproductions)

Qwen 3.8 Flash Next 177B Uncensored</h1>

<p align="center">
  <img src="assets/feature-badges.png" alt="Model highlights" width="100%">
</p>

A community model build distributed in **GGUF** and **MLX** formats, under the name **Qwen 3.8 Flash Next 177B Uncensored**.

## RAM/VRAM requirements

| File | Weights on disk | Min. resident (VRAM+RAM)* | Recommended total (VRAM+RAM)† |
|---|---:|---:|---:|
| MLX 3-bit (`mlx3/model.safetensors`) | 81.6 GB | 81.6 GB | 128 GB |
| GGUF IQ1_M (`qwen3.8-flash-next-177b-uncensored-iq1_m.gguf`) | 82.8 GB | 82.8 GB | 128 GB |
| GGUF IQ3_M (`qwen3.8-flash-next-177b-uncensored-iq3_m.gguf`) | 85.0 GB | 85.0 GB | 128 GB |
| GGUF Q3_K_XL (`qwen3.8-flash-next-177b-uncensored-q3_k_xl.gguf`) | 93.1 GB | 93.1 GB | 128 GB |
| MLX 5-bit (`mlx5/model.safetensors`) | 125.8 GB | 125.8 GB | 192 GB |
| GGUF Q5_K_XL (`qwen3.8-flash-next-177b-uncensored-q5_k_xl.gguf`) | 127.0 GB | 127.0 GB | 192 GB |
| GGUF BF16 (`qwen3.8-flash-next-177b-uncensored-bf16.gguf`) | 354.0 GB | 354.0 GB | 512 GB |

\* *Min. resident* is the weight file alone (short context, nothing else running). † *Recommended total* adds ~25% headroom for runtime buffers and KV / compute cache, rounded up to a common hardware tier; longer contexts and batching need more. Totals are **VRAM + system RAM combined**: for GGUF you may split resident weights between VRAM and RAM (e.g. `llama.cpp -ngl`), so a 32 GB recommended tier can be, for example, 16 GB VRAM + 16 GB RAM — or 32 GB VRAM if fully offloaded. For MLX on Apple Silicon there is no separate VRAM: the total is unified RAM. Leave additional memory for the OS and other apps.

Vision use additionally loads the projector (`mmproj-qwen3.8-flash-next-177b-uncensored-bf16.gguf`, 0.9 GB).

The Strata packs in this repository are the exception: they are built for tiered VRAM + RAM + NVMe placement and do **not** need to be fully resident — see "Repository layout: two copies (stock / Strata)" below. The table above is the fully-resident (stock GGUF / MLX) requirement.

## Model overview

| Field | Details |
|---|---|
| Model name | Qwen 3.8 Flash Next 177B Uncensored |
| Model family | Qwen3.8 Flash Next (as named for this build) |
| Parameter designation | 177B (as named for this build) |
| Distribution formats | GGUF and MLX |
| Quantization targets | IQ3_XXS, Q3_K_XL, Q5_K_XL, BF16 |
| Build description | Uncensored |

The model name and parameter designation above reflect the identity supplied for this build. For exact architecture, active-parameter count, context length, tokenizer details, and runtime compatibility, consult the configuration and tokenizer files included with the actual checkpoint.

## Workflow illustration

<p align="center">
  <img src="assets/architecture.png" alt="Conceptual model workflow" width="100%">
</p>

This is a high-level workflow illustration, not a verified layer-by-layer architecture diagram.

## Quantization options

The following four variants are the requested targets for both GGUF and MLX. Check the repository's actual file list to confirm which variants have been uploaded.

<p align="center">
  <img src="assets/quantization.png" alt="Quantization options" width="100%">
</p>

### GGUF

- `iq1_m` (strict 1/3/5 hybrid, see layout above) and `iq3_m` (strict 1/3/5 hybrid)
- `iq3_xxs` (earlier dynamic build)
- `q3_k_xl`
- `q5_k_xl`
- `bf16`

Use a GGUF-compatible inference runtime that supports this model architecture and the specific quantization type. Check the runtime's current documentation for supported model families and launch options.

### MLX

- `iq3_xxs`
- `q3_k_xl`
- `q5_k_xl`
- `bf16`

Use an MLX-compatible loader or inference application that supports the published model representation. Confirm the exact conversion and loading requirements against the files in this repository.

## Repository layout: two copies (stock / Strata)

The `iq1_m` and `iq3_m` GGUFs are strict 1/3/5-class hybrids of the BF16 model (176,943,899,520 parameters), built with llama.cpp from the BF16 file in this repo using its imatrix: IQ1_M or IQ3_XXS gate/up experts, protected down experts and small tensors at Q3/Q5, token embedding at IQ3_S and output at Q5_K. Shape-forced exceptions, all documented: down experts and the down shared expert are IQ4_NL (their 640-column shape cannot take a 256-block type), the PLE (n-gram) table is Q4_0 in the stock files (its 160-column shape admits only 32-block types), `ple_conv1d` is F16, and one layer's `ple_key` is IQ3_S (Strata native-dense eligibility). 1-D norms/routers are F32 copies.

| Copy | Contents |
|---|---|
| **Root (stock GGUF)** | `qwen3.8-flash-next-177b-uncensored-iq1_m.gguf` (71.4 GB, 3.23 bpw effective) and `-iq3_m.gguf` (85.0 GB, 3.84 bpw) — single files with the PLE embedded, for llama.cpp. Earlier `iq1_m` builds and the older `iq3_xxs`/`q3_k_xl`/`q5_k_xl` files remain in the repo. |
| **`strata/`** | Ready `pack/` dirs (Strata iq_pack format), shared Engram file `engram/qwen3.8-flash-next-177b-engram-q8_0.gguf_file` (54.4 GB), BF16 mmproj in `vision/`, and the same `expert-profile.bin` per model. |

Strata usage (generate mode, `--spec` uses suffix drafting — this GGUF ships no NextN/MTP block, so serve-mode MTP drafting packs cannot be built from it):

```
strata --pack strata/iq1_m/pack --native <trunk GGUF> \
  --ple-gguf strata/engram/qwen3.8-flash-next-177b-engram-q8_0.gguf_file \
  --expert-profile strata/iq1_m/expert-profile.bin --spec 2 --prefill 4096 \
  --expert-cache auto --max-context 16384 --max-new 128 --kv int8 --ple-io mmap \
  --tokens-file <token-ids-file>
```

The packs reference a PLE-free trunk GGUF as their `--native` shard.

## Loading instructions

No fixed launch command is included because the exact filenames, directory layout, tokenizer/configuration packaging, and supported runtime versions for this specific build have not been independently verified. Use the instructions shipped with the release and the documentation for your chosen runtime.

## Benchmarks

Measured 2026-12-22 on the build hardware: AMD Ryzen 9 5950X (16c/32t), 121 GiB RAM, AMD Radeon RX 6800 XT 16 GB (gfx1030, ROCm/HIP), Ubuntu 26.04.1 LTS (kernel 7.0.0-43), model files on a 2x Seagate 16 TB HDD ZFS mirror (`/mnt/tank`), system disk Samsung 970 EVO Plus 1 TB NVMe. Workload: 836-token prompt, 128 tokens generated, greedy, KV int8, generate mode with `--spec 2` (suffix drafting; no MTP block in this GGUF). Qwen3.8's expert working set (40-50 GB) far exceeds the 16 GB VRAM, so decode is expert-streaming bound from the HDD mirror; numbers move substantially with page-cache state, reported as observed ranges.

| Build | Engine | Prefill | Decode |
|---|---|---:|---:|
| IQ1_M | Strata (0.1.84) | 106 tok/s | 6.0 tok/s |
| IQ3_M | Strata (0.1.84) | 136 tok/s | 6.9 tok/s |

All outputs were coherent, correct completions for an iterative-Fibonacci coding prompt. On NVMe or with more VRAM these streaming-bound numbers will be higher.

## Uncensored model note

This build is identified as **uncensored**. Generated outputs can still be inaccurate, misleading, or unsafe. Verify information before relying on it, particularly in high-impact or automated use cases, and follow applicable laws and platform policies.

---

<p align="center">
  <sub>Qwen 3.8 Flash Next 177B Uncensored • GGUF &amp; MLX</sub>
</p>
