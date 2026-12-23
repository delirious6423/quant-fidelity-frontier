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

- `IQ3_XXS`
- `Q3_K_XL`
- `Q5_K_XL`
- `BF16`

Use a GGUF-compatible inference runtime that supports this model architecture and the specific quantization type. Check the runtime's current documentation for supported model families and launch options.

### MLX

- `IQ3_XXS`
- `Q3_K_XL`
- `Q5_K_XL`
- `BF16`

Use an MLX-compatible loader or inference application that supports the published model representation. Confirm the exact conversion and loading requirements against the files in this repository.

## Loading instructions

No fixed launch command is included because the exact filenames, directory layout, tokenizer/configuration packaging, and supported runtime versions for this specific build have not been independently verified. Use the instructions shipped with the release and the documentation for your chosen runtime.

## Benchmarks

No benchmark results are included for this exact build. Performance depends on hardware, runtime implementation, quantization, context length, batch settings, and workload. Avoid comparing results unless the test conditions are equivalent and documented.

## Uncensored model note

This build is identified as **uncensored**. Generated outputs can still be inaccurate, misleading, or unsafe. Verify information before relying on it, particularly in high-impact or automated use cases, and follow applicable laws and platform policies.

---

<p align="center">
  <sub>Qwen 3.8 Flash Next 177B Uncensored • GGUF &amp; MLX</sub>
</p>
