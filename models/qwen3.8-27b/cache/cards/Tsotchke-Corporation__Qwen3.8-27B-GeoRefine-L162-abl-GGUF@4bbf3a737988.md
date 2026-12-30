---
license: apache-2.0
base_model:
- huihui-ai/Huihui-Qwen3.8-27B-abliterated
- Qwen/Qwen3.8-27B
tags:
- georefine
- gguf
- experimental
- lm-studio
- ollama
- llama-cpp
- qwen3.8
- qwen3.8-27b
- abliterated
- uncensored
- conversational
- coding
- reasoning
- selenite
library_name: gguf
pipeline_tag: text-generation
language:
- en
- zh
- multilingual
base_model_relation: quantized
---

# GeoRefine Archive — Qwen3.8-27B L162-abl GGUF (`15.13 GiB`, Uncertified)

<p align="left">
  <img src="https://img.shields.io/badge/Size-15.13%20GiB%20%28GGUF%29-0ea5e9?style=flat-square" alt="Size: 15.13 GiB (GGUF)" />
  <img src="https://img.shields.io/badge/Tier-Archive%20%C2%B7%20Uncertified-f59e0b?style=flat-square" alt="Tier: Archive · Uncertified" />
  <img src="https://img.shields.io/badge/Runtime-GGUF%20%28llama.cpp%20%7C%20Ollama%29-6366f1?style=flat-square" alt="Runtime: GGUF (llama.cpp | Ollama)" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-64748b?style=flat-square" alt="License: Apache 2.0" />
</p>

Archived experimental mixed-precision GGUF (`16,249,419,840` bytes, `Q4_K` floor + `Q8_0` K/V & SSM + `Q6_K` embed/output) derived from [`huihui-ai/Huihui-Qwen3.8-27B-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated). **Experimental and uncertified.** For current certified Selenite Qwen3.8-27B abliterated releases, see **[Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet)** and **[Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear)**.

**[Can I run it?](#can-i-run-it) · [Artifact Identity](#artifact-identity) · [Provenance & Limits](#provenance-and-limits) · [Selenite Lineup](#the-selenite-lineup)**

---

## Can I Run It?

| Requirement | Status / Configuration | Notes |
| :--- | :--- | :--- |
| **Certification Status** | **Experimental / Uncertified** | Artifact SHA-256 identity **PASS**; behavioral, SAE, and runtime qualification **UNTESTED** |
| **Disk Footprint** | **`15.13 GiB`** (`16,249,419,840` bytes, 866 tensors, GGUF v3) | Verify locally with `python3 verify_artifact.py` |
| **Runtime** | GGUF v3 (`llama.cpp` / LM Studio / Ollama — runtime qualification untested) | For current certified Selenite releases, use `pip install -U "georefine-runtime>=3.9.0"` |

---

Parent model: huihui-ai/Huihui-Qwen3.8-27B-abliterated
Parent revision: 739e3c5b89849f6c238ce1e5b70008612ae42cdd
Parent license: apache-2.0
Candidate status: candidate
Certification status: uncertified
Primary weight SHA-256: `191cd8fea54421e402c25d540d90358d27e5678ce8b4f73643d91111cbc223fd`

This repository packages an existing, lossy mixed-precision quantization of [`huihui-ai/Huihui-Qwen3.8-27B-abliterated`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated), pinned to commit `739e3c5b89849f6c238ce1e5b70008612ae42cdd`. It is **experimental and uncertified**. Complete behavioral and runtime certification are not established.

## Artifact identity

| Field | Value |
|---|---|
| Canonical file | `Qwen3.8-27B-GeoRefine-L162-abl-MIXED-Q4_K_M_CUSTOM.gguf` |
| Source file | `L162-abl.gguf` |
| Size | 16,249,419,840 bytes |
| SHA-256 | `191cd8fea54421e402c25d540d90358d27e5678ce8b4f73643d91111cbc223fd` |
| Identity evidence | Fresh full-file SHA-256 recorded by the read-only mesh identity receipt on `old-donkey` |
| Tensor descriptors | 866 tensors; GGUF v3; 51 metadata entries; 32-byte alignment |
| Most frequent quantized type by tensor count | `Q4_K` (F32 tensors excluded from this designation) |

Type counts from the GGUF header: `F32` 360, `Q4_K` 351, `Q8_0` 128, `Q5_K` 25, `Q6_K` 2. The model uses a custom mixed tensor layout. `Q4_K_M_CUSTOM` is a Hub-discoverable Q4_K mixed-family filename label for the L162 policy, not a claim that the standard llama.cpp Q4_K_M allocation recipe was used. The exact tensor formats and policy above are authoritative.

The original GGUF header retains `general.file_type = 7` (Q8_0), which does not describe the final tensor mix. The filename correction preserves the existing artifact bytes; it does not change that inherited header value.

## Provenance and limits

- Parent: `huihui-ai/Huihui-Qwen3.8-27B-abliterated@739e3c5b89849f6c238ce1e5b70008612ae42cdd`. The small `config.json`, `generation_config.json`, `tokenizer_config.json`, and `chat_template.jinja` files are pinned sidecars from that revision. GGUF tokenizer metadata is embedded in the weight artifact; large upstream tokenizer vocab files are not bundled here.
- Transformation: GeoRefine L162 (Q4_K floor; attention K/V and SSM alpha/beta Q8_0; token embedding/output Q6_K)
- Calibration: The historical stock Qwen3.8-27B imatrix SHA-256 0405bcb37a6ab0b7bb94ccb98d0fb4d8e87fd53daf9750eb4bb331aceabbc7a3 was reused for the abliterated parent in v1; fresh parent imatrix is v2. This artifact uses the v1 stock-matrix calibration.
- Historical L162 numerical proxy receipts are not capability PASS verdicts. The one-prompt CPU arithmetic match is only a sanity check.
- No complete capability evaluation is established. The historical one-prompt CPU arithmetic check is narrow sanity evidence only; it does not establish general behavior.
- Quality gates: artifact identity **PASS** (source-host full-file digest); behavioral quality **UNTESTED**; SAE certification **UNTESTED**; runtime qualification **UNTESTED**. No behavioral PASS is claimed.
- The header-only inspection read tensor names, shapes, types, and offsets, never tensor payload bytes. The supplied identity receipt verified the full artifact separately.

Use `python3 verify_artifact.py` next to the GGUF to check exact byte count and SHA-256 with an 8 MiB streaming buffer. Download the GGUF and verifier from this repository into the same directory before running the check.

See `artifact-manifest.json` for machine-readable identity, tensor type counts, parent pin, sidecar digests, status, and limitations. `NOTICE` records the upstream attribution and declared license.

---

## The Selenite Lineup

Tsotchke Corporation publishes compressed checkpoints across three tiers (`Clear`, `Facet`, `Focal`) with zero engine lock-in:

| Model | Tier | Format | Disk / Resident Size | Target Hardware | Guarantee |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **[Selenite-Qwen3.8-27B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Clear)** | Clear | `BCTX v2` | `36.31 GB` (`1.53×`) | 48–96 GB GPU | Bit-exact BF16 (`0` bit flips) |
| **[Selenite-Qwen3.8-27B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Clear)** | Clear (MPOA) | `BCTX v2` | `35.84 GB` (`1.53×`) | 48–96 GB GPU | Bit-exact BF16 (`7/100` refusals, `0.161` KL) |
| **[Selenite-Qwen3.8-27B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Facet)** | Facet | `.glcu` (`BW16`) | `20.94 GB` (`~17.1 GB` Low-VRAM) | 1× 24 GB GPU | Certified lossless (`63/63` SAE `>= 0.975`) |
| **[Selenite-Qwen3.8-27B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Abliterated-Facet)** | Facet (MPOA) | `.glcu` (`BW16`) | `20.22 GB` (`~17.1 GB` Low-VRAM) | 1× 24 GB GPU | Barnes-Wall Λ₁₆ (`0.9995` cos, `7/100` refusals) |
| **Selenite-Qwen3.8-27B-Focal** *(staged)* | Focal | `Focal-E8` | `7.74 GiB` (`2.43 bpw`) | 16–24 GB+ GPU | Sub-8 GiB VLM + bit-exact BF16 vision |
| **[Selenite-Qwen4-35B-A3B-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear)** | Clear | `BCTX v2` | `74.55 GB` (`1.52×`) | 1× 96 GB GPU | Bit-exact BF16 (`0` bit flips, `1,466/1,466` tensors) |
| **[Selenite-Qwen4-35B-A3B-Abliterated-Clear](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Clear)** | Clear (Heretic) | `BCTX v2` | `74.55 GB` (`1.52×`) | 1× 96 GB GPU | Bit-exact BF16 (`0/100` refusals, `0.1727` KL) |
| **[Selenite-Qwen4-35B-A3B-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Facet)** | Facet | `BW16-Pack6` + `.glcu` | `32.09 GiB` live GPU VRAM | 1× 48 GB GPU / 64 GB Mac | Certified lossless (`KL = 0.0163`, `0 GiB` PLE) |
| **[Selenite-Qwen4-35B-A3B-Abliterated-Facet](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Abliterated-Facet)** | Facet (Heretic) | `BW16-Pack6` + `.glcu` | `32.09 GiB` live GPU VRAM | 1× 48 GB GPU / 64 GB Mac | Certified lossless (`KL = 0.0176`, `0/20` refusals) |

**Collections:** [Selenite-Qwen3.8-27B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6) · [Selenite-Qwen4-35B-A3B](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7) · [Selenite Clear](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056) · [Selenite Facet](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0) · [GGUF Archive](https://huggingface.co/collections/Tsotchke-Corporation/format-gguf-lm-studio-ollama-llamacpp-6b21835286cb4d99dc1c4904)

---

## Feedback & Community

Have hardware results, serving throughput numbers, or questions running this checkpoint? Open a thread in **Discussions** on [`Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-L162-abl-GGUF`](https://huggingface.co/Tsotchke-Corporation/Qwen3.8-27B-GeoRefine-L162-abl-GGUF/discussions) — community hardware reports directly inform our runtime support matrix.

- **Runtime & Source:** ⭐ [`Tsotchke-Corporation/GeoRefine`](https://github.com/Tsotchke-Corporation/GeoRefine) · [`georefine-runtime>=3.9.0` on PyPI](https://pypi.org/project/georefine-runtime/)
- **Organization:** [Tsotchke Corporation](https://tsotchke.org)
- **License:** Apache 2.0 (inherited from upstream parent; see `NOTICE`)
