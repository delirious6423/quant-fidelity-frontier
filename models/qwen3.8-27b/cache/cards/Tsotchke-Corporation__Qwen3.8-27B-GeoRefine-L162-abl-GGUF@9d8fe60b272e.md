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

# Qwen3.8-27B-GeoRefine-L162-abl-MIXED-Q4_K_M_CUSTOM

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

## Explore the Full Selenite Lossless Series by Tsotchke Corporation

- **[Selenite-Qwen4-35B-A3B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen4-35b-a3b-6b21835578928de6f579d9d7)** — 100% bit-exact BF16 Clear & Heretic Abliterated (`0/100` refusals, `KL = 0.1727`, all `31` MTP heads preserved, fits 1× 96 GB GPU)
- **[Selenite-Qwen3.8-27B Collection](https://huggingface.co/collections/Tsotchke-Corporation/selenite-qwen38-27b-6b2183548286e6dede91dad6)** — Bit-Exact Clear + SAE-Certified Lossless Facet (`BW16-Pack6`, `48+ tok/s` on 1× 24 GB GPU w/ `MTP=3`)
- **[Selenite Clear — Bit-Exact Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-clear-bit-exact-lossless-6b218353034ac9b7321ed056)** · **[Selenite Facet — Certified Lossless](https://huggingface.co/collections/Tsotchke-Corporation/selenite-facet-certified-lossless-6b2183537564a803f36f1af0)**
