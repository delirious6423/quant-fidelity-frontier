---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
pipeline_tag: image-text-to-text
tags:
  - gguf
  - gemma4
  - qat
  - estate-mirror
---

# gemma-4-26B-A4B-it-qat-q4_0 — estate mirror

Estate mirror of the official Google QAT Q4_0 GGUF build of Gemma 4 26B A4B (instruction-tuned). Held locally as an estate model holding; mirrored here for off-box redundancy under the estate's public-upload rule.

## Provenance

- File: `gemma-4-26B_q4_0-it.gguf` — 14,439,363,584 bytes, sha256 `3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d`.
- Byte-identical to the file of the same name in the upstream repo [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) (LFS sha256 match, verified 2026-12-11). The quantisation source is Google itself, not a third-party build.
- Base model: [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) (per the GGUF `general.base_model.0.repo_url`).
- The upstream repo's separate mmproj vision file is not part of this holding and is not mirrored here.

## Artefact facts (from the GGUF header)

- Architecture `gemma4`, GGUF v3, 658 tensors; 30 layers; context length 262,144; embedding length 2,816; 128 experts, 8 used per token.
- Quantisation: QAT Q4_0 (`general.file_type` 2, `general.quantization_version` 2).

## Licence — exactly as evidenced

- GGUF metadata `general.license` = `apache-2.0`; `general.license.link` = https://ai.google.dev/gemma/docs/gemma_4_license
- The upstream base-model and QAT-GGUF repos both declare `apache-2.0` in their cards. No licence claim beyond that evidence is made here.

## Intake

- Estate intake scan: gguf-radar verdict CLEAN (exit 0) on 2026-12-11, before upload.
