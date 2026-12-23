---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- ollama
- qwen3.8
- stiefel-manifold
- polydim
- einsof-ii
- base-model-conversion
---

# EINSOF-II Qwen3.8-27B (GGUF Q4_K_M — Base Model Conversion)

> **Honesty & Provenance Notice (2026-12-23):** This GGUF binary (`einsof2-qwen3.8-27b-stiefel.Q4_K_M.gguf`, 16.2 GB) is a **direct quantization of the base model `Qwen/Qwen3.8-27B` WITHOUT `PeftModel.merge_and_unload`**. No fine-tuned Stiefel LoRA weights are merged into this binary. The included `Modelfile` provides system-prompt framing only.

- **Actual Base Model:** `Qwen/Qwen3.8-27B` (unmerged base weights)
- **Quantization:** `Q4_K_M` (`einsof2-qwen3.8-27b-stiefel.Q4_K_M.gguf`, 15.84 GiB)
- **Merged LoRA Adapter:** **None**
- **Hardware:** Converted on Kaggle Dual T4 ($0 USD), `elapsed=3175.6s`
- **Local Serving Note:** Requires >=20 GB RAM/VRAM; not served free via HF Serverless Inference (`inferenceProviderMapping={}`).
- **Affiliation:** Independent Research / POLYDIM-EinsofOS Research Initiative (Ariel García Traba).
