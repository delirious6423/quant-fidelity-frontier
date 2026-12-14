---
language:
- en
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
library_name: mlx
pipeline_tag: text-generation
model_name: gemma4-26b-a4b-pa-grpo-v10-mlx-4bit
tags:
- halo-competition
- personal-assistant
- halo
- ft-gemma
- mlx
- 4-bit
---

# bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit

Built for the **White Circle Halo Competition** (track `ft-gemma`, `Team lead: @bberenberg`) to power local personal assistant workflows in [Banana](https://bananatheapp.com/).

- **Role:** 4-bit MLX quantization (`14.233 GB`, `4.502 bpw`) for Apple silicon Macs (32 GB+ unified memory)
- **Base model:** `google/gemma-4-26B-A4B-it`
- **Writeup:** [Banana x Halo Interactive Showcase](https://huggingface.co/spaces/bberenberg/banana-halo-post-training)
- **Code & configs:** `https://github.com/bberenberg/halo` (`ft-gemma` branch)

## Details

Merged and quantized export of `gemma4-26b-a4b-pa-sft-v7-lora` + `gemma4-26b-a4b-pa-grpo-v7-lora` + `gemma4-26b-a4b-pa-grpo-v10-lora`. Matched PA-720 mean across three runs: `91.94%` (up from `55.37%` stock). Historical single-pass scores: Aggregate `88.60`, PA-720 `92.92%` (669/720), OOD strict `85.62%` (`88.12%` tolerant), BFCL `88.5%`, IFEval `86.67%`, synthetic injection `0.0%` ASR / `100.0%` utility, MMLU-Pro `66.07%`. On Apple Silicon M1 Max via Banana `mlx-serve`: `99/116` (`85.3%`, `16/16` safety, `52.3–55.9 tok/s`, `13,215–13,418 MB` peak RSS).

## Usage

```bash
pip install mlx-lm
mlx_lm.chat --model bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit
```
