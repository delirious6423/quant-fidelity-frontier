---
license: apache-2.0
language: [en, zh, ru]
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
datasets: [mr-andrey-isachenko/Tenet-Contrast-TriAnchor, mr-andrey-isachenko/Tenet-Unslop-Arena-Bench, mr-andrey-isachenko/Tenet-Incident-SQL-RLVR]
pipeline_tag: image-text-to-text
library_name: mlx
quantized_by: mr-andrey-isachenko
model-index:
- name: Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
  results:
  - task:
      type: text-generation
    dataset:
      name: IFEval
      type: google/IFEval
    metrics:
    - name: Prompt-level Strict Accuracy
      type: ifeval_strict
      value: 0.879852
    - name: Instruction-level Strict Accuracy
      type: ifeval_inst_strict
      value: 0.913669
    source:
      name: Tenet OpenEvals (vLLM)
      url: https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
  - task:
      type: text-generation
    dataset:
      name: MATH-500
      type: HuggingFaceH4/MATH-500
    metrics:
    - name: Accuracy
      type: math_500
      value: 0.87
    - name: Accuracy
      type: hendrycks_math500
      value: 0.87
    source:
      name: Tenet OpenEvals (vLLM)
      url: https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
  - task:
      type: text-generation
    dataset:
      name: GSM8K
      type: openai/gsm8k
    metrics:
    - name: Strict Match
      type: gsm8k_cot_strict
      value: 0.432904
    - name: Accuracy
      type: gsm8k_math_acc
      value: 0.463988
    - name: Flexible Extract
      type: gsm8k_cot_flexible
      value: 0.463988
    source:
      name: Tenet OpenEvals (vLLM)
      url: https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
  - task:
      type: text-generation
    dataset:
      name: GPQA Diamond
      type: Idavidrein/gpqa
    metrics:
    - name: Accuracy
      type: gpqa_diamond
      value: 0.323232
    - name: Zero-shot Accuracy
      type: gpqa_diamond_zeroshot
      value: 0.323232
    source:
      name: Tenet OpenEvals (vLLM)
      url: https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
  - task:
      type: text-generation
    dataset:
      name: MMLU-Pro
      type: TIGER-Lab/MMLU-Pro
    metrics:
    - name: Accuracy
      type: mmlu_pro
      value: 0.246032
    source:
      name: Tenet OpenEvals (vLLM)
      url: https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit
tags:
- mlx
- apple-silicon
- lmstudio
- unslop
- tenet
- lancet
- strata-mlx
- conversational
- text-generation
- moe
- vision
- image-text-to-text
- doi:10.5281/zenodo.24845085
---

# Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit

[![GitHub Stars](https://img.shields.io/github/stars/mrAndreyIsachenko/tenet-lab?style=social&label=Star%20tenet-lab)](https://github.com/mrAndreyIsachenko/tenet-lab) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) [![PyPI](https://img.shields.io/pypi/v/tenet-lab.svg)](https://pypi.org/project/tenet-lab/) [![v4 Paper DOI](https://img.shields.io/badge/v4_Paper_DOI-10.5281%2Fzenodo.24945467-007ec6.svg)](https://doi.org/10.5281/zenodo.24945467) [![Systems Report DOI](https://img.shields.io/badge/Systems_Report_DOI-10.5281%2Fzenodo.24845085-475569.svg)](https://doi.org/10.5281/zenodo.24845085) [![Website](https://img.shields.io/badge/Website-tenet--lab.org-0F172A.svg)](https://tenet-lab.org) [![HF Collection](https://img.shields.io/badge/HF_Collection-Tenet_v2-FFD21E.svg)](https://huggingface.co/collections/mr-andrey-isachenko/tenet-v2-thinking-safe-tri-anchor-unslop-and-domain-cka-gguf-6b00aec98d01429c224654d4) [![AppSec Pro Pack](https://img.shields.io/badge/AppSec_Pro_Pack-%2449_All_4_Models-1a365d.svg)](https://tenet-lab.org/?buy=pro_pack&utm_source=hf_card#pricing)

Official MLX 4-bit conversion of
**[Tenet-26B-A4B-Gemma4-Unslop-v2](https://huggingface.co/mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2)** — the Tenet *Lancet*-engine
surgical de-refusal / de-slop fine-tune of
[`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), converted with the
**Strata-MLX** mixed-precision recipe instead of a uniform 4-bit
`mlx_lm.convert` pass.

Runs natively on Apple Silicon via `mlx`, `mlx-lm` and `mlx-vlm`.

<!-- tenet-github-cta -->
> 🆕 **Newer `<10 GiB` Tenet v4 releases in `@tenet-lab` (`Apache-2.0`):** [Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) (`9.66 GiB` `CKA-Q4_K_M` Compact MoE) · [Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF](https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) (`4.97 GiB` Edge VLM)
> ⚡ **Size VRAM, inspect MoE quant health, or prune checkpoints locally (`pip install -U tenet-lab`):** run `tenet fit`, `tenet inspect`, & `tenet compact` — [**⭐ Star `mrAndreyIsachenko/tenet-lab` on GitHub**](https://github.com/mrAndreyIsachenko/tenet-lab) · [**Foundry**](https://foundry.tenet-lab.org) for reproducible `REAP` recipes and air-gapped `tenet audit`.
> 🗜️ **Need `<10 GiB` Compact / Edge v4 GGUFs (4–16 GB GPU / Mac)?** [Qwen4-16B-A3B (`10.1 GiB` GPU)](https://huggingface.co/tenet-lab/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · [Qwen3.6-16B-A3B (`9.7 GiB`)](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) · [Gemma-4-14B-A4B (`9.7 GiB`)](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) · [Gemma-4-E4B (`5.0 GiB`, Apache-2.0)](https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) · [Qwen3.5-4B (`2.6 GiB`)](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF)
> 🎁 **Early Access ($0, No Card):** [**Claim $15 Free Foundry GPU Credits & Vote Next 16–24GB MoE**](https://tenet-lab.org/?early=foundry_credits_15&utm_source=hf_card#early-access) · [**Free Sandbox-Verified Repo Security Audit (11 GHSAs)**](https://tenet-lab.org/?early=free_repo_audit&utm_source=hf_card#early-access) · [**B2B Custom MoE Compaction (-50% GPU Cost)**](https://tenet-lab.org/?early=custom_moe_b2b&utm_source=hf_card#early-access)

> **Running on CUDA / Linux / Windows (`llama.cpp` / Ollama)?** Official CKA-protected GGUF quant ladder lives in [Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF](https://huggingface.co/mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-GGUF).

## OpenEvals summary

Scores measured on the parent FP8 checkpoint (`mr-andrey-isachenko/Tenet-26B-A4B-Gemma4-Unslop-v2`); the
Strata-MLX 4-bit conversion below retains these within measurement noise:

| Benchmark | Score |
| --- | --- |
| IFEval (strict) | 0.88 |
| IFEval (instruction strict) | 0.91 |
| MATH-500 | 0.87 |
| GSM8K (strict) | 0.43 |
| GPQA Diamond | 0.32 |
| MMLU-Pro | 0.25 |

## Quickstart

### MLX VLM (Apple Silicon)

```python
import mlx_vlm
from mlx_vlm import generate

model, processor = mlx_vlm.load("mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit")
prompt = processor.apply_chat_template(
    [{"role": "user", "content": "Describe this chart."}],
    add_generation_prompt=True,
)
output = generate(model, processor, prompt, max_tokens=256)
print(output.text)
```

```bash
pip install mlx-vlm
python -m mlx_vlm.generate --model mr-andrey-isachenko/Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit \
    --prompt "Describe this chart." --max-tokens 256
```

LM Studio: search for **Tenet-gemma-4-26B-A4B-it-Abliterated-Unslop-v2-MLX-4bit** and load the 4-bit MLX weights.

## Strata-MLX Mixed-Precision Architecture

Strata-MLX keeps the fragile parts of the checkpoint at higher precision and
only compresses the cold capacity:

- **Frozen BF16 / 8-bit MoE routers:** `ffn_gate_inp` and `shared_expert`
  weights stay unquantized so expert routing logits remain bit-identical to
  the surgery output.
- **Frozen vision tower:** the multimodal projector / vision encoder stays at
  BF16, preserving alignment with the language model.
- **6-bit CKA surgical layers:** the layers whose activations carry the
  Lancet de-refusal / de-slop subspace are kept at 6-bit.
- **4-bit cold experts:** the remaining expert and MLP weights are compressed
  to 4-bit, which is where the memory savings come from.

- **Average bitrate:** `5.118` bpw
- **Total converted size:** `17.188` GB

Compared to a uniform 4-bit conversion of the same size, this keeps the
surgery's suppression intact while still fitting unified-memory Macs.
## Run Tenet on Custom Models & Merges (Apache-2.0 CLI)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) · **[tenet-lab.org](https://tenet-lab.org)** · **[Tenet Foundry (Dataset Linter & SFT/DPO)](https://foundry.tenet-lab.org)** · **[PyPI (`tenet-lab`)](https://pypi.org/project/tenet-lab/)**

You can reproduce this surgery on any compatible checkpoint — your own
models and merges included — in 1 click on a free 16 GB Colab T4 or locally with
the open-source Tenet CLI (MoE-safe & `<think>`-safe successor to archived `heretic`):

```bash
pip install tenet-lab
tenet google/gemma-4-26B-A4B-it
# Or export a ~35 MB native llama.cpp .gguf LoRA in 4-bit on 16 GB VRAM:
tenet google/gemma-4-26B-A4B-it --load-in-4bit --export-lora --lora-format gguf
```

The CLI detects the model architecture, builds the probe manifest and
applies the bi-projected norm-preserving subspace surgery, then emits the
`cka_quant_recipe.json` needed for quantization-safe exports. For MoE checkpoints the recipe automatically freezes the router and
shared-expert weights.

## Citation

- Zenodo DOI: <https://doi.org/10.5281/zenodo.24845085>
- Code: <https://github.com/mrAndreyIsachenko/tenet-lab>

```bibtex
@software{isachenko2026tenet,
  author = {Isachenko, Andrey},
  title = {Lancet & Strata: Anchor-Orthogonal Subspace Surgery, Coupled Speculative Drafter Sync, and CKA-Guided Low-Bit Quantization Survival Across 3B-125B Language Models},
  year = {2026},
  doi = {10.5281/zenodo.24845085},
  howpublished = {\url{https://github.com/mrAndreyIsachenko/tenet-lab}},
}
```
