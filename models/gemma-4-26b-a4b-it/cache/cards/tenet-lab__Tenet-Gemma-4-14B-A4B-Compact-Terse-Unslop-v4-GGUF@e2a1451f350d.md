---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
- gguf
- llama.cpp
- ollama
- lmstudio
- moe
- gemma-4
- vision
- image-text-to-text
- terse-unslop
- reap-hope
- compact-moe
- coding
- appsec
- tenet
- cka-gguf
- doi:10.5281/zenodo.24945467
- doi:10.5281/zenodo.24845085
- gemma-4-26b-a4b-it
- gemma-4-14b-a4b
- gemma4
- text-generation
language:
- en
model-index:
- name: Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF
  results:
  - task:
      type: text-generation
    dataset:
      name: GSM8K
      type: openai/gsm8k
    metrics:
    - name: Accuracy (0-shot, CKA-Q4_K_M)
      type: accuracy
      value: 95.0
    source:
      name: Tenet v4 llama.cpp CUDA Benchmark
      url: https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF
  - task:
      type: text-generation
    dataset:
      name: HumanEval
      type: openai_humaneval
    metrics:
    - name: Pass@1 (CKA-Q4_K_M)
      type: pass@1
      value: 96.67
    source:
      name: Tenet v4 llama.cpp CUDA Benchmark
      url: https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF
---

# Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) [![PyPI tenet-lab](https://img.shields.io/pypi/v/tenet-lab?label=tenet-lab%20CLI&color=0f766e)](https://pypi.org/project/tenet-lab/) [![v4 Paper DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24945467-blue)](https://doi.org/10.5281/zenodo.24945467) [![Systems Report DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24845085-475569)](https://doi.org/10.5281/zenodo.24845085) [![Website](https://img.shields.io/badge/Tenet%20Lab-tenet--lab.org-111827)](https://tenet-lab.org) [![Tenet v4 Collection](https://img.shields.io/badge/HF%20Collection-Tenet%20v4-fcd34d?logo=huggingface&logoColor=000)](https://huggingface.co/collections/tenet-lab/tenet-v4-compact-moe-edge-cka-gguf-and-air-gapped-appsec-6b19215fdd229aa9a132f55c) [![AppSec Pro Add-On](https://img.shields.io/badge/AppSec%20Pro%20v4-%2449%20Add--On-1a365d)](https://tenet-lab.org/?buy=gemma4_14b&utm_source=hf_card#pricing)

**25.81B $\to$ 15.81B (`-38.74%`) Zero-Padding Activation-Calibrated REAP MoE Compaction (`128 \to 72` routed experts across all 30 layers) + Pure Teacher Top-64 Forward-KL Distillation + Task-Matched CKA-GGUF (`9.66 GiB` `Q4_K_M` / `7.37 GiB` `IQ3_M`) of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`Apache-2.0`), achieving `95.83%` (`Q4_K_M`) and `96.67%` (`IQ3_M`) Macro Avg on `GSM8K` + `HumanEval`.**

Designed for **US/EU `Apache-2.0` enterprise governance** on **12–16 GB GPUs and 16 GB Apple Silicon Macs** (`A4B` / `top-8` active parameters per token), with zero PCIe offload and an untouched multimodal vision projector (`mmproj-model-f16.gguf`).

---

## Quantization Ladder & Benchmarks (`llama.cpp` CUDA, `temp=0`, `--reasoning off`)

All 30 layer-level routers (`router.proj`, `per_expert_scale`, `ffn_gate_inp`) remain in **`F32`**, and all parallel dense GeGLU MLP projections (`blk.*.ffn_{gate,up,down}.weight`) are pinned to **`Q8_0`**:

| File | Quant | Disk / Static VRAM | GSM8K (`0-shot`) | HumanEval (`pass@1`) | Macro Avg | Throughput (`H200` 1-slot) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-Q4_K_M.gguf`** | `CKA-Q4_K_M` | **`9.66 GiB`** | **`95.00%`** | **`96.67%`** | **`95.83%`** | `50.5 tok/s` |
| **`Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-IQ3_M.gguf`** | `CKA-IQ3_M` | **`7.37 GiB`** | **`96.67%`** | **`96.67%`** | **`96.67%`** | `47.4 tok/s` |
| `mmproj-model-f16.gguf` | `F16` | `1.11 GiB` | — | — | — | Multimodal Vision Projector |
| `imatrix.dat` + `compact_report.json` + `reap_activation_profile.json` | `Repro` | `66.8 MB` | — | — | — | Empirical `K=72` REAP & `imatrix` |

---

## Quickstart (`Ollama`, `llama.cpp`, & `tenet-lab v0.3.9+`)

### 1. Run Directly with `Ollama`

```bash
ollama run hf.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF:Q4_K_M
```

### 2. Run Locally with `llama-server` (Terse Non-Thinking Mode + Optional Vision)

```bash
llama-server \
  -hf tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF:Q4_K_M \
  -ngl 99 -c 16384 --reasoning off \
  --port 8000
```

### 3. X-Ray MoE Quant Health, Size VRAM, or Run Air-Gapped Audits (`tenet-lab v0.3.9+`)

```bash
pip install -U "tenet-lab>=0.3.9"

# Instant zero-download MoE router / parallel-dense-MLP quantization X-ray (<1s):
tenet inspect tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF

# Plan VRAM & expert budgets on any Hugging Face checkpoint without downloading weights:
tenet fit google/gemma-4-26B-A4B-it --vram 12

# Run deterministic 2-turn sandbox-verified AppSec triage against local llama-server:
tenet audit ./your-repo --api-base http://127.0.0.1:8000/v1 --max-findings 10
```

---

## Tenet v4 Open-Core 2×2 Release Matrix (`@tenet-lab`)

All four **Stage-1 Community `CKA-GGUF` releases** below are free, open-weight (`Apache-2.0`) standalone builds on [`@tenet-lab`](https://huggingface.co/tenet-lab) organized in a symmetric **2×2 Hardware × Ecosystem Matrix**:

| Hardware Tier | `Qwen` Ecosystem (Max Raw Code & Math) | `Google Gemma-4` Ecosystem (US/EU `Apache-2.0` Governance) |
| --- | --- | --- |
| **Edge (`4–8 GB` Laptop / Mobile)** | [`Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF) (`2.44–4.29 GiB`, `83.3%–88.3%` Macro Avg) | [`Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Gemma-4-E4B-Terse-Unslop-v4-GGUF) (`4.72–7.45 GiB`, `87.5%–90.8%` Macro Avg) |
| **Workstation (`12–16 GB` Compact MoE)** | [`Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) (`7.23–9.74 GiB`, `96.5%` 35B retention) | [`Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) (`7.37–9.66 GiB`, `95.8%–96.7%` Macro Avg) |

- **Optional Stage-2 `AppSec-Pro v4` SwiGLU/GeGLU Add-Ons ([`tenet-lab.org/#pricing`](https://tenet-lab.org/#pricing)):** Subspace-orthogonal white-box vulnerability patching `.gguf` & PEFT LoRA + air-gapped Docker bundles — [**`Edge-4B Pro` ($39)**](https://tenet-lab.org/?buy=edge_4b&utm_source=hf_card#pricing) (`83.3%` `SecGym v0.3` `vuln_pass@4`, `100.0%` `Paired-SAFE`), [**`Gemma-4-E4B Pro` ($39)**](https://tenet-lab.org/?buy=gemma4_e4b&utm_source=hf_card#pricing), [**`Compact-16B Pro` ($49)**](https://tenet-lab.org/?buy=compact_16b&utm_source=hf_card#pricing), [**`Gemma-4-14B Pro` ($49)**](https://tenet-lab.org/?buy=gemma4_14b&utm_source=hf_card#pricing) (`100.0%` `Paired-SAFE`), and the [**`5-Seat Team Pack` ($149, all 4 models)**](https://tenet-lab.org/?buy=team_5seat&utm_source=hf_card#pricing).
- **Coordinated Open-Source Security Disclosures (`7` Official GHSAs):** Used with `tenet audit` inside an air-gapped `pytest` sandbox to verify zero-regression fixes across active open-source MCP and RAG servers (`1` published advisory [`GHSA-r6vv-4vqv-8m75`](https://github.com/advisories/GHSA-r6vv-4vqv-8m75) and `6` privately reported advisories under maintainer triage).
- **1-Click Free Colab T4 Studio:** [Open `tenet_1click_colab_t4.ipynb` in Google Colab](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb)

---

## Technical Preprints & Citation

- **Tenet Audit, SecGym & MoE Compaction (v4 Paper):** [DOI: 10.5281/zenodo.24945467](https://doi.org/10.5281/zenodo.24945467) · HAL: [`hal-05898766`](https://hal.science/hal-05898766)
- **Lancet & Strata Systems Report:** [DOI: 10.5281/zenodo.24845085](https://doi.org/10.5281/zenodo.24845085) · HAL: [`hal-05889094`](https://hal.science/hal-05889094)
- **CLI & Source Repository (`tenet-lab v0.3.9+`):** <https://github.com/mrAndreyIsachenko/tenet-lab>

```bibtex
@techreport{isachenko2026tenet_appsec_v4,
  author      = {Isachenko, Andrey},
  title       = {Tenet v4: Activation-Calibrated MoE Compaction and Subspace-Safe RLVR for Air-Gapped White-Box Vulnerability Patching},
  institution = {Tenet Lab},
  year        = {2026},
  doi         = {10.5281/zenodo.24945467},
  note        = {HAL: hal-05898766},
  url         = {https://doi.org/10.5281/zenodo.24945467}
}

@techreport{isachenko2026lancet_strata,
  author      = {Isachenko, Andrey},
  title       = {Lancet \& Strata: Anchor-Orthogonal Subspace Surgery, Coupled Speculative Drafter Sync, and CKA-Guided Low-Bit Quantization Survival Across 3B--125B Language Models},
  institution = {Tenet Lab},
  year        = {2026},
  doi         = {10.5281/zenodo.24845085},
  note        = {HAL: hal-05889094},
  url         = {https://doi.org/10.5281/zenodo.24845085}
}
```
