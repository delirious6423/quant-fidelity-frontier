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
---

# Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mrAndreyIsachenko/tenet-lab/blob/main/notebooks/tenet_1click_colab_t4.ipynb) [![PyPI tenet-lab](https://img.shields.io/pypi/v/tenet-lab?label=tenet-lab%20CLI&color=0f766e)](https://pypi.org/project/tenet-lab/) [![v4 Paper DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24945467-blue)](https://doi.org/10.5281/zenodo.24945467) [![Systems Report DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24845085-475569)](https://doi.org/10.5281/zenodo.24845085) [![Website](https://img.shields.io/badge/Tenet%20Lab-tenet--lab.org-111827)](https://tenet-lab.org)

**25.81B $\to$ 15.81B (`-38.74%`) Zero-Padding Activation-Calibrated REAP MoE Compaction (`128 \to 72` routed experts across all 30 layers) + Pure Teacher Top-64 Forward-KL Distillation + Task-Matched CKA-GGUF (`9.66 GiB` `Q4_K_M` / `7.37 GiB` `IQ3_M`) of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`Apache-2.0`), achieving `95.83%` (`Q4_K_M`) and `96.67%` (`IQ3_M`) Macro Avg on `GSM8K` + `HumanEval`.**

Designed for **US/EU `Apache-2.0` enterprise governance** on **12–16 GB GPUs and 16 GB Apple Silicon Macs** (`A4B` / `top-8` active parameters per token), with zero PCIe offload and an untouched multimodal vision projector (`mmproj-model-f16.gguf`).

---

## Quantization Ladder & VRAM Footprint

All 30 layer-level routers (`router.proj`, `per_expert_scale`, `ffn_gate_inp`) remain in **`F32`**, and all parallel dense GeGLU MLP projections (`blk.*.ffn_{gate,up,down}.weight`) are pinned to **`Q8_0`**, calibrated with a 10-chunk multi-domain prose, math, Python AST, and unified-diff importance matrix (`imatrix.dat`).

| File | Quant | Disk / Static VRAM | Recommended Hardware | Notes |
| --- | :---: | :---: | :---: | --- |
| `Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-Q4_K_M.gguf` | `CKA-Q4_K_M` | `10.37 GB` (`9.66 GiB`) | 12–16 GB GPU / 16 GB Mac | Primary daily driver (`95.83%` GSM8K+HumanEval Macro Avg) |
| `Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-IQ3_M.gguf` | `CKA-IQ3_M` | `7.91 GB` (`7.37 GiB`) | 10–12 GB GPU / Laptop | High-density `imatrix` build (`96.67%` GSM8K+HumanEval Macro Avg) |
| `mmproj-model-f16.gguf` | `F16` | `1.19 GB` (`1.11 GiB`) | Optional (Vision / VLM) | Zero-drift multimodal vision tower projector |
| `imatrix.dat` | `imatrix` | `66.5 MB` | Reproducibility | 10-chunk multi-domain prose + math + code + diff statistics |
| `reap_activation_profile.json` | `JSON` | `77.9 KB` | Reproducibility | Empirical 30-layer zero-padding REAP activation profile |
| `compact_report.json` | `JSON` | `186 KB` | Reproducibility | Per-layer `keep_indices`, `reap_scores`, and `K ∈ {60,64,72}` Pareto knee |

---

## Benchmarks & Compaction Summary (`llama.cpp` CUDA, `temp=0`, `--reasoning off`)

`Gemma-4-26B-A4B` pairs a `128`-expert `top-8` routed MoE block (`moe_intermediate_size = 704`) in parallel with a dense GeGLU MLP (`intermediate_size = 2112`, `enable_moe_block = true`) and `final_logit_softcapping = 30.0` over a `262,144`-token vocabulary. Packing dense zero-padding `512`-token calibration blocks locates the sharp Pareto knee at **`K = 72` experts** (`1.191x` pre-KD teacher PPL vs `1.437x` at `K=64`), and **Pure Teacher Top-64 Forward-KL Distillation** reduces `holdout_kl` from `1.964 -> 1.341` nats:

| Artifact (`llama.cpp`, `temp=0`, `--reasoning off`) | Experts | Static GGUF | GSM8K (`0-shot`) | HumanEval (`pass@1`) | Macro Avg | Throughput (`H200` 1-slot) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Tenet-Gemma-4-14B-A4B-Compact-v4` (`CKA-Q4_K_M`)** | **`72`** | **`9.66 GiB`** | **`95.00%`** | **`96.67%`** | **`95.83%`** | `50.5 tok/s` |
| **`Tenet-Gemma-4-14B-A4B-Compact-v4` (`CKA-IQ3_M`)** | **`72`** | **`7.37 GiB`** | **`96.67%`** | **`96.67%`** | **`96.67%`** | `47.4 tok/s` |

| Architecture Metric | Value |
| --- | --- |
| Upstream Base Model | [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`Apache-2.0`) |
| Routed Experts per Layer | `128 -> 72` (`top-8` active per token preserved across all `30` layers) |
| Total Parameters | `25.81B -> 15.81B` (`-38.74%`) |
| Holdout Forward-KL (`Top-64` Teacher Logits) | `1.9643 nats` (pre-KD `K=72`) $\to$ **`1.3410 nats`** (post-KD) |
| Router & Parallel Dense GeGLU Precision | Routers in `F32` (`60` tensors); parallel dense GeGLU MLP in `Q8_0` (`90` tensors) |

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

*(Add `--mmproj mmproj-model-f16.gguf` for multimodal image + screenshot inputs.)*

### 3. X-Ray MoE Quant Health, Size VRAM, or Run Air-Gapped Audits (`tenet-lab v0.3.9+`)

```bash
pip install -U "tenet-lab>=0.3.9"

# Instant zero-download MoE router / parallel-dense-MLP quantization X-ray (<1s):
tenet inspect tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF

# Plan VRAM & expert budgets on any Hugging Face checkpoint without downloading weights:
tenet fit google/gemma-4-26B-A4B-it --vram 12

# Stream-prune Gemma-4 MoE with empirical REAP activation scores:
tenet compact google/gemma-4-26B-A4B-it \
  --target-experts 72 \
  --profile-json reap_activation_profile.json \
  --output-dir ./gemma4-compact-14b

# Run deterministic 2-turn sandbox-verified AppSec triage against local llama-server:
tenet audit ./your-repo --api-base http://127.0.0.1:8000/v1 --max-findings 10
```

---

## Tenet v4 Open-Core Release Family (`@tenet-lab`)

All three **Stage-1 Community checkpoints** below are free, open-weight (`Apache-2.0`) releases on [`@tenet-lab`](https://huggingface.co/tenet-lab) tailored to three distinct hardware and compliance tiers. Optional subspace-orthogonal **Stage-2 `AppSec-Pro v4` SwiGLU/GeGLU** white-box security patching add-ons (`SecGym v0.3` sandbox-verified) are available on [`tenet-lab.org`](https://tenet-lab.org):

| Tier | Community Open-Weight Release (`@tenet-lab`, Free) | Target Hardware | Upstream Base | Optional Stage-2 Add-On (`tenet-lab.org`) |
| --- | --- | :---: | --- | --- |
| **Edge 4B (`GGUF` + `LoRA`)** | [`Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-GGUF) · [`-LoRA`](https://huggingface.co/tenet-lab/Tenet-Qwen3.5-4B-Terse-Unslop-v4-LoRA) | `4–6 GB` Laptop / M-Series / Mobile | `Qwen/Qwen3.5-4B` | **Edge-4B AppSec Pro v4** (`83.3%` `vuln_pass@4`, `100.0%` `Paired-SAFE`) |
| **Compact 16B MoE** | [`Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Qwen3.6-16B-A3B-Compact-Terse-Unslop-v4-GGUF) | `12–16 GB` GPU / Mac (`3B` active) | `Qwen/Qwen3.6-35B-A3B` | **Compact-16B AppSec Pro v4** (`96.5%` 35B retention + `NextN MTP`) |
| **Western Compact 14B MoE** | [`Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF`](https://huggingface.co/tenet-lab/Tenet-Gemma-4-14B-A4B-Compact-Terse-Unslop-v4-GGUF) | `12–16 GB` GPU / Mac (`4B` active) | `google/gemma-4-26B-A4B-it` | **Gemma-4-14B AppSec Pro v4** (US/EU `Apache-2.0`, `100.0%` `Paired-SAFE`) |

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
