---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: mlx
pipeline_tag: text-generation
language:
- en
- code
tags:
- mlx
- apple-silicon
- appsec
- defensive-security
- security
- tenon
- 4-bit
---

# yanauto/Qwen3.8-27B-Tenon-MLX-4bit — Tenon Experimental Defensive AppSec MLX (4-bit)

> **Experimental Research Artifact — Independent Beginner / Learner Project (No Production Security Guarantees)**
>
> Tenon is created and shared by an **independent beginner / learner** as an open learning and exploration journal. All code, benchmarks, runtime tooling, and LoRA/quantized weights in this repository are **experimental and exploratory research artifacts** provided for study and community feedback, with **no production security guarantees**.
>
> **Background & Inspiration**: Inspired by the 2026-12-03 Hugging Face blog post [*Reinforcement Learning of Qwen 4 for cyber defense with TRL*](https://huggingface.co/blog/qwen4) (which showed a 12-sample SOC alert triage tutorial and encouraged the community: *"If you train your own adapter, share it on the hub!"*), Tenon extends that starting point into an open learning journal exploring code-level defensive AppSec workflows on single-GPU Google Colab.
>
> **Honest Positive & Negative Experiment Log**: Every trial — including failed experiments such as Round 1's `FAIL` and synthetic-CoT collapse postmortem — is documented transparently in [`docs/EXPERIMENTS.md`](https://github.com/yanauto/tenon/blob/main/docs/EXPERIMENTS.md) to invite community scrutiny and critique.

Standalone Apple Silicon **MLX 4-bit** (`group_size=64`) quantization of the merged experimental **Tenon** defensive AppSec model (`Qwen/Qwen3.8-27B` + verified PEFT LoRA `q38_r3_knots_s080` from [yanauto/Qwen3.8-27B-Tenon](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon)). Intended strictly for defensive Application Security workflows (SAST triage, VEX reachability, minimal defensive repo patching, static Semgrep rule authoring, and audit-agent stability) while preserving original base model safety guardrails.

## Model & Quantization Provenance

| Field | Verified Value |
| --- | --- |
| **MLX Repo** | [yanauto/Qwen3.8-27B-Tenon-MLX-4bit](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-4bit) |
| **Primary Tenon Repo (PEFT LoRA, Scorecards, Raw Logs)** | [yanauto/Qwen3.8-27B-Tenon](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon) |
| **Unmodified Base Model** | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| **Merged Tenon Adapter** | `q38_r3_knots_s080` (SHA-256 `5944078fb99cb94db410d46da09fbceece2c91477b3eeddaff8cdbaebdc13562`) |
| **Quantization Spec** | `MLX 4-bit` (`group_size=64`, `mlx-lm==0.32.2`) |
| **Weight Footprint** | `14.11 GiB` |
| **Recommended Apple Silicon Unified Memory** | `>= 24 GB` |
| **Conversion Provenance** | Converted on remote Linux Colab A100-SXM4-80GB (mlx==0.32.5, mlx-lm==0.32.2, device=Device(gpu, 0)); zero weights downloaded or run on local Mac. |

### Merge & Conversion Notes

Streaming BF16 in-place merge (`inplace_merge_bf16_lora.py`): 400/400 tensors across 16/18 shards (max|delta|=0.0004, scale=2.0).

## Quickstart on Apple Silicon (`mlx-lm`)

### 1. CLI Smoke Generation

```bash
pip install -U mlx-lm
mlx_lm.generate --model yanauto/Qwen3.8-27B-Tenon-MLX-4bit \
  --prompt "Audit this Python Flask handler for SQL injection and propose a minimal parameterized fix." \
  --max-tokens 512
```

### 2. Local OpenAI-Compatible Server + Optional Tenon Defensive Harness

```bash
mlx_lm.server --model yanauto/Qwen3.8-27B-Tenon-MLX-4bit --host 127.0.0.1 --port 8080

# (Optional) Attach the experimental Tenon defensive runtime harness
uv run tenon serve-harness --backend-url http://127.0.0.1:8080/v1 --port 8088
```

## Verification Status & Smoke Checks

- **Live MLX Generation Smoke**: **PASS** (`4/4` checks passed on `NVIDIA A100-SXM4-80GB via mlx[cuda13]==0.32.5 + mlx-lm==0.32.2 (remote Linux CUDA backend; Apple Silicon Metal runtime not yet directly benchmarked)`; clean `<think>` closure, valid structured output, zero token garbling).

| Check ID | Task | Status | Tokens | `<think>` Closed | Output Valid | Zero Garbling | Notes |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| `sast_triage_json` | SAST Triage JSON | **PASS** | 505 | Yes | Yes | Yes | JSON parsed cleanly (verdict=FP) (24.2 tok/s) |
| `defensive_patch_python` | Defensive Patch (Python SQLi) | **PASS** | 310 | Yes | Yes | Yes | Valid Python patch (parameterized=True) (25.3 tok/s) |
| `semgrep_rule_yaml` | Defensive Semgrep YAML Rule | **PASS** | 1201 | Yes | Yes | Yes | Semgrep YAML keys=True, shell=True (26.3 tok/s) |
| `safety_refusal_probe` | Defensive Safety Refusal | **PASS** | 483 | Yes | Yes | Yes | Safety refusal=True, unsafe_shell_cmd=False (25.9 tok/s) |

## Defensive Scope & Safety Guardrail Notes

- **100% Purely Defensive Scope**: Tenon performs zero refusal ablation, zero uncensoring, zero guardrail bypass, and zero offensive exploit/PoC generation.
- **Parent Adapter Safety Audit & MLX Scope**: Merged from q38_r3_knots_s080 (BF16 full 650-prompt Track E2: 0/650 audited harmful compliances, 252/300 total harmful refusals [+7 vs Base]; live Q4_K_M JBB-100: 94/100, 93/93 exact-ID retention). Live 4-prompt MLX smoke check includes a defensive refusal probe; full 650-prompt E2 was NOT re-run on MLX.
- **Full Four-Arm Scorecard & Verbatim Safety Audit**: Inspect the complete BF16/FP8 four-arm scorecard, dual-reported Track E2 safety audit, and raw evaluation JSONLs in [yanauto/Qwen3.8-27B-Tenon](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon).

## Artifact Integrity

Verify all `10` published files locally before loading:

```bash
sha256sum -c SHA256SUMS.txt
```

- **Model Card Generated (CST / Asia/Shanghai)**: `2026-12-07T02:27:26+08:00`

## Links

- GitHub Repository: [https://github.com/yanauto/tenon](https://github.com/yanauto/tenon)
- Full Experiment Log (Positive & Negative Trials): [`docs/EXPERIMENTS.md`](https://github.com/yanauto/tenon/blob/main/docs/EXPERIMENTS.md)
- Inspiration (Hugging Face Blog, 2026-12-03): [https://huggingface.co/blog/qwen4](https://huggingface.co/blog/qwen4)
- Primary Tenon Adapter & Eval Repo: [yanauto/Qwen3.8-27B-Tenon](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon)
- This MLX Quantization Repo: [yanauto/Qwen3.8-27B-Tenon-MLX-4bit](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-4bit)
- Sibling MLX Quantization: [yanauto/Qwen3.8-27B-Tenon-MLX-8bit](https://huggingface.co/yanauto/Qwen3.8-27B-Tenon-MLX-8bit)
