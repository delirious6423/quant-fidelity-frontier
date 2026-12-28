---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- appsec
- code-audit
- static-analysis
- defensive-security
- cwe
- semgrep
- grpo
- qwen3_5
---

# AppSec-Auditor-27B

`AppSec-Auditor-27B` is an open-weights (Apache-2.0) defensive code-security and senior-engineering audit model fine-tuned from `Qwen/Qwen3.8-27B` (27.8B parameters, 64 layers, 48 linear-attention + 16 full-attention layers, 262k max positions).

It performs CWE root-cause analysis with data-flow and call-graph traces, verifies authorization and lock boundaries, sweeps equivalence classes of sibling writers/readers/locks/workers, emits unified `git apply`-ready remediation diffs with negative boundary regression tests, and synthesizes noise-free Semgrep YAML rules.

## Intended Use and Scope

- **Defensive code review:** local repository audits, `git diff` reviews, pull-request reviews, and Semgrep rule synthesis via the `appsec-auditor` CLI or local inference servers (Ollama, llama.cpp, LM Studio, MLX, vLLM).
- **False-positive suppression:** reporting `verdict: "no_issues"` with zero findings and no diff on secure code is a first-class, explicitly rewarded outcome.
- **Out of scope:** offensive security testing or non-defensive workflows.

## Model Variants and 24 GB Hardware Fit

| Artifact | HF Repo | Target Hardware | Notes |
|---|---|---|---|
| BF16 merged | `isaev4lex/AppSec-Auditor-27B` | H100 / A100 80 GB, multi-GPU | Reference full-precision weights |
| LoRA adapter | `isaev4lex/AppSec-Auditor-27B-LoRA` | Fine-tuning / vLLM LoRA serving | Text-decoder projections only (vision tower frozen) |
| GGUF `UD-IQ4_XS` | `isaev4lex/AppSec-Auditor-27B-GGUF` | 24 GB Apple Silicon Mac | In-domain imatrix calibrated, ~2 GB KV at 32k ctx |
| GGUF `UD-Q4_K_XL` | `isaev4lex/AppSec-Auditor-27B-GGUF` | 24 GB GPU (RTX 3090 / 4090) | In-domain imatrix calibrated |
| GGUF `Q5_K_M` / `Q8_0` | `isaev4lex/AppSec-Auditor-27B-GGUF` | 32 GB+ unified memory / 48 GB+ GPU | Higher precision |
| MLX 4-bit | `isaev4lex/AppSec-Auditor-27B-MLX-4bit` | 24 GB+ Apple Silicon Mac | Native in-process `mlx-lm` backend |

## Quickstart

### Ollama

```bash
ollama create appsec-auditor -f release/Modelfile
appsec-auditor audit . --backend ollama --model appsec-auditor
```

### llama.cpp / LM Studio

Import `release/lmstudio-preset.json` in LM Studio, or launch `llama-server`:

```bash
llama-server -m AppSec-Auditor-27B-UD-IQ4_XS.gguf --port 8080 --ctx-size 32768 --reasoning-format none -np 2
appsec-auditor diff main...HEAD --backend llamacpp --capacity 2
```

## Evaluation Results

Every number below is populated deterministically by `python -m release.render_card` from `release_table.json` and `eval/` summary JSONs (`python -m eval.run --suite all --system <name>`). Fixed prompt (`eval-prompt-v1`), temperature `0.0`, seed `0`.

### E1 Paired-CVE Benchmark (Time-Split Post-2026-08-05, Disjoint Repos)

<!-- BEGIN:MAIN_COMPARISON -->
| System | Detection Rate | False-Alarm Rate (Fixed CVEs) | Paired Accuracy (P-C) | Localisation F1 | Patch Validity |
|---|---|---|---|---|---|
| Qwen3.8-27B (base) | TBD | TBD | TBD | TBD | TBD |
| Gemma-4-31B-it | TBD | TBD | TBD | TBD | TBD |
| Semgrep OSS | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (BF16) | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-IQ4_XS) | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-Q4_K_XL) | TBD | TBD | TBD | TBD | TBD |
<!-- END:MAIN_COMPARISON -->

### E2 Multi-File Race / IDOR / RLS, E3 Infra/CI-CD, E4 Public Benchmarks, and E6 Self-Agent Policy

<!-- BEGIN:MULTIFILE_AND_INFRA -->
| System | E2 Loc F1 | E2 False-Alarm | E2 Equiv Recall | E2 Patch Valid | E3 Loc F1 | E4 Paired Acc | E6 Policy Acc |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B (base) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Gemma-4-31B-it | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Semgrep OSS | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| AppSec-Auditor-27B (BF16) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-IQ4_XS) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-Q4_K_XL) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
<!-- END:MULTIFILE_AND_INFRA -->

### E5 Held-Out Case Study (46 Findings, Never Trained On)

Derived strictly from the public rewrite `github.com/isaev4lex/product-security-review-case-study`.

<!-- BEGIN:HELDOUT_E5 -->
| System | Matched / 46 | Recall | Duplicates | False Findings | Format Valid |
|---|---|---|---|---|---|
| Qwen3.8-27B (base) | TBD | TBD | TBD | TBD | TBD |
| Gemma-4-31B-it | TBD | TBD | TBD | TBD | TBD |
| Semgrep OSS | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (BF16) | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-IQ4_XS) | TBD | TBD | TBD | TBD | TBD |
| AppSec-Auditor-27B (GGUF UD-Q4_K_XL) | TBD | TBD | TBD | TBD | TBD |
<!-- END:HELDOUT_E5 -->

### SFT-Only vs SFT+GRPO Ablation

<!-- BEGIN:ABLATION -->
| Suite | Metric | Delta (GRPO - SFT) |
|---|---|---|
| E1 | false_alarm_rate | TBD |
| E1 | paired_accuracy | TBD |
| E2 | loc_f1 | TBD |
| E2 | equivalence_recall | TBD |
<!-- END:ABLATION -->

## Training Summary

- **Base model:** `Qwen/Qwen3.8-27B` (Apache-2.0, vision tower frozen, LoRA on text-decoder projections).
- **Stage S3 (Trace Distillation):** Open-weights Apache-2.0 teachers (`Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`) only, filtered by deterministic verifiable rewards in `pipeline/rewards`. Zero closed-API outputs.
- **Stage S4 (SFT):** BF16 rsLoRA (`r=64, alpha=64`), sequence length 16k-32k, family-disjoint validation early stopping.
- **Stage S5 (Preference & Verifiable Reward Alignment):** ORPO preference alignment over deterministic verifiable composite-reward margin pairs (format gate, dominant `-2.0` false-alarm penalty on fixed/secure code, localisation F1, equivalence-class recall, trace hit rate, sandboxed patch verification, code hygiene, and tool policy).

## License

Apache License 2.0 (`Apache-2.0`). Upstream training data is strictly filtered to permissive and weak-copyleft SPDX licenses (see `DATASET_CARD.md`).
