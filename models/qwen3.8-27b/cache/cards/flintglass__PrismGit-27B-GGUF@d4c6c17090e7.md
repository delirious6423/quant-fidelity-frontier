---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- git
- devops
- cli
- version-control
- bash
- execution-verified
- gguf
- llama.cpp
- ollama
- flintglass
datasets:
- flintglass/PrismGit-Hard-Corpus
---

# Flintglass `PrismGit-27B-GGUF` (`Q4_K_M`, `15.59 GB` — Wave 64)

> **PEFT LoRA Adapter:** [`flintglass/PrismGit-27B`](https://huggingface.co/flintglass/PrismGit-27B)

## Overview

**`flintglass/PrismGit-27B`** (Wave 64) is a 100% Apache-2.0 **Live Git CLI & Release Engineering Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) on [`flintglass/PrismGit-Hard-Corpus`](https://huggingface.co/datasets/flintglass/PrismGit-Hard-Corpus). Every non-interactive Bash + `git` script is live-executed inside fresh isolated temporary repositories against **both a visible repository and an adversarial hidden repository** (`rebase --onto`, selective `cherry-pick`, `reflog`/`fsck` recovery, automated `git bisect run`, non-interactive squash/autosquash, path-scoped `stash`, conflict-resolution merges, linked `worktree`, `format-patch`/`am`, annotated tags, Git plumbing, merge reverts, bare remote sync/bundles, `.gitignore` scrub, commit splitting, and Git hooks).

## Verified `hard_test` Results (`n=500`, Identical Base vs Trained)

- **All-Git Pass@1 (Visible + Hidden Repo):** `71.20%` -> **`74.20%`** (**`+3.00 pts`**)
- **Visible / Hidden Pass Rate:** `76.0% / 71.2%` -> **`77.8% / 74.2%`**
- **Average Output Tokens:** `423.6` -> **`192.1`** (**`+54.7%` reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=2`).

| Model | All-Git Pass@1 | Hygiene | Visible Pass | Hidden Pass | Avg Tokens |
|---|---:|---:|---:|---:|---:|
| **`flintglass/PrismGit-27B` (27B Dense)** | **74.20%** | 97.8% | 77.8% | 74.2% | 192.1 |
| Identical Base (`Qwen/Qwen3.8-27B`) | **71.20%** | 96.4% | 76.0% | 71.2% | 423.6 |
| Gemma-4-31B-IT (`google/gemma-4-31b-it`) | **70.20%** | 99.8% | 73.8% | 70.2% | 261.7 |
| Qwen3.8-27B (`qwen/qwen3.8-27b`) | **63.80%** | 95.4% | 67.8% | 63.8% | 406.1 |
| DeepSeek-V3.2 (`deepseek/deepseek-v3.2`) | **55.60%** | 97.2% | 59.0% | 55.6% | 386.4 |
| Qwen3.6-35B-A3B (`qwen/qwen3.6-35b-a3b`) | **53.40%** | 91.2% | 57.2% | 53.4% | 475.1 |
| GPT-OSS-120B (`openai/gpt-oss-120b`) | **46.00%** | 97.0% | 51.0% | 46.0% | 570.6 |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained solely on `flintglass/PrismGit-Hard-Corpus` (synthesized via Apache-2.0 `google/gemma-4-26b-a4b-it` and live-verified with official `git` CLI on dual visible & hidden repositories).
- **Synthetic Disclosure:** Benchmarks self-contained local Git repositories and local bare remotes without external network SSH/HTTPS remotes or interactive TUI editors.


## Quickstart (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismGit-27B-GGUF:Q4_K_M --port 8080 -c 8192
```

```bash
ollama run hf.co/flintglass/PrismGit-27B-GGUF:Q4_K_M
```

## File
- `PrismGit-27B-Q4_K_M.gguf` (`15.59 GB`, `Q4_K_M`)

## License
Apache-2.0
