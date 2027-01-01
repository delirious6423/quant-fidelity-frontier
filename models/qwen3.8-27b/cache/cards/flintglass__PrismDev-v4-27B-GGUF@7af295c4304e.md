---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
datasets:
- flintglass/PrismGHA-Hard-Corpus
- flintglass/PrismK8s-Hard-Corpus
- flintglass/PrismDocker-Hard-Corpus
- flintglass/PrismTerraform-Hard-Corpus
- flintglass/PrismProto-Hard-Corpus
- flintglass/PrismPostgres-Hard-Corpus
- flintglass/PrismCEL-Hard-Corpus
- flintglass/PrismPromQL-Hard-Corpus
- flintglass/PrismNginx-Hard-Corpus
- flintglass/PrismCFN-Hard-Corpus
- flintglass/PrismCompose-Hard-Corpus
- flintglass/PrismAnsible-Hard-Corpus
- flintglass/PrismGitLabCI-Hard-Corpus
- flintglass/PrismOPA-Hard-Corpus
- flintglass/PrismHelm-Hard-Corpus
- flintglass/PrismGo-Hard-Corpus
- flintglass/PrismRust-Hard-Corpus
- flintglass/PrismTS-Hard-Corpus
- flintglass/PrismFastAPI-Hard-Corpus
- flintglass/PrismCpp-Hard-Corpus
- flintglass/PrismShell-Hard-Corpus
- flintglass/PrismDuckDB-Hard-Corpus
- flintglass/PrismJQ-Hard-Corpus
- flintglass/PrismC-Hard-Corpus
- flintglass/PrismJava-Hard-Corpus
- flintglass/PrismNumPy-Hard-Corpus
- flintglass/PrismPyTorch-Hard-Corpus
- flintglass/PrismSQLite-Hard-Corpus
- flintglass/PrismAsync-Hard-Corpus
- flintglass/PrismGit-Hard-Corpus
language:
- en
tags:
- gguf
- quantized
- llama.cpp
- ollama
- prismdev-v4
- devops
- c17
- cpp
- java
- go
- rust
- typescript
- pytorch
- numpy
- sqlite
- asyncio
- git
- bash
- duckdb
- jq
- compiler-verified
- flintglass
---

# Flintglass `PrismDev-v4-27B-GGUF` (Standalone `Q4_K_M` — Wave 63, 30 Live Engines)

Standalone merged `Q4_K_M` GGUF (`PrismDev-v4-27B-Q4_K_M.gguf`, **`15.59 GB`**) for **`flintglass/PrismDev-v4-27B`**. PEFT LoRA adapter: **[`flintglass/PrismDev-v4-27B`](https://huggingface.co/flintglass/PrismDev-v4-27B)**.

## Run Locally (`llama.cpp` / Ollama)

```bash
llama-server -hf flintglass/PrismDev-v4-27B-GGUF:Q4_K_M --port 8080 -c 8192
# Or with Ollama:
ollama run hf.co/flintglass/PrismDev-v4-27B-GGUF:Q4_K_M
```

## Overview

**`flintglass/PrismDev-v4-27B`** (Wave 63, `27B Dense`) is a 100% Apache-2.0 **Unified 30-Engine Full-Stack Cloud, IaC, Systems Compiler, Scientific ML, Database & CLI Super-Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) across **30 live real-compiler / real-validator / real-runtime engines** (`16,500` execution-verified training tasks):

- **15 Cloud, DevOps, Policy & IaC Engines:** GitHub Actions, Kubernetes YAML, Dockerfiles, Terraform HCL2, Google `protoc` Proto3/gRPC, PostgreSQL 17 `libpg_query`, Google CEL, Rust `promql-parser` + TSDB, NGINX `crossplane`, AWS `cfn-lint`, Compose Spec, Red Hat `ansible-core`, GitLab CI, CNCF OPA v1.0.1 Rego, CNCF Helm v3.16.4
- **8 Systems, JVM & Async Backend Compilers:** GCC C17 (`-Werror -fsanitize=undefined`), GCC C++20 (`-Werror -fsanitize=undefined -D_GLIBCXX_DEBUG`), OpenJDK 21 (`javac --release 21 -Xlint:all -Werror` + `java -ea`), Go 1.23.4 (`go vet` + `go test -race`), Rust 1.84.0 (`rustc -D warnings` + `forbid(unsafe_code)`), TypeScript 5.7.2 (`tsc --strict` + Node 22), Python FastAPI (`TestClient` + Pydantic v2), and Python 3.10 `asyncio` Concurrency
- **2 Scientific ML & Tensor Engines:** Live vectorized NumPy + SciPy and live PyTorch 2.x forward + autograd verification
- **5 Linux SRE, Database & CLI Engines:** Official `shellcheck v0.10.0` + live sandboxed `bash -euo pipefail`, live `DuckDB 1.5.6` analytical SQL, live `SQLite 3.40+` (FTS5/JSON1/CTEs/STRICT/Triggers), official `jq-1.7.1`, and live `git` CLI repository operations

## Verified 30-Engine Held-Out Results (`n=1,200`, Identical Base vs Trained)

- **30-Domain Macro Pass@1:** `57.33%` -> **`73.83%`** (**`+16.50 pts`**)
- **Average Output Tokens:** `790.4` -> **`671.3`** (**`+15.1%` token reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`); Regressions (4/30): postgres, jq, numpy, git

| Domain / Live Verification Engine | Base Pass@1 | `PrismDev-v4-27B` Pass@1 | Delta | Top Single-Domain Frontier Ref (`n=500`) |
|---|---:|---:|---:|---:|
| **PrismGHA (GitHub Actions CI/CD)** | 82.50% | **85.00%** | **+2.50 pts** | - |
| **PrismK8s (Kubernetes Multi-Doc YAML)** | 95.00% | **100.00%** | **+5.00 pts** | - |
| **PrismDocker (Multi-Stage Dockerfiles)** | 85.00% | **97.50%** | **+12.50 pts** | - |
| **PrismTerraform (AWS/GCP/Azure HCL2)** | 70.00% | **82.50%** | **+12.50 pts** | GPT-OSS-120B (87.60%) |
| **PrismProto (protoc Proto3 + gRPC)** | 55.00% | **90.00%** | **+35.00 pts** | DeepSeek-V3.2 (86.60%) |
| **PrismPostgres (libpg_query PG17 + RLS)** | 100.00% | **97.50%** | **-2.50 pts** | Gemma-4-31B-IT (99.80%) |
| **PrismCEL (Google CEL Policy 12-Case)** | 77.50% | **90.00%** | **+12.50 pts** | Qwen3.8-27B (90.00%) |
| **PrismPromQL (Rust promql-parser + TSDB)** | 62.50% | **70.00%** | **+7.50 pts** | Gemma-4-31B-IT (68.00%) |
| **PrismNginx (NGINX Inc. crossplane AST)** | 90.00% | **100.00%** | **+10.00 pts** | Qwen3.8-27B (89.20%) |
| **PrismCFN (AWS Labs cfn-lint CloudFormation)** | 35.00% | **100.00%** | **+65.00 pts** | DeepSeek-V3.2 (49.60%) |
| **PrismCompose (Compose Spec Draft 2020-12)** | 97.50% | **100.00%** | **+2.50 pts** | DeepSeek-V3.2 (100.00%) |
| **PrismAnsible (Red Hat ansible-core Playbooks)** | 65.00% | **100.00%** | **+35.00 pts** | Gemma-4-31B-IT (77.60%) |
| **PrismGitLabCI (GitLab Draft-07 Schema + DAG)** | 85.00% | **100.00%** | **+15.00 pts** | DeepSeek-V3.2 (88.20%) |
| **PrismOPA (CNCF OPA v1.0.1 Rego v1 12-Case)** | 37.50% | **77.50%** | **+40.00 pts** | Gemma-4-31B-IT (50.60%) |
| **PrismHelm (CNCF Helm v3.16.4 3-Env K8s Charts)** | 27.50% | **85.00%** | **+57.50 pts** | Qwen3.6-35B-A3B (57.80%) |
| **PrismGo (Go 1.23.4 go vet + go test -race)** | 72.50% | **87.50%** | **+15.00 pts** | GPT-OSS-120B (80.40%) |
| **PrismRust (Rust 1.84.0 rustc -D warnings + forbid(unsafe))** | 27.50% | **55.00%** | **+27.50 pts** | - |
| **PrismTS (TypeScript 5.7.2 tsc --strict + Node 22)** | 55.00% | **67.50%** | **+12.50 pts** | Gemma-4-31B-IT (59.20%) |
| **PrismFastAPI (Python FastAPI TestClient + Pydantic v2)** | 72.50% | **87.50%** | **+15.00 pts** | Qwen3.8-27B (61.40%) |
| **PrismCpp (GCC C++20 -Werror -fsanitize=undefined)** | 37.50% | **62.50%** | **+25.00 pts** | Gemma-4-31B-IT (61.40%) |
| **PrismShell (ShellCheck v0.10.0 + Live Bash -euo pipefail)** | 15.00% | **62.50%** | **+47.50 pts** | Qwen3.6-35B-A3B (35.20%) |
| **PrismDuckDB (Live DuckDB 1.5.6 Analytical SQL)** | 30.00% | **47.50%** | **+17.50 pts** | Gemma-4-31B-IT (37.40%) |
| **PrismJQ (Official jq-1.7.1 JSON Pipelines)** | 17.50% | **10.00%** | **-7.50 pts** | Qwen3.8-27B (13.20%) |
| **PrismC (GCC C17 -Werror -fsanitize=undefined)** | 15.00% | **25.00%** | **+10.00 pts** | Gemma-4-31B-IT (43.13%) |
| **PrismJava (OpenJDK 21 javac -Xlint:all -Werror + java -ea)** | 45.00% | **65.00%** | **+20.00 pts** | Gemma-4-31B-IT (55.40%) |
| **PrismNumPy (Live Vectorized NumPy + SciPy)** | 50.00% | **40.00%** | **-10.00 pts** | Gemma-4-31B-IT (77.00%) |
| **PrismPyTorch (Live PyTorch 2.x Forward + Autograd)** | 40.00% | **47.50%** | **+7.50 pts** | Gemma-4-31B-IT (59.40%) |
| **PrismSQLite (Live SQLite 3.40+ FTS5/JSON1/CTEs/STRICT)** | 70.00% | **70.00%** | **+0.00 pts** | Qwen3.8-27B (67.00%) |
| **PrismAsync (Live Python 3.10 asyncio Concurrency)** | 37.50% | **50.00%** | **+12.50 pts** | Gemma-4-31B-IT (51.20%) |
| **PrismGit (Live git CLI Repo Operations & Plumbing)** | 70.00% | **62.50%** | **-7.50 pts** | Gemma-4-31B-IT (70.20%) |
| **30-Domain Macro Average** (`n=1,200`) | **57.33%** | **73.83%** | **+16.50 pts** | — |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained exclusively on Flintglass Apache-2.0 execution-verified synthetic corpora (zero GPL/proprietary code).
- **Synthetic Distribution Disclosure:** Evaluated on `40` held-out tasks per domain (`n=1,200` total) across self-contained single-artifact/single-module tasks; frontier reference columns reflect full `n=500` held-out splits on each individual corpus.

