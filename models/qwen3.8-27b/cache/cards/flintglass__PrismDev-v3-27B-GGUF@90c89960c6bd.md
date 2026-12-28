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
language:
- en
tags:
- gguf
- quantized
- llama.cpp
- ollama
- prismdev-v3
- devops
- cpp
- go
- rust
- typescript
- bash
- duckdb
- jq
- compiler-verified
- flintglass
---

# Flintglass `PrismDev-v3-27B-GGUF` (Standalone `Q4_K_M` — Wave 56, 23 Live Engines)

Standalone merged `Q4_K_M` GGUF (`PrismDev-v3-27B-Q4_K_M.gguf`, **`15.84 GB`**) for **`flintglass/PrismDev-v3-27B`**. PEFT LoRA adapter: **[`flintglass/PrismDev-v3-27B`](https://huggingface.co/flintglass/PrismDev-v3-27B)**.

## Run Locally (`llama.cpp` / Ollama)

```bash
llama-cli -hf flintglass/PrismDev-v3-27B-GGUF:PrismDev-v3-27B-Q4_K_M.gguf -p "Write a strict C++20 ring buffer / Terraform / Helm / DuckDB / jq solution..." -n 1024
# Or with Ollama:
ollama run hf.co/flintglass/PrismDev-v3-27B-GGUF:Q4_K_M
```

## Overview

**`flintglass/PrismDev-v3-27B`** (Wave 56, `27B`) is a 100% Apache-2.0 **Unified 23-Engine Full-Stack Cloud, IaC, Systems Compiler, Shell & Data Super-Specialist** fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) across **23 live real-compiler / real-validator / real-runtime engines** (`8,050` execution-verified training tasks):

- **15 Cloud, DevOps, Policy & IaC Engines:** GitHub Actions, Kubernetes YAML, Dockerfiles, Terraform HCL2, Google `protoc` Proto3/gRPC, PostgreSQL 17 `libpg_query`, Google CEL, Rust `promql-parser` + TSDB, NGINX `crossplane`, AWS `cfn-lint`, Compose Spec, Red Hat `ansible-core`, GitLab CI, CNCF OPA v1.0.1 Rego, CNCF Helm v3.16.4
- **5 Systems & Backend Compilers:** GCC C++20 (`-Werror -fsanitize=undefined -D_GLIBCXX_DEBUG`), Go 1.23.4 (`go vet` + `go test -race`), Rust 1.84.0 (`rustc -D warnings` + `forbid(unsafe_code)`), TypeScript 5.7.2 (`tsc --strict` + Node 22), Python FastAPI (`TestClient` + Pydantic v2)
- **3 Linux SRE, Analytical SQL & JSON CLI Engines:** Official `shellcheck v0.10.0` + live sandboxed `bash -euo pipefail`, live `DuckDB 1.5.6` analytical SQL, and official `jq-1.7.1` JSON transformation pipelines

## Verified 23-Engine Held-Out Results (`n=1,150`, Identical Base vs Trained)

- **23-Domain Macro Pass@1:** `60.00%` -> **`80.17%`** (**`+20.17 pts`**)
- **Average Output Tokens:** `812.0` -> **`672.3`** (**`+17.2%` token reduction**)
- **Checkpoint Selection:** Strict `validation`-only selection (`best_epoch=1`); Regressions: postgres, compose, jq

| Domain / Live Verification Engine | Base Pass@1 | `PrismDev-v3-27B` Pass@1 | Delta | Top Single-Domain Frontier Ref (`n=500`) |
|---|---:|---:|---:|---:|
| **PrismGHA (GitHub Actions CI/CD)** | 76.00% | **86.00%** | **+10.00 pts** | - |
| **PrismK8s (Kubernetes Multi-Doc YAML)** | 96.00% | **100.00%** | **+4.00 pts** | - |
| **PrismDocker (Multi-Stage Dockerfiles)** | 84.00% | **96.00%** | **+12.00 pts** | - |
| **PrismTerraform (AWS/GCP/Azure HCL2)** | 68.00% | **84.00%** | **+16.00 pts** | GPT-OSS-120B (87.60%) |
| **PrismProto (protoc Proto3 + gRPC)** | 40.00% | **94.00%** | **+54.00 pts** | DeepSeek-V3.2 (86.60%) |
| **PrismPostgres (libpg_query PG17 + RLS)** | 100.00% | **98.00%** | **-2.00 pts** | Gemma-4-31B-IT (99.80%) |
| **PrismCEL (Google CEL Policy 12-Case)** | 86.00% | **96.00%** | **+10.00 pts** | Qwen3.8-27B (90.00%) |
| **PrismPromQL (Rust promql-parser + TSDB)** | 58.00% | **82.00%** | **+24.00 pts** | Gemma-4-31B-IT (68.00%) |
| **PrismNginx (NGINX Inc. crossplane AST)** | 92.00% | **100.00%** | **+8.00 pts** | Qwen3.8-27B (89.20%) |
| **PrismCFN (AWS Labs cfn-lint CloudFormation)** | 34.00% | **100.00%** | **+66.00 pts** | DeepSeek-V3.2 (49.60%) |
| **PrismCompose (Compose Spec Draft 2020-12)** | 98.00% | **94.00%** | **-4.00 pts** | DeepSeek-V3.2 (100.00%) |
| **PrismAnsible (Red Hat ansible-core Playbooks)** | 64.00% | **100.00%** | **+36.00 pts** | Gemma-4-31B-IT (77.60%) |
| **PrismGitLabCI (GitLab Draft-07 Schema + DAG)** | 84.00% | **100.00%** | **+16.00 pts** | DeepSeek-V3.2 (88.20%) |
| **PrismOPA (CNCF OPA v1.0.1 Rego v1 12-Case)** | 36.00% | **68.00%** | **+32.00 pts** | Gemma-4-31B-IT (50.60%) |
| **PrismHelm (CNCF Helm v3.16.4 3-Env K8s Charts)** | 30.00% | **88.00%** | **+58.00 pts** | Qwen3.6-35B-A3B (57.80%) |
| **PrismGo (Go 1.23.4 go vet + go test -race)** | 66.00% | **90.00%** | **+24.00 pts** | GPT-OSS-120B (80.40%) |
| **PrismRust (Rust 1.84.0 rustc -D warnings + forbid(unsafe))** | 34.00% | **50.00%** | **+16.00 pts** | - |
| **PrismTS (TypeScript 5.7.2 tsc --strict + Node 22)** | 52.00% | **56.00%** | **+4.00 pts** | Gemma-4-31B-IT (59.20%) |
| **PrismFastAPI (Python FastAPI TestClient + Pydantic v2)** | 78.00% | **88.00%** | **+10.00 pts** | Qwen3.8-27B (61.40%) |
| **PrismCpp (GCC C++20 -Werror -fsanitize=undefined)** | 42.00% | **68.00%** | **+26.00 pts** | Gemma-4-31B-IT (61.40%) |
| **PrismShell (ShellCheck v0.10.0 + Live Bash -euo pipefail)** | 12.00% | **58.00%** | **+46.00 pts** | Qwen3.6-35B-A3B (35.20%) |
| **PrismDuckDB (Live DuckDB 1.5.6 Analytical SQL)** | 32.00% | **38.00%** | **+6.00 pts** | Gemma-4-31B-IT (37.40%) |
| **PrismJQ (Official jq-1.7.1 JSON Pipelines)** | 18.00% | **10.00%** | **-8.00 pts** | Qwen3.8-27B (13.20%) |
| **23-Domain Macro Average** (`n=1,150`) | **60.00%** | **80.17%** | **+20.17 pts** | — |

## Provenance, Licensing & Synthetic Distribution Disclosure

- **100% Apache-2.0:** Trained exclusively on Flintglass Apache-2.0 execution-verified synthetic corpora (zero GPL/proprietary code).
- **Synthetic Distribution Disclosure:** Evaluated on `50` held-out tasks per domain (`n=1,150` total) across self-contained single-artifact/single-module tasks; frontier reference columns reflect full `n=500` held-out splits on each individual corpus.

