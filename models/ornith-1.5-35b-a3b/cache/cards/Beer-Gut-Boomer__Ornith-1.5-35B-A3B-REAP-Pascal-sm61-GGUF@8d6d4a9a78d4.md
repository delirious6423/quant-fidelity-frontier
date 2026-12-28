---
license: apache-2.0
base_model: ornith-ai/Ornith-1.5-35B-A3B
tags:
  - gguf
  - pascal
  - sm_61
  - dp4a
  - imatrix
  - pascal-factory
  - beer-gut-boomer
  - reap
  - kl-dora
  - dora
  - fp64-imatrix
  - pascal-requant
---

# Ornith-1.5-35B-A3B-REAP-Pascal-sm61-GGUF

> **🔥 HOT OFF THE PRESS — Community Testing Release (Pre-`N=200`):** Freshly verified clean by `pf-foundry` (`issues=0`, zero `IQ*`/`Q3_K`/`Q5_K`/`BF16`/`F16`, zero on-disk `F64`). **No full `N=200` benchmark suite has been run on these newly added weights yet** — we are releasing them early so Pascal `sm_61` community testers can run & share `GSM8K`, `ARC-C`, `MMLU-Pro`, and `HumanEval` results in parallel!

<!-- PF_OPT_PROVENANCE_START -->
## Pascal Factory Optimization Provenance

**Highest Optimization Tier in This Repository:** **`Tier-4 · Tuned-Teacher REAP + Post-REAP KL-DoRA + FP64 I-Matrix -> Pascal Requant`**

| Tier | Pipeline Performed |
| --- | --- |
| **`Tier-1`** | **Pascal Requant Only** — Pure `sm_61` linear format conversion (`Q4_K`/`Q4_1`/`Q6_K`/`Q8_0` + `F32` norms/routers/SSM; zero `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`/`F64`), no `FP64` I-Matrix, no LoRA/DoRA. |
| **`Tier-2`** | **`FP64` I-Matrix -> Pascal Requant** — `FP64`-accumulated `imatrix` calibration on high-precision weights followed by single-pass Pascal `sm_61` requantization (no LoRA/DoRA). |
| **`Tier-3`** | **`FP64` I-Matrix + Adapter Tuning (`DoRA` / `QDoRA` / `LoRA` / `QLoRA`) + `FP64` Merge -> Pascal Requant** — Exact verified adapter method merged in `FP64` + `FP64` `imatrix` -> single-pass Pascal `sm_61` requantization. |
| **`Tier-4`** | **Tuned-Teacher REAP + Post-REAP Recovery DoRA (`KL-DoRA`) + `FP64` I-Matrix -> Pascal Requant** — `FP64` REAP expert pruning after `FP64` I-Matrix + DoRA teacher tuning, followed by post-REAP `KL-DoRA` accuracy-recovery training (`FP64` merge) + `FP64` I-Matrix -> single-pass Pascal `sm_61` requantization. |

### Per-File Optimization Breakdown

| GGUF File / Shard Set | Size | Optimization Tier Performed | Exact Pipeline Details |
| --- | ---: | --- | --- |
| `ornith-1.5-35b-a3b-reap128-PF-128K-Q4_K_M.gguf` | 10.68 GiB | `Tier-4 · Tuned-Teacher REAP + Post-REAP KL-DoRA + FP64 I-Matrix -> Pascal Requant` | 128/256 experts via Lasby FP64 REAP saliency on DoRA teacher + post-REAP KL-DoRA [FP64 merge] + F32-master FP64 I-Matrix |
| `ornith-1.5-35b-a3b-reap160-PF-128K-Q4_K_M.gguf` | 12.85 GiB | `Tier-4 · Tuned-Teacher REAP + Post-REAP KL-DoRA + FP64 I-Matrix -> Pascal Requant` | 160/256 experts via Lasby FP64 REAP saliency on DoRA teacher + post-REAP KL-DoRA [FP64 merge] + F32-master FP64 I-Matrix |
| `ornith-1.5-35b-a3b-reap192-PF-128K-Q4_K_M.gguf` | 15.03 GiB | `Tier-4 · Tuned-Teacher REAP + Post-REAP KL-DoRA + FP64 I-Matrix -> Pascal Requant` | 192/256 experts via Lasby FP64 REAP saliency on DoRA teacher + post-REAP KL-DoRA [FP64 merge] + F32-master FP64 I-Matrix |
<!-- PF_OPT_PROVENANCE_END -->

Pure NVIDIA Pascal (`sm_61`) GGUF v3 build of [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B), engineered and audited by **Pascal Factory by Beer_Gut_Boomer**.

## Files in This Repository

| File | Size | SHA-256 (prefix) | Audit |
| --- | ---: | --- | --- |
| `ornith-1.5-35b-a3b-reap128-PF-128K-Q4_K_M.gguf` | 10.68 GiB | `0c35e9ae5e278132...` | issues=0, arch=`qwen35moe`, n=753 |
| `ornith-1.5-35b-a3b-reap160-PF-128K-Q4_K_M.gguf` | 12.85 GiB | `7b13d01aaa738973...` | issues=0, arch=`qwen35moe`, n=753 |
| `ornith-1.5-35b-a3b-reap192-PF-128K-Q4_K_M.gguf` | 15.03 GiB | `d03d84996bd502c2...` | issues=0, arch=`qwen35moe`, n=753 |

> **Naming note:** `-Q4_K_M.gguf` filenames use the standard `Q4_K_M` tag so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect the 4-bit variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q4_1` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

## Quick Verification
```bash
sha256sum -c SHA256SUMS.txt
```

- **Complete Suite:** [Pascal Factory Collection](https://huggingface.co/Beer-Gut-Boomer/pascal-sm-61-tuned-llm-and-engine-suite-6b201cb3437f5c528d392120)
- **Visual `sm_61` Hub:** https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html
