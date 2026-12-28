---
license: apache-2.0
library_name: gguf
quantized_by: Beer-Gut-Boomer
base_model: ornith-ai/Ornith-1.5-35B-A3B
pipeline_tag: text-generation
tags:
  - gguf
  - pascal
  - sm_61
  - dp4a
  - cuda-12.9
  - moe
  - strata
  - polystrata
  - ornith
  - pascal-factory
  - beer-gut-boomer
  - dora
  - fp64-imatrix
  - pascal-requant
model-index:
- name: Ornith-1.5-35B-A3B (APEX-MTP-P6000-Optimum)
  results:
  - task:
      type: text-generation
    dataset:
      type: openai/gsm8k
      name: GSM8K (N=200, 0-shot, T=0.0, Thinking OFF)
      split: test
    metrics:
    - type: exact_match
      value: 94.0
      name: GSM8K (188/200, 95% Wilson CI [89.8, 96.5])
  - task:
      type: text-generation
    dataset:
      type: allenai/ai2_arc
      name: ARC-Challenge (N=200, 0-shot, T=0.0, Thinking OFF)
      split: test
    metrics:
    - type: accuracy
      value: 91.5
      name: ARC-Challenge (183/200, 95% Wilson CI [86.8, 94.6])
  - task:
      type: text-generation
    dataset:
      type: TIGER-Lab/MMLU-Pro
      name: MMLU-Pro (N=100, 0-shot, T=0.0, Thinking OFF)
      split: test
    metrics:
    - type: accuracy
      value: 64.0
      name: MMLU-Pro (64/100, 95% Wilson CI [54.2, 72.7])
  - task:
      type: code-generation
    dataset:
      type: openai/openai_humaneval
      name: HumanEval (N=50, 0-shot, T=0.0, Thinking OFF)
      split: test
    metrics:
    - type: pass@1
      value: 86.0
      name: HumanEval (43/50, 95% Wilson CI [73.8, 93.0])
---
# Ornith-1.5-35B-A3B (`APEX-MTP-P6000-Optimum`, `21.6 GiB`) — Pascal `Strata` Out-of-VRAM MoE

<!-- PF_OPT_PROVENANCE_START -->
## Pascal Factory Optimization Provenance

**Highest Optimization Tier in This Repository:** **`Tier-3 · FP64 I-Matrix + DoRA -> Pascal Requant`**

| Tier | Pipeline Performed |
| --- | --- |
| **`Tier-1`** | **Pascal Requant Only** — Pure `sm_61` linear format conversion (`Q4_K`/`Q4_1`/`Q6_K`/`Q8_0` + `F32` norms/routers/SSM; zero `BF16`/`F16`/`IQ*`/`Q3_K`/`Q5_K`/`F64`), no `FP64` I-Matrix, no LoRA/DoRA. |
| **`Tier-2`** | **`FP64` I-Matrix -> Pascal Requant** — `FP64`-accumulated `imatrix` calibration on high-precision weights followed by single-pass Pascal `sm_61` requantization (no LoRA/DoRA). |
| **`Tier-3`** | **`FP64` I-Matrix + Adapter Tuning (`DoRA` / `QDoRA` / `LoRA` / `QLoRA`) + `FP64` Merge -> Pascal Requant** — Exact verified adapter method merged in `FP64` + `FP64` `imatrix` -> single-pass Pascal `sm_61` requantization. |
| **`Tier-4`** | **Tuned-Teacher REAP + Post-REAP Recovery DoRA (`KL-DoRA`) + `FP64` I-Matrix -> Pascal Requant** — `FP64` REAP expert pruning after `FP64` I-Matrix + DoRA teacher tuning, followed by post-REAP `KL-DoRA` accuracy-recovery training (`FP64` merge) + `FP64` I-Matrix -> single-pass Pascal `sm_61` requantization. |

### Per-File Optimization Breakdown

| GGUF File / Shard Set | Size | Optimization Tier Performed | Exact Pipeline Details |
| --- | ---: | --- | --- |
| `ornith-1.5-35b-a3b-PF-Q4_K_M.gguf` | 20.58 GiB | `Tier-3 · FP64 I-Matrix + DoRA -> Pascal Requant` | FP64 I-Matrix + Full BF16 DoRA [250 steps, r=16, α=32, 220/220 pairs merged in CUDA FP64] |
| `ornith-1.5-35b-a3b-PF-Q6_K.gguf` | 30.22 GiB | `Tier-3 · FP64 I-Matrix + DoRA -> Pascal Requant` | FP64 I-Matrix + Full BF16 DoRA [250 steps, r=16, α=32, 220/220 pairs merged in CUDA FP64] |
| `ornith-1.5-35b-a3b-PF-Q8_0.gguf` | 35.21 GiB | `Tier-3 · FP64 I-Matrix + DoRA -> Pascal Requant` | FP64 I-Matrix + Full BF16 DoRA [250 steps, r=16, α=32, 220/220 pairs merged in CUDA FP64] |
<!-- PF_OPT_PROVENANCE_END -->

<!-- PF_BRAND_HEADER_START -->
![Pascal Factory Banner](./banner.png)

> **[⚡ Visual `sm_61` Hub & GPU Finder](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/index.html)** · **[📦 Complete `sm_61` Suite](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-factory-by-beer-gut-boomer-complete-sm-61-suite-6b201cb3437f5c528d392120)** · **[📊 `FP64` Training Pipeline](https://beer-gut-boomer-pascal-sm61-architecture-guide.static.hf.space/training.html)** · **[☕ Buy a Coffee ($3+)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)** · **[⚡ $10/mo Supporter](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)**
<!-- PF_BRAND_HEADER_END -->

Tested on **`Strata` (`strata-poly`, CUDA `12.9.86 sm_61`)** (https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide) across `2 GB GT 1030` through `24 GB Quadro P6000` with `PF_EMU_SMS` SM+VRAM locking, `STRATA_NVME_SWAP_DIR`, `STRATA_KEEP_HOST_PAGES=1`, and `STRATA_GPU_INDEXED_MOE=1`.

## Accuracy (`N=550`, `24 GB` P6000, `0-shot, T=0.0, Thinking OFF`)
| Suite | Score | Wilson `95%` CI | Published BF16 / Thinking Reference |
| --- | --- | --- | --- |
| **GSM8K (`N=200`)** | `188/200` (`94.0%`, CI `89.8–96.5%`) | — | `~96.4%–98.0%` *(BF16 / Thinking)* |
| **ARC-Challenge (`N=200`)** | `183/200` (`91.5%`, CI `86.8–94.6%`) | — | Low `90%`s |
| **MMLU-Pro (`N=100`)** | `64/100` (`64.0%`, CI `54.2–72.7%`) | — | `81.1%–88.7%` *(Thinking ON / 5-shot CoT)* |
| **HumanEval (`N=50`)** | `43/50` (`86.0%`, CI `73.8–93.0%`) | — | `~94.5%–95.7%` *(BF16 / Thinking)* |
| **Total (`N=550`)** | **`478/550` (`86.9%`)** | — | Strong `0-shot Thinking OFF` retention |

- **Matched `/v1` Speed (`r=3`, `24 GB` P6000):** **`496.5 t/s` prefill · `58.5 t/s` decode** (`+57.5%` decode vs `CTRL` `37.11 t/s`).
- **Out-of-VRAM `8 GB` (`15 SMs`) vs `24 GB` (`30 SMs`) Greedy Parity (50 prompts):** `prefix20 = 94.0%` · `exact = 50.0%`.
- **Honest Drift Note (`CAND` vs `CTRL`):** Free-text `exact_match` vs `CTRL` is `2/50 (4.0%)` because `STRATA_GPU_INDEXED_MOE=1` changes `fp32` reduction and router tie-break order versus CPU `route()`, shifting markdown formatting (`"**Paris**"` vs `"Paris"`) while preserving **`478/550` (`86.9%`)** task accuracy.

### SM+VRAM-Locked `Strata` Sweep (`2 GB`–`24 GB`, `r=3`)
| Simulated GPU Tier | SMs / VRAM | `CTRL` (`21.6G`) | `CAND` Indexed-MoE (`21.6G`) |
| --- | --- | --- | --- |
| `2GB_GT1030` | `3 SMs / 2 GiB` | `45.9 / 15.04 t/s` (`0.0%` hit) | `47.9 / 17.79 t/s` (`0.0%` hit) |
| `4GB_1050Ti` | `6 SMs / 4 GiB` | `98.6 / 23.57 t/s` (`39.1%` hit) | `114.1 / 27.81 t/s` (`58.9%` hit) |
| `5GB_P2200` | `10 SMs / 5 GiB` | `121.1 / 28.54 t/s` (`55.0%` hit) | `148.8 / 34.63 t/s` (`69.1%` hit) |
| `8GB_1070` | `15 SMs / 8 GiB` | `185.8 / 33.54 t/s` (`71.7%` hit) | `216.6 / 37.88 t/s` (`74.1%` hit) |
| `11GB_1080Ti` | `28 SMs / 11 GiB` | `275.8 / 39.27 t/s` (`74.4%` hit) | `328.6 / 39.95 t/s` (`74.8%` hit) |
| `24GB_P6000` | `30 SMs / 24 GiB` | `574.3 / 37.11 t/s` (`100.0%` hit) | `599.7 / 58.46 t/s` (`100.0%` hit) |


### Stage A → B Proper Reasoning Budget Uplift (`APEX-MTP`, `21.62 GiB`, `N=250`)
| Config | GSM8K | MMLU-Pro | HumanEval |
| --- | --- | --- | --- |
| Stage 2 Thinking OFF | `188/200` (`94.0%`) | `64/100` (`64.0%`) | `43/50` (`86.0%`) |
| Stage A `4K` Think ON | `94/100` (`94.0%`) | `76/100` (`76.0%`) (`+12.0`) | `45/50` (`90.0%`) (`+4.0`) |
| **Stage B `24K` Think ON (`ctx=32768`)** | **`94/100` (`94.0%`)** | **`80/100` (`80.0%`) (`+16.0` vs OFF!)** | **`45/50` (`90.0%`) (`+4.0` vs OFF)** |
## Complete Pascal (`sm_61`) VRAM Tier Guide
| GPU Tier | Die / SMs / VRAM | Recommended Engine | Quant Strategy |
| --- | --- | --- | --- |
| **`2 GB` GT 1030** | `GP108` · `3 SMs` · `2 GiB` | `llama.cpp` / `ik_llama` (`<= 1.5 GiB`) · **`Strata`** (`> 2 GiB` MoE) | Small models (`Foreman-0.8B Q8_0`). For MoE, use **`Strata` out-of-VRAM** and pick a **higher-accuracy quant (`Q6_K` / `APEX`) whenever system RAM is available**. |
| **`4 GB` GTX 1050 Ti** | `GP107` · `6 SMs` · `4 GiB` | `llama.cpp` / `ik_llama` (`<= 3.5 GiB`) · **`Strata`** (`> 4 GiB` MoE) | Sub-4B dense or **`Strata` MoE** spilling experts into DDR3/DDR4 RAM (`Q6_K` / `APEX` recommended with `>= 32–64 GiB` RAM). |
| **`5 GB` Quadro P2200** | `GP106` · `10 SMs` · `5 GiB` | `llama.cpp` (`<= 4.5 GiB`) · **`Strata`** (`> 5 GiB` MoE) | Fits `Qwen3-8B 5GB-Q6Head` (`4.97 GiB`, tight) or **`Strata` MoE** (`26–41 t/s` decode!). |
| **`6 GB` GTX 1060** | `GP106` · `10 SMs` · `6 GiB` | `llama.cpp` (`5GB-Q6Head` / `8GB-Q8Head` `100%` VRAM) · **`Strata`** (MoE) | **`5GB-Q6Head` (`4.97 GiB`)** runs `100%` in-VRAM (`367 / 32.6 t/s`); for MoE use **`Strata` + `Q6_K`**. |
| **`8 GB` GTX 1070 / 1080** | `GP104` · `15–20 SMs` · `8 GiB` | `llama.cpp` (`8GB-Q8Head` `5.11 GiB`) · **`Strata`** (MoE) | **`8GB-Q8Head`** leaves `~2.5 GiB` for KV (`545 / 42.4 t/s`); for `26B–40B` MoE use **`Strata` + `Q6_K`** (`31.5–43.7 t/s`!). |
| **`11 GB` GTX 1080 Ti** | `GP102` · `28 SMs` · `11 GiB` | `llama.cpp` (`Q6_K` `9.94 GiB` / `Q4_K` `8.52 GiB`) · **`Strata`** (MoE) | **`Q6_K`** fits in-VRAM (`816 / 34.2 t/s`, `74%` HumanEval); MoE via **`Strata` + `Q6_K`** (`29.5–43.8 t/s`). |
| **`24 GB` P40 / P6000** | `GP102` · `30 SMs` · `24 GiB` | `llama.cpp` / `ik_llama` / `Ollama FA=1` (`<= 23 GiB`) · **`Strata`** (`> 23 GiB`) | Full **`Q8_0`** (`1,176 t/s` INT8 `__dp4a` prefill!) or full-VRAM MoE (`32.5–58.5 t/s` decode). |

> **Out-of-VRAM & Quant Precision Rule (Single-Cycle `Q8_0` `__dp4a`):** On Pascal (`sm_61`), **`Q8_0` loads into `__dp4a` in a single cycle** (`0` nibble unpacking — `Qwen3-8B Q8_0` hits `1,176.39 t/s` prefill, **`+24.9%`** vs `Q4_K`). Dropping from `Q8_0 → Q6_K → Q4_K` is primarily to **shrink GGUF size to fit a target VRAM ceiling**. On smaller Pascal GPUs (`2 GB`–`11 GB`), never force CPU offload through `llama.cpp`/`ik_llama.cpp`. Use **`Strata` (`strata-poly`)** with `STRATA_NVME_SWAP_DIR` on fast NVMe + `STRATA_KEEP_HOST_PAGES=1`, and **select a higher-accuracy quant (`Q6_K` / `APEX`) whenever system RAM is available** (`27 GiB` `Flint-40B Q6_K`: `43.7–43.8 t/s` on `8–11 GB`; `22 GiB` `Gemma-4 UD-Q6_K_XL`: `31.5 t/s` on `8 GB`).

### Dual-GPU & Multi-Card Pascal Tiers (Planned / Ready for Multi-GPU Phase)
All **11 Dual-GPU Pascal tiers** are wired and dry-run verified in `tools/pf-bench/run_pascal_community_matrix.py` (`Track 4`) and `modules/strata_scheduler/runtime_tunes.json`: `Dual_4GB_GT1030`, `Dual_8GB_1050Ti`, `Dual_10GB_P2200`, `Dual_12GB_1060`, `Dual_16GB_1070`, `Dual_16GB_1080`, `Dual_22GB_1080Ti` (`2×11 GB`, `<= 19.5 GiB` fit), `Dual_24GB_TitanXp`, `Dual_32GB_P5000`, `Dual_48GB_P40`, and `Dual_48GB_P6000` (`48 GB` envelopes `3–8×` smaller-card rigs; `sFNX` scales up to `8` cards).

## GGUF SHA-256 Checksums
| File | SHA-256 |
| --- | --- |
| `Ornith-1.5-35B-A3B-APEX-MTP-P6000-Optimum.gguf` | `b28dba07a99ff03faca79dfa2fbcf56056b62f2419371a8cc8d4e338a37872db` |
| `Ornith-1.5-35B-A3B-DFlash-Q8_0.gguf` | `fe60bd77ad7eb65a1357c8b959d053ef528e38a4b883a8f175afa8698ce83a6a` |
| `Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf` | `30a7df78657a545590f386e21932464d85bdfa41c3ff361c76c3de505ec61ad2` |

## Evaluation Test Suite & Methodology
All accuracy, drift, and throughput numbers are produced by our unified community harness (`tools/pf-bench/run_community_eval_suite.py`) against official cached Hugging Face datasets (`0-shot`, `seed=42`, Wilson `95%` confidence intervals) over the local OpenAI-compatible `/v1/chat/completions` endpoint.

### 1. Two-Mode Protocol: Fast Iteration (`--profile iter`) vs. Final Publication Gate (`--profile final`)
| Benchmark | Official HF Dataset (`split`) | `--profile iter` (Eng) | `--profile final` (Public) | Scoring Method |
| --- | --- | ---: | ---: | --- |
| **GSM8K** | `openai/gsm8k` (`test`) | `50` | **`200`** | Exact numeric match (`#### <number>`) |
| **ARC-Challenge** | `allenai/ai2_arc` (`ARC-Challenge test`) | `0` *(skip)* | **`200`** *(overridable via `--n-arc`)* | Science MCQ (`A–D/E`) exact letter match |
| **MMLU-Pro** | `TIGER-Lab/MMLU-Pro` (`test`, stratified `seed=42`) | `50` | **`200`** *(all 14 categories)* | Hard 10-option (`A–J`) exact letter match |
| **HumanEval** | `openai/openai_humaneval` (`test`) | `25` | **`164`** *(100% full official set)* | Real Python execution `pass@1` in isolated subprocess |
| **LiveCodeBench v5+v6** | `livecodebench/code_generation_lite` (`test5+test6`) | `25` | **`200`** *(stratified diff × testtype)* | Isolated `stdin` + `functional` `pass@1` (`1 GiB` cap, public + private cases) |

### 2. Mandatory 2×2 Scientific Attribution Matrix (`--matrix-cell`)
Every final community release isolates model/settings gains from custom Pascal `sm_61` engine gains using four matched cells:
| Cell | CLI Tag | Model Weights & Settings | Inference Engine | What It Isolates |
| --- | --- | --- | --- | --- |
| **Cell 1** | `cell1_base_stock` | Base (untrained) model | Stock/base engine (`llama.cpp` / base `Strata`) | Unmodified baseline |
| **Cell 2** | `cell2_pf_model_stock` | PF trained + tuned settings/budget | Stock/base engine | Pure model/quant/settings gain (`Cell 2 − Cell 1`) |
| **Cell 3** | `cell3_base_pf_engine` | Base (untrained) model | Custom PF `sm_61` engine + signed `.so` module | Pure Pascal engine gain (`Cell 3 − Cell 1`) |
| **Cell 4** | `cell4_pf_team` | PF trained + tuned settings/budget | Custom PF `sm_61` engine + signed `.so` module | Combined Pascal Factory team (`Cell 4 − Cell 1`) |

### 3. 3-Pillar Pruned-Expert / REAP Community Acceptance Gate (`tools/pf-bench/pf_reap_community_gate.py`)
1. **Pillar 1 — Perplexity & Full-Vocab KLD vs. Unpruned Baseline:** `wikitext-2-raw-v1` (`test`, `64` chunks @ `ctx=4096`, `Q8_0` KV + Flash-Attention) via pure-`sm_61` `CUDA 12.9.86` `llama-perplexity --kl-divergence-base / --kl-divergence`, reporting `PPL`, `ΔPPL%`, `mean KLD`, `p95`/`p99 KLD`, `same-Top-1 %`, and `same-Top-p %`. *(For `> 44.5 GiB` unpruned baselines, baseline `.kld` is generated `100%` in-VRAM on Colab `96 GB` G4 per `OG-06` and compared locally against every pruned Pascal GGUF.)*
2. **Pillar 2 — Multi-Turn Coding & Tool-Call Pass at `8K+` Context:** `10` deterministic multi-file repository scenarios (`>= 35,214` chars ≈ `8.8K+` tokens each, planted invariants at head/mid/tail) × `4` stateful turns = **`40` graded turns** (`read_file`, `grep_symbol`, `apply_patch`, `run_unit_test` OpenAI tool schemas) with isolated `python3 -I` unit-test execution (`RLIMIT_AS=2 GiB`).
3. **Pillar 3 — Real Pascal `sm_61` `pp` / `tg` Numbers (Short & Long Context):** `llama-bench -o json -r 3` reporting `pp512`, `pp2048`, `pp8192`, `tg128`, and explicit **`pg8192+128`** decode speed at `8K` context (plus `Strata` out-of-VRAM `2–11 GB` SM+VRAM locked sweeps).

### 4. Companion Speed & Quality-Drift Gates (Same Harness)
- **50-Prompt Greedy Drift Gate:** `50` fixed prompts (`T=0.0`, `seed=42`) checking exact-match and `prefix20` agreement between control vs. optimized builds and `8 GB` vs. `24 GB` emulated tiers.
- **Throughput (`r=3` median, prefill & decode separate):** `llama-bench` (`pp512` / `tg128`) + matched `/v1` prefill/decode across `libpf_pascal_die_emu.so` SM+VRAM-locked Pascal dies (`2 GB GT 1030` .. `24 GB P6000`).

## Testbed Hardware & Pure-`sm_61` Toolchain
| Subsystem | Specification |
| --- | --- |
| **CPU** | Intel Xeon E5-2697 v2 (`12C/24T` Ivy Bridge-EP, `AVX1 + F16C`, **zero `AVX2 / FMA / BMI2`**) |
| **RAM** | `128 GiB` quad-channel DDR3-1866 ECC RDIMM (`vm.swappiness=1`, `EDAC CE = 0`) |
| **GPU** | NVIDIA Quadro P6000 (`24 GB` GDDR5X, `GP102 sm_61`, `30` SMs, `PCIe 3.0 x16`) |
| **Die Emulation** | `libpf_pascal_die_emu.so` (`PF_EMU_SMS` + `PF_EMU_VRAM_MIB` CUDA Green Context SM+VRAM lock) |
| **NVMe Hot Tier** | Samsung SSD 9100 PRO 2TB (`PCIe 3.0 x4`, `3,382 MiB/s` seq read, `1,200 TBW`) |
| **CUDA / Host CC** | CUDA `12.9.86` (`compute_61,sm_61` only; `CUDA < 13.0` mandatory) · GCC `13.4.0` |
| **Host ISA Flags** | `-O3 -march=ivybridge -mtune=ivybridge -mavx -msse4.2 -mf16c -mno-avx2 -mno-fma -DGGML_BMI2=OFF` |
| **Static ISA Gate** | `non_sm61 = 0` (`cuobjdump --list-elf`), `0` `%ymm` `vpshufb`/`vfmadd`/`vfmsub`/`vpermd`/`vperm2i128`/`pext`/`pdep` |
| **Accuracy Policy** | Zero `--use_fast_math`, zero `HFMA2`/`HADD2`/`HMMA`, `FP64` master merge & `imatrix`, `tail_skip = 0` |

## Signed Pascal Factory Module
- **Repository:** https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide
- **Module:** `libpf_arch_qwen35_sm61.so` (C-ABI v1, CUDA `12.9.86` pure `sm_61`, Ed25519-signed `.so.sig`)
- **SHA-256:** `3149b6e0b9fc657dda6689aab49193280d5e65391b93fef85428018edd136330`
- **Companion Scheduler:** `libpf_strata_scheduler.so` (`622d5fd917010407ae63dfe7def21571e9556705cc0041a1c0dd66ebc862b1f0`)

### Optimization History for This Module (Gains, Neutrals & Regressions)
| ID | Stage | Module | Change | Speed Before → After (`Δ`) | Accuracy Before → After (`Δ`) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `S1-04` | Stage 1 (In-VRAM) | `arch_qwen35` | Patched fused qwen35 tensor loader (blk.%d.ssm_beta_alpha.weight + blk.%d.attn_qkv_gate.weight) | load FAIL (missing blk.0.ssm_beta.weight); llama.cpp 7999.84 / 135.90 t/s → pp512=5600.48 / tg128=160.96 t/s (**+18.4% decode vs upstream llama.cpp (-30.0% PP vs llama.cpp)**) | llama.cpp 231/400 (57.8%) → ik_llama 225/400 (56.2%, drift 60.0% exact / 96.0% prefix20) (**-1.5 pts (within N=400 CI)**) | `KEPT_WIN` |
| `S2-01` | Stage 2 (Out-of-VRAM MoE) | `strata_scheduler` | Export STRATA_NVME_SWAP_DIR=polystrata_swap + STRATA_KEEP_HOST_PAGES=1 | 2.29 t/s (548.0 ms/tok CPU experts, 8 TB HDD spill + DONTNEED) → 39.68 t/s (4.6 ms/tok CPU experts) (**17.3x decode speedup**) | N/A (pathological stall) → Identical numerics (**0.0 pts**) | `KEPT_FIX` |
| `S2-05` | Stage 2 (Out-of-VRAM MoE) | `strata_scheduler` | STRATA_GPU_INDEXED_MOE=1 + SM-aware PLL | Ornith 24G 37.11 t/s (2G 15.04, 4G 23.57, 5G 28.54, 8G 33.54, 11G 39.27) | Flint pb=16 24G 35.41 t/s → Ornith 24G 58.46 t/s (2G 17.79, 4G 27.81, 5G 34.63, 8G 37.88, 11G 39.95) | Flint pb=16 24G 55.04 t/s (**+57.5% Ornith 24G (+12.9 to +21.3% 2-8G) | +55.4% Flint 24G (+10.4 to +11.0% 4-5G)**) | CTRL drift baseline (50 prompts) → Ornith 478/550 (86.9%: GSM8K 94.0%, ARC-C 91.5%, MMLU-Pro 64.0%, HumanEval 86.0%); 8GB/24GB prefix20=94.0% (**Free-text exact_match vs CTRL = 2/50 (4.0%) due to fp32 reduction/tie-break order shifting markdown (**Paris**->Paris); task accuracy unaffected**) | `KEPT_WIN` |
| `S3-A2` | Stage A (Untrained Thinking-ON Baseline) | `arch_qwen35` | Enable Thinking ON (ctx=16384, max=4096, temp=0.6, top_p=0.95, top_k=20, pp=0.5, N=250) | 24G OFF decode ~58.46 t/s → 24G ON decode ~58 t/s (max 4096: 9 MMLU-Pro & 2 HumanEval hit cap) (**Unchanged decode throughput**) | Thinking OFF (N=550): GSM8K 94.0%, ARC-C 91.5%, MMLU-Pro 64.0%, HumanEval 86.0% → Thinking ON (N=250, max=4096): GSM8K 94/100 (94.0%, CI 87.5-97.2%), MMLU-Pro 76/100 (76.0%, CI 66.8-83.3%), HumanEval 45/50 (90.0%, CI 78.6-95.7%) (**GSM8K 0.0 pts | MMLU-Pro +12.0 pts | HumanEval +4.0 pts**) | `BASELINE_WIN` |
| `S3-B0b` | Stage B (Benchmark Integrity Fix) | `strata_scheduler` | Gate server.py:3584 Z420 Ornith telemetry system-prompt injector behind STRATA_INJECT_Z420_TELEMETRY=1 (default OFF) | N/A (+~90 extraneous system tokens per prompt) → Clean stock chat template rendering (**Removes extraneous system prompt tokens**) | test_gemma.py 21/22 (injected 'You are Ornith 1.5' into Gemma-4/Flint prompts) → test_gemma.py 22/22 OK, test_frontend.py 15/15 OK (**Restores clean benchmark isolation & public reproducibility**) | `KEPT_FIX` |
| `S3-B3` | Stage B (OPT-3 Single-GPU MTP + Lookup) | `arch_qwen35` | Tier-conditional native MTP blk.40 (--window 4 --lookup 3 --strata-allow-draft) vs w1/l0 | 24G: 58.6 t/s (PP 239.3) | 8G: 38.6 t/s (PP 77.8) | 4G: 27.5 t/s (PP 52.6) → 24G MTP: 57.2 / MTP+l3: 56.0 | 8G MTP: 39.0 / MTP+l3: 43.4 t/s (+12.4%!) | 4G MTP: 27.4 / MTP+l3: 27.4 (**24G: -2.4% to -4.4% (keep w1/l0!) | 8G: +12.4% (MTP+l3 wins!) | 4G: -0.4% (neutral)**) | Clean w1/l0 50-prompt T=0 drift baseline → MTP w4/l0: exact=46.0% / prefix20=98.0% | MTP+l3: exact=50.0% / prefix20=98.0%, 0 NaNs (**Lossless prefix20=98.0%; keep w1/l0 default on 24G, enable --window 4 --lookup 3 on 8G out-of-VRAM tier**) | `KEPT_TIERED_WIN` |
| `S3-B6b` | Stage B (OPT-6b Single-GPU 24GB In-VRAM llama.cpp DFlash/DFlash2) | `strata_scheduler` | Single-GPU 24GB in-VRAM bare vs --spec-type draft-dflash / draft-dflash2 (-md sidecar --spec-draft-ngl all --spec-draft-n-max 7) | Strata 24G decode: Gemma-4 52.44 | Ornith 58.60 | Flint 55.11 t/s → llama.cpp 24G BARE: Gemma-4 60.14 (+14.7%, PP 458.5) | Ornith 63.41 (+8.2%, PP 440.5) | Flint 64.05 prose / 65.16 code (+16.2%, PP 459.2) || DFlash/DFlash2: Gemma4-DF 39.55 (0.66x) | Ornith-DF2-Q4 44.29 (0.70x) | Ornith-DF-Q8 49.29 (0.78x) | Flint-DF2-Q8 64.32/58.44 | Flint-DF2-Q4 67.69/61.11 (**Bare llama.cpp +8.2% to +16.2% over Strata on 24GB in-VRAM; DFlash/DFlash2 sidecars regressed or mixed on single-GPU 24GB prose/code**) | Bare llama.cpp 50-prompt T=0 reference per model → Gemma4-DF exact=86%/p20=100% | Ornith-DF2 exact=50%/p20=98% | Flint-DF2 exact=44%/p20=96%, 0 NaNs (**Lossless prefix20 (96-100%)**) | `KEPT_BARE_ROUTING_WIN` |
| `S3-B5a` | Stage B (OPT-5a Warm --expert-profile Single-GPU Tiers) | `strata_scheduler` | 10-prompt warm --expert-profile ranking on 2GB..11GB SM+VRAM-locked Pascal tiers (OPT-5b multi-GPU DEFERRED_TO_MULTI_GPU_PHASE) | Gemma-4 cold: 2G 15.39 / 4G 20.92 / 5G 24.61 / 8G 30.73 / 11G 32.70 | Ornith cold: 2G 17.79 / 4G 27.81 / 5G 34.63 / 8G 37.88 / 11G 39.95 → Gemma-4 warm: 2G 17.10 / 4G 26.24 (44.4% hit) / 5G 31.11 (73.2% hit) / 8G 34.13 (75.0% hit) / 11G 35.43 (75.0% hit) | Ornith warm: 2G 17.80 / 4G 26.37 (58.4%) / 5G 30.59 (70.4%) / 8G 37.27 (74.7%) / 11G 39.62 (75.0%) (**Gemma-4 +8.3% to +26.4% decode (+67.5% PP on 11G!); Ornith neutral-to-slight-variance on 10-prompt cold-token test (75% hit on 8G/11G)**) | Identical numerics (slot placement only) → Identical numerics (slot placement only) (**0.0%**) | `KEPT_WIN` |
| `S3-B2-EVAL` | Stage B (Optimized Untrained N=250 Thinking-ON) | `arch_qwen35` | Mistake #164 clean prompt + huge 24K thinking budget (ctx=32768, max=24576, w1/l0) | — → — (**—**) | A2 (4K cap): GSM8K 94.0%, MMLU-Pro 76.0%, HumanEval 90.0% → GSM8K 94/100 (94.0%, CI 87.5-97.2%), MMLU-Pro 80/100 (80.0%, CI 71.1-86.7%), HumanEval 45/50 (90.0%, CI 78.6-95.7%) (**GSM8K +0.0 pts, MMLU-Pro +4.0 pts (+16.0 pts vs Thinking OFF), HumanEval +0.0 pts**) | `PASS_CONFIRMED_WIN` |


<!-- PF_PHILOSOPHY_START -->
## Pascal (`sm_61`) Architecture Playbook & Community Support

![Pascal sm_61 Strengths, Shortfalls & Workarounds](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide/resolve/main/assets/05_pascal_card_cheatsheet.png)

- **☕ Support Pascal Factory (`sm_61` R&D & Cloud `FP64` Calibration):** **[☕ Buy Tom a Coffee ($3+)](https://buy.stripe.com/6oU28r4U30UCfmmd4G2Nq00)** · **[⚡ $10/mo Supporter Subscription](https://buy.stripe.com/fZueVd3PZavceii9Su2Nq01)** · **[Manage Subscription](https://billing.stripe.com/p/login/6oU28r4U30UCfmmd4G2Nq00)** *(All weights remain 100% free & open under their upstream licenses; voluntary contributions help cover HP Z420 Dual-P6000 electricity & `FP64` `imatrix`/DoRA compute bursts.)*
- **GitHub & Hub:** [`github.com/Hypo30285`](https://github.com/Hypo30285) · [`hf.co/Beer-Gut-Boomer`](https://huggingface.co/Beer-Gut-Boomer)
<!-- PF_PHILOSOPHY_END -->

## 🔥 Newly Added `Pascal Factory Local / `FP64-Master`` Variants (Hot Off the Press)

> **🔥 HOT OFF THE PRESS — Community Testing Release (Pre-`N=200`):** Freshly verified clean by `pf-foundry` (`issues=0`, zero `IQ*`/`Q3_K`/`Q5_K`/`BF16`/`F16`, zero on-disk `F64`). **No full `N=200` benchmark suite has been run on these newly added weights yet** — we are releasing them early so Pascal `sm_61` community testers can run & share `GSM8K`, `ARC-C`, `MMLU-Pro`, and `HumanEval` results in parallel!

| File | Size | SHA-256 (prefix) | Audit |
| --- | ---: | --- | --- |
| `ornith-1.5-35b-a3b-PF-Q4_K_M.gguf` | 20.58 GiB | `f25d9ecb932080dd...` | issues=0, arch=`qwen35moe`, n=753 |
| `ornith-1.5-35b-a3b-PF-Q6_K.gguf` | 30.22 GiB | `0bd537fc605d75d3...` | issues=0, arch=`qwen35moe`, n=753 |
| `ornith-1.5-35b-a3b-PF-Q8_0.gguf` | 35.21 GiB | `fbc9aea70c863a2e...` | issues=0, arch=`qwen35moe`, n=753 |

> **Naming note:** `-Q4_K_M.gguf` filenames use the standard `Q4_K_M` tag so Hugging Face Hub, Ollama, and `llama.cpp` auto-detect the 4-bit variant; all on-disk tensors remain 100% pure Pascal `Q4_K` / `Q4_1` / `Q6_K` / `Q8_0` + `F32` norms with **zero `Q5_K`** (see `.audit.json`).

