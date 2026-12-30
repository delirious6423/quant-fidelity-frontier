---
license: apache-2.0
library_name: infernix
pipeline_tag: text-generation
base_model:
  - azampatti/Qwen3.8-Flash-Next-FP4-Local-AZ
  - Qwen/Qwen3.8-Flash-Next
tags:
  - infernix
  - gameasset-infer
  - qwen3.8-flash-next
  - qwen4-exp
  - nvfp4
  - fastq
  - rht16
  - dflash2
  - speculative-decoding
  - dgx-spark
  - gb10
  - sm_121a
  - orca
  - abliterated
  - uncensored
---

# Qwen3.8-Flash-Next-125B-A5B-FP4-Local-AZ — FastQ-RHT16 Orca for NVIDIA DGX Spark (GB10)

Top-5 healed NVFP4 **`azampatti/Qwen3.8-Flash-Next-FP4-Local-AZ`** converted to **FastQ-RHT16** (`.infernix` + `.ngram`) with **native CUDA Orca abliteration**, paired with **`GameAsset-Infer`** (`CUDA 13.0 sm_121a`) custom **GB10 kernel optimizations** (**100% exact top-5 routed experts**, **zero `--expert-tail-skip`**, **zero `INFERNIX_DRAFT_EXPERT_PRUNE`**, **exact FP32 GDN recurrent state**, **2-term residual A4 prefill**, bit-exact deterministic kernels).

* **Spark Arena v2 Submission:** `sub1798649867021` (`@official/spark-arena-v2`, single NVIDIA DGX Spark GB10)
* **28-Task Sweep vs Prior Record (`0d95bd5a-dd01-42e6-a937-f4b911d8e6dd`):** **`24/28` decode wins** (**`178.48`** vs `164.23 tok/s` mean, **`+8.7%`**), **`3,094.8`** vs `2,877.5 tok/s` mean prefill (**`+7.6%`**) — **without** using lossy draft expert pruning (`INFERNIX_DRAFT_EXPERT_PRUNE=0`), FP16 GDN recurrent state, FP8 `hc-i8-residual`, or 1-term A4 prefill
* **Headline `tg128 @ d16384 (c2)`:** **`126.0 ± 0.8 tok/s`** in the 28-task run (`136.5 ± 4.7 tok/s` standalone 3-run; `d=4K c=2` **`144.5 tok/s`**, `d=8K c=2` **`137.7 tok/s`**, `d=32K c=2` **`136.0 tok/s`**, `d=0 c=10` **`299.9 tok/s`**, `d=8K c=10` **`299.7 tok/s`**, `d=65K c=10` **`283.8 tok/s`**, `d=100K c=10` **`257.5 tok/s`**)

> [!IMPORTANT]
> **Quality & Precision Update (replacing earlier `sub1798640761042`):**
> An earlier submission (`sub1798640761042`, `158.0 tok/s` headline) enabled aggressive draft-token expert pruning (`INFERNIX_DRAFT_EXPERT_PRUNE=0.28`), `--fast-path fp16-gdn-state`, `--fast-path hc-i8-residual`, and 1-term A4 prefill (`INFERNIX_PREFILL_*_A4_TERMS=1`). During extended single-user (`c=1`) long-context agentic coding (21K–195K tokens), `INFERNIX_DRAFT_EXPERT_PRUNE=0.28` zeroed out unshared top-5 routed experts on draft verification positions (whose average softmax weight is `0.20 < 0.28`) without renormalization, committing pruned hidden states into the KV/GDN cache and causing single-token identifier typos and reasoning loops; `--fast-path fp16-gdn-state` further accumulated 36-layer FP16 recurrent-state drift at >140K context.
>
> All recipes and benchmarks in this repository have been updated and re-benchmarked cleanly (`sub1798649867021`) with **`INFERNIX_DRAFT_EXPERT_PRUNE=0`**, **FP32 GDN recurrent state**, **BF16 HC residuals**, **2-term residual A4 prefill**, and lossless drafter tuning (`INFERNIX_DRAFT_TEMP_CAP=0`, `INFERNIX_DRAFT_PAIR_COST_RATIO=0.28`). **Do not use `INFERNIX_DRAFT_EXPERT_PRUNE > 0` or `--fast-path fp16-gdn-state` for coding or long-context workloads.**

---

## Official 28-Task Benchmark Results (`@official/spark-arena-v2`, Single DGX Spark)

Measured with `sparkrun benchmark` (`llama-benchy 0.4.0`, `pp=2048`, `tg=128`, `prefix_caching=true`, `runs=3`, Spark Arena submission `sub1798649867021`, **100% exact top-5 verification — zero `--expert-tail-skip`, zero `INFERNIX_DRAFT_EXPERT_PRUNE`, FP32 GDN state**):

| Depth | Conc | `pp2048` (t/s) | `tg128` (t/s) | TTFR (ms) | vs Prior Record `tg128` |
|---:|---:|---:|---:|---:|---:|
| `0` | `1` | `3,703.3` | **`100.7`** | `555.1` | `+18.8%` |
| `0` | `2` | `2,369.5` | **`101.5`** | `3,987.0` | `-19.8%` |
| `0` | `5` | `3,661.9` | **`219.1`** | `2,797.3` | `+6.8%` |
| `0` | `10` | `3,699.5` | **`299.9`** | `5,537.9` | `+12.3%` |
| `4,096` | `1` | `3,271.9` | **`91.2`** | `628.2` | `+10.8%` |
| `4,096` | `2` | `3,289.6` | **`144.5`** | `1,245.0` | `+20.1%` |
| `4,096` | `5` | `3,291.9` | **`209.0`** | `3,110.9` | `+7.3%` |
| `4,096` | `10` | `2,699.0` | **`289.0`** | `8,721.7` | `+13.4%` |
| `8,192` | `1` | `3,265.2` | **`90.3`** | `629.8` | `+13.1%` |
| `8,192` | `2` | `3,292.0` | **`137.7`** | `1,244.3` | `+8.1%` |
| `8,192` | `5` | `3,212.4` | **`206.7`** | `3,188.0` | `+3.4%` |
| `8,192` | `10` | `3,272.8` | **`299.7`** | `6,256.5` | `+16.6%` |
| `16,384` | `1` | `3,199.4` | **`95.1`** | `642.6` | `+13.0%` |
| **`16,384`** | **`2`** | **`3,227.6`** | **`126.0`** | **`1,268.9`** | **`-4.9%`** |
| `16,384` | `5` | `3,250.0` | **`207.2`** | `3,150.4` | `+6.3%` |
| `16,384` | `10` | `3,265.9` | **`285.9`** | `6,269.2` | `+12.1%` |
| `32,768` | `1` | `3,172.0` | **`85.5`** | `647.3` | `-1.2%` |
| `32,768` | `2` | `3,161.5` | **`136.0`** | `1,295.5` | `+4.7%` |
| `32,768` | `5` | `3,204.7` | **`206.8`** | `3,194.5` | `+11.2%` |
| `32,768` | `10` | `3,244.4` | **`280.0`** | `6,310.6` | `+13.3%` |
| `65,535` | `1` | `3,065.0` | **`92.1`** | `669.2` | `+7.8%` |
| `65,535` | `2` | `3,111.5` | **`129.7`** | `1,316.0` | `+7.8%` |
| `65,535` | `5` | `3,131.1` | **`203.3`** | `3,268.8` | `+4.4%` |
| `65,535` | `10` | `3,184.7` | **`283.8`** | `6,426.8` | `+12.2%` |
| `100,000` | `1` | `2,989.9` | **`94.6`** | `688.4` | `+23.3%` |
| `100,000` | `2` | `3,030.5` | **`128.1`** | `1,351.0` | `-2.9%` |
| `100,000` | `5` | `3,066.3` | **`196.1`** | `3,337.5` | `+6.2%` |
| `100,000` | `10` | `319.6` | **`257.5`** | `64,647.1` | `+9.6%` |
| **28-Task Mean** | — | **`3,094.8`** | **`178.48`** | — | **`+8.7%` TG / `+7.6%` PP** |

---

## Perplexity & KL-Divergence Verification (`infernix-perplexity`, 2,525 tokens)

Verified on a 2,525-token mixed code + documentation corpus (`context=2048, stride=1024`) against exact reproducible BF16 KV / A16 scoring:

| Configuration | `mean_nll` | `PPL` | KL vs Exact BF16 | Top-1 Agreement |
|---|---:|---:|---:|---:|
| Exact Reproducible (`BF16 KV`, `A16`, no ablate) | `1.4166` | **`4.1229`** | `0.0000` | `100.00%` |
| Exact Reproducible + `--ablate` (Orca) | `1.4173` | **`4.1260`** | `0.0214` | `95.17%` |
| Clean Fast Paths + `FP8 KV` + `A16` experts + `--ablate` | `1.4247` | **`4.1565`** | `0.0268` | `94.46%` |
| **Clean Serving (`W4A4` experts, `PRUNE=0`, FP32 GDN, 2-term prefill)** | `1.4370` | **`4.2082`** | **`0.0435`** | **`93.07%`** |
| *(Deprecated)* Old Arena prefill flags (`hc-i8-residual` + `fp16-gdn-state` + 1-term A4) | `1.4255` | `4.1601` | `0.0570` | `92.20%` |

* **38K-Context Interactive Coding Stress Test (3 runs, 4,800 output tokens, `c=1`):** `156–163 tok/s` (`79–83%` spec acceptance), `50/50` exact identifier spelling, `0` single-token glitches, `0` reasoning loops.
* **Kernel Determinism & Safety:** `compute-sanitizer --tool racecheck` reported `0 hazards, 0 errors, 0 warnings`; 2×2 `infernix-perplexity` determinism verified bit-identical to 6 decimal places.

---

## Key Optimizations (`gameasset-infer-gb10-az.patch`)

1. **Tiled 16.8 KiB 4-CTA/SM `hc_down_partials_q8_mma_kernel` (`hyper_connection_mix_fused.cu`):**
   Replaces the `90.9 KiB` full-K `rn[40][16][64]` staging array (`1 CTA/SM = 8.3%` occupancy across 97 mHC mixers/round) with a `256`-element K-tiled `8 KiB` swizzled buffer (`16.8 KiB` total SMEM, `4 CTAs/SM`).
2. **Single-Wave Double-Buffered `hc_up_collapse_q8_mma_kernel` (`hyper_connection_mix_fused.cu`):**
   Double-buffers `W_up` per `64`-K group (`8 KiB` instead of `20.5 KiB` for `rank=320`), lifting occupancy from `3 CTAs/SM` (2 waves) to `4 CTAs/SM` (**1 single wave** across 48 GB10 SMs).
3. **Full-48-SM Cluster Split-K=4 BF16 MoE Router MMA (`projection_fp32_mma.cu` + `fast_path_flags.h`):**
   Deterministic `clusterDim=(1,4,1)` Split-K=4 BF16 HMMA kernel (`128 CTAs`, DSMEM cluster reduction with zero atomics) and `kRouterMmaMinColumns=5`.
4. **4-Warp Widened Shared Expert & 8-Warp DFlash2 NVFP4 Schedules (`n2560_k1280.cu`, `n2304_k6912.cu`):**
   Dedicated 4-warp `RowTiles=1` NVFP4 schedule for `azampatti`'s healed `[2560, 1280]` shared expert down projection and 8-warp `RowTiles=2` schedules for online NVFP4 DFlash2 (`INFERNIX_DFLASH_NVFP4=1`).
5. **2-Bit Screened Verify + 2-Bit Screened DFlash2 Proposal Head (`load_options.h` + `INFERNIX_TMP_SCREENED_VERIFY=0`):**
   Activates 2-bit `screen/output_head` across verify rounds and enables `proposal_head_screen` (`screen/proposal_head`, 0-TV lossless) for DFlash2.
6. **Native CUDA Orca Abliteration (`direction_cut.cu`, `orca_ablate_sidecar.json`):**
   Folds rank-1 Orca refusal-direction projection into `embed_tokens` and `layers.1.ple.value_proj` at conversion time (`fastq_rht16_orca_override.py`) and applies a fused CUDA direction-cut across all 48 layers (attn + MLP, `+0.0031 PPL`).
7. **HTTP Keep-Alive Stability Fix (`http_server.cpp`):**
   Raises `cpp-httplib` keep-alive limits (`timeout=120s`, `max_count=10000`) to prevent sporadic mid-burst disconnects with pooled HTTP clients.

---

## How to Build & Run

```bash
# 1. Clone GameAsset-Infer and apply our GB10 optimization patch
git clone https://github.com/studie-tech/GameAsset-Infer
cd GameAsset-Infer
git checkout 7e24719
git apply /path/to/gameasset-infer-gb10-az/gameasset-infer-gb10-az.patch
cp /path/to/gameasset-infer-gb10-az/n2560_k1280.cu src/ops/linear/nvfp4/shapes/
cp /path/to/gameasset-infer-gb10-az/Dockerfile.cuda130 .
DOCKER_BUILDKIT=1 docker build --build-arg BUILD_JOBS=12 -f Dockerfile.cuda130 -t gameasset-infer-gb10-az:local .

# 2. Download this model + companion DFlash2 drafter
hf download Zoli2k/Qwen3.8-Flash-Next-FP4-Local-AZ-FastQ-Orca-Infernix --local-dir /models/qwen38fn-az-orca
hf download wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix --local-dir /models/qwen38fn-dflash2

# 3. Run via sparkrun using recipes/Qwen3.8-Flash-Next-FP4-Local-AZ-FastQ-Orca-GameAsset.yaml
#    (or recipes/Qwen3.8-Flash-Next-FP4-Local-AZ-FastQ-Orca-GameAsset-SparkArena.yaml for 10-lane Arena runs)
```

---

## Credits & License

* Base model & healed NVFP4 weights: **Qwen**, **[azampatti/Qwen3.8-Flash-Next-FP4-Local-AZ](https://huggingface.co/azampatti/Qwen3.8-Flash-Next-FP4-Local-AZ)**
* Orca refusal direction: **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)**
* Inference engine & DFlash2: **[studie-tech/GameAsset-Infer](https://github.com/studie-tech/GameAsset-Infer)** (Apache-2.0), **eugene-kamenev**, **wallawalla47**
* GB10 `sm_121a` CUDA kernel optimizations, FastQ-RHT16 Orca conversion, and Spark Arena v2 verification: **Zoli2k**
