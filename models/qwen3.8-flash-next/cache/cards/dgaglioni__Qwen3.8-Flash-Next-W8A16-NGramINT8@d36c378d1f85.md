---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen
- qwen3.8-flash-next
- qwen4_exp
- moe
- multimodal
- vision
- quantized
- w8a16
- int8
- ngram
- qengine
- rtx-3090
- sm_86
- 8-bit
library_name: qengine
---

# Qwen3.8-Flash-Next-W8A16-NGramINT8

Native **W8A16** (symmetric group-128 INT8 weights with 16-bit activations and BF16 scales) + **per-row symmetric INT8 PLE n-gram table** quantization of [**Qwen/Qwen3.8-Flash-Next**](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `812d96e10a0dd82b69d749e68693698cf6c36daa`, 360.00 GB BF16, 48 layers: 36× Gated DeltaNet + 12× Qwen Sparse Attention, 512-expert / top-10 MoE, 320M-row PLE n-gram table, 1-layer MTP drafter, and 27-layer Qwen ViT), engineered for **consumer 2–4× 24 GB GPU rigs (48–96 GB VRAM)** running **QEngine** with **zero FP8 and zero FP4 anywhere** (weights, n-gram table, and QSA KV cache).

Total disk footprint drops from **360.00 GB** (BF16) to **~173 GB** (self-contained with quantized INT8 n-gram table, MTP head, all 333 BF16 vision tensors, and QEngine routing sidecars). On a **4× RTX 3090 (96 GB VRAM, PCIe Gen4 without GPU P2P)** rig running **QEngine (`qfn-w8a16` / `v2.7.0`)** at **`1M` default context** (with **`2M–4M`** verified via `--max-ctx 2M|4M`), it achieves **`202.61 tok/s`** narrative decode (peak **`207.11 tok/s`**), **`248.3–260.9 tok/s`** code decode (peak **`278.68 tok/s`**), **`197.9 tok/s`** warm decode at **`952K`** context, and **~3.2–3.5× lower KL divergence vs. BF16** (`0.03556` macro KL, `92.69%` top-1 agreement across 7 domains) than W4A16-AutoRound (`0.114`) or EXL3 3.05 bpw (`0.126`).

> **Engine compatibility (QEngine `libqflash_w8.so`):**
> This checkpoint uses QEngine's `qfn-int8-v2` schema (`qfn-int8-manifest.json`), storing 409 quantized matrices as offset-binary INT8 `.weight_packed` + BF16 g128 `.weight_scale` alongside the per-row symmetric INT8 n-gram table (`ngram_int8.safetensors`, 51.84 GB).
>
> Stock **vLLM**, **SGLang**, and **Transformers** do not load `qfn-int8-v2` out of the box. To run this checkpoint today, use the isolated **QEngine W8A16** port (`qfn-w8a16` branch, ported cleanly onto **QEngine `v2.7.0`** — auto-detected from `qfn-int8-manifest.json`, leaving upstream W4A16 `src/models/qfn/` / `libqflash.so` untouched):
> - **QFN3.8-W8A16 port (ready to build & test):** [github.com/dgaglioni/QEngine (`qfn-w8a16` branch)](https://github.com/dgaglioni/QEngine/tree/qfn-w8a16)
> - **Upstream QEngine ([PR #202](https://github.com/bpx03/QEngine/pull/202)):** [github.com/bpx03/QEngine](https://github.com/bpx03/QEngine)

---

## Highlights

- **~3.2–3.5× closer to BF16 than 4-bit / 3-bit quants:** `0.03556` macro mean KL (`92.69%` top-1 agreement) on [`jyohukuchan/qwen38-flash-next-bf16-logits`](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) across 7 multi-domain cases (`3,187` positions), vs. `0.114` for W4A16-AutoRound and `0.12633` for EXL3 3.05 bpw.
- **Zero FP8 / Zero FP4 anywhere:** Native symmetric INT8 weights (`qfn-int8-v2`), symmetric per-row INT8 PLE n-gram table (`51.84 GB`), and symmetric per-(row, head) **INT8 QSA KV cache** (`1,040 B/tok/QSA layer`, default via `FLASH_KV_FMT=auto`).
- **Stable `200+ tok/s` up to `1M` context (`2M–4M` optional via one flag):** Streaming host-RAM QSA KV (`--kv-ram 1`, `4M`-token pool), `262K` device backing cap (`FLASH_KV_DEV_ROWS=262144`), 3-tier continuation prefill expansion (`FLASH_KV_PF_MID_BLOCKS=4096` + `FLASH_IDX_LEND_SUB=1`), unified concurrent PCIe + mixed-VRAM Zipf expert balancing (`FLASH_PCIE_BAL=1`), and single-flag host-RAM BF16 allreduce (`FLASH_AR_HOST_FAST=1`) deliver **`202.61 tok/s`** narrative, **`248.3–260.9 tok/s`** code, **`235.2 tok/s`** @ 90K, and **`197.9 tok/s`** @ 952K with **`0 B` swap**.
- **Full Multimodal + MTP + Multi-Rig Portability:** All 333 BF16 vision tensors (`model.visual.*`, zero permanent VRAM tax via `QE_VISION_ONDEMAND=1` or native FP32 `--vision-device cpu`) and 11 W8A16 MTP drafter matrices (`model_mtp.safetensors`) are included. Portable baseline x86-64 binaries (`-mtune=generic`, `0` unauthorized AVX/VEX/EVEX), multi-arch CUDA (`sm_80;86;89;90;120`), auto-gated lock-free AVX2 `INT16` CPU cold-expert lane (auto-ON on 2–3 card rigs `< 60%` VRAM residency, auto-OFF on 4-card rigs `>= 60%`), and `TP=2..4` / `PP` / `PP×TP` up to 16 GPUs.

---

## Quantization Summary (~173 GB Self-Contained)

| Component | Files | Precision / Format | Size |
|---|---|---|---:|
| **Quantized W8A16 body + preserved BF16 trunk & ViT** (`398` quantized matrices + embeddings, `lm_head`, routers, norms, DeltaNet small projections, 333 `model.visual.*` BF16 tensors) | `model-00001-of-00007.safetensors` … `00007` | Offset-binary symmetric INT8 (group-128, BF16 scales, $L_{2.4}$ clip-ratio search) + untouched BF16/FP32 | **~123.3 GB** |
| **1-layer W8A16 MTP speculative drafter** (`11` quantized matrices + preserved MTP BF16 tensors) | `model_mtp.safetensors` | Offset-binary symmetric INT8 (group-128, BF16 scales) + untouched BF16 | **2.5 GB** |
| **320M-row PLE N-gram embedding table** (`320,001,446` rows + 90 padding rows) | `ngram_int8.safetensors` | **Per-row symmetric INT8** (was ~103 GB BF16; mean rel. err `0.655%`, max `1.131%`) | **48.3 GiB** (`51.84 GB`) |
| **Format manifest & SHA-256 index** | `qfn-int8-manifest.json` | `qfn-int8-v2` shard map, preserved tensor index, source & n-gram SHA-256 digests | **382 KB** |
| **Tokenizer, configs & QEngine routing sidecars** | `config.json`, `tokenizer.json`, `chat_template.jinja`, `preprocessor_config.json`, `cold_experts.json`, `expert_prior.bin`, `token_rank.bin` | Standard HF assets + QEngine routing priors | **~23 MB** |
| **Total** | **23 files** | W8A16 + INT8 N-gram + zero-FP8 INT8 KV | **~173 GB** |

### Quantization Recipe

- **Converter:** `tools/quant_int8.py --search 100 --norm 2.4 --dev cuda` (verified with `--check --src ...`)
- **Source model:** `Qwen/Qwen3.8-Flash-Next` (`812d96e10a0dd82b69d749e68693698cf6c36daa`)
- **Quantized matrices (`409` total = `398` body + `11` MTP):**
  - Symmetric INT8 (`[-127, 127]`, stored as offset-binary `uint8` `.weight_packed`), group size `128`, BF16 per-group scales (`.weight_scale`), zero-point `0`.
  - Per-group BF16-grid $L_{2.4}$-norm clip-ratio search (`--search 100 --norm 2.4`, `maxshrink=0.20`).
- **N-gram table (`ngram_int8.safetensors`):** SHA-256 `d02bac239ab353febde3c24b11337365a80c90df15e17c8541cd0dfcc7e83e6d`.

---

## Quality vs. Official BF16 Reference (`tools/flash_kl_ref.py`)

Evaluated against [`jyohukuchan/qwen38-flash-next-bf16-logits`](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) (revision `5294aa9ab94b0956742fc4c6528c21c1c3c08e42`) across 7 multi-domain cases (`3,187` positions):

| Case | Positions | W8A16 + INT8 KV KL | INT8 KV Top-1 | W8A16 + FP8 KV KL | FP8 KV Top-1 | EXL3 3.05 bpw KL |
|---|---:|---:|---:|---:|---:|---:|
| `arithmetic_65` | 55 | 0.00891 | **90.91%** | 0.00717 | 89.09% | 0.03894 |
| `ja_prose_129` | 129 | **0.01341** | **97.67%** | 0.01575 | 95.35% | 0.06953 |
| `zh_tech_257` | 257 | 0.01248 | **93.77%** | 0.01173 | 93.00% | 0.05380 |
| `rust_code_257` | 257 | 0.01912 | 96.50% | 0.01694 | **97.67%** | 0.06737 |
| `en_prose_129` | 129 | 0.02515 | **92.25%** | 0.02435 | 91.47% | 0.07420 |
| `structured_257` | 257 | 0.04540 | **96.11%** | 0.03673 | 95.33% | 0.12116 |
| `wiki2_r0` | 2,103 | 0.12446 | **91.44%** | 0.12434 | 90.49% | 0.45932 |
| **Macro mean** | **3,187** | **0.03556** | **92.69%** | **0.03386** | **91.87%** | **0.12633** |

*(With CPU AVX2 `INT16` cold-expert lane at 100% cold offload: `0.02951` macro mean KL / `92.78%` top-1. Reference: `bpx03/Qwen3.8-Flash-Next-QEngine` W4A16-AutoRound reports `0.114` full-set macro KL / `89.6%` top-1.)*

---

## Hardware Requirements & Multi-GPU Scaling (QEngine `qfn-w8a16`)

INT8 routed expert groups are `998,400 B` per 128-wide group (~123 GB total across all 48 layers). QEngine dynamically packs as many groups into free VRAM as each card allows (auto-balancing across mixed-VRAM and asymmetric-PCIe cards via `FLASH_PCIE_BAL=1`) and pins only the remainder in host RAM:

| Rig | Mode | Resident Experts (VRAM) | Cold Experts (Host RAM) | N-Gram (`51.8 GB`) | Recommended Host RAM |
|---|---|---:|---:|---|---|
| **2× 24 GB** (48 GB VRAM) | `TP=2` + CPU lane auto-ON | ~29.4% | ~92 GB | `--engram-ram 0` (NVMe) or `1` | 192 GB (NVMe) / 256 GB+ (pinned) |
| **3× 24 GB** (72 GB VRAM) | `TP=3` + CPU lane auto-ON | ~46.5% | ~74 GB | `--engram-ram 0` (NVMe) or `1` | 192 GB (NVMe) / 256 GB+ (pinned) |
| **4× 24 GB** (96 GB VRAM) | `TP=4` Pure GPU (auto-balanced) | **~63.2%** (`1M`: 63.3%, `2M`: 62.9%, `4M`: 62.1%) | **~68.9 GB** (incl. staging) | `--engram-ram 1` pinned (or `0` on 128–256 GB) | 256 GB (`--engram-ram 0`) / 340 GB+ (`--engram-ram 1` + `4M` KV pool) |
| **4× 48 GB / 8× 24 GB** | `TP=4` or `PP` / `PP×TP` | up to **100% VRAM** | 0 GB | `--engram-ram 1` | 128 GB+ |

---

## Quickstart (QEngine `v2.7.0` / `qfn-w8a16`)

### 1. Build from Source or Docker

```bash
git clone -b qfn-w8a16 https://github.com/dgaglioni/QEngine.git
cd QEngine

# Option A — Docker (recommended, CUDA 13.5 + Vision, portable -mtune=generic):
DOCKER_BUILDKIT=1 docker build \
  --build-arg CUDA_VERSION=13.5.0 \
  --build-arg CUDA_ARCHS="86" \
  --build-arg CPU_TUNE=generic \
  --build-arg VISION=1 \
  -t qengine-w8:2.7.0-cu135 .

# Option B — Native CMake build (supports multi-arch e.g. -DCUDA_ARCH="80;86;89;90;120"):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH="86" -DCPU_TUNE=generic
cmake --build build --target qflash_w8 flash_w8_run
```

### 2. Run (`1M` Default Context, `2M–4M` via `--max-ctx 2M|4M`)

```bash
docker run -d --name qengine-qfn-w8a16 --restart unless-stopped \
  --gpus all --ulimit memlock=-1 --ulimit core=0 \
  -p 0.0.0.0:8205:8080 -p 0.0.0.0:9393:9393 \
  -v /path/to/Qwen3.8-Flash-Next-W8A16-NGramINT8:/app/models/Qwen3.8-Flash-Next-W8A16:ro \
  -v /path/to/kv-offload:/kv-offload \
  -v /path/to/qengine-cache:/root/.cache/qengine \
  -e QE_MODEL=/app/models/Qwen3.8-Flash-Next-W8A16 \
  -e QE_GPUS=0,1,2,3 \
  -e QE_PORT=8080 -e QE_METRICS_PORT=9393 \
  -e FLASH_KV=ram -e FLASH_KV_FMT=int8 -e FLASH_KV_RAM_TOKENS=4M \
  -e FLASH_NGRAM_PIN=1 -e FLASH_MAX_SEQS=16 \
  -e QE_VISION_ONDEMAND=1 \
  qengine-w8:2.7.0-cu135 \
  --served-name qwen3.8-flash-next-w8a16 \
  --max-ctx 1M --mtp-k 3 --vision 1 --think 1 \
  --disk-cache /kv-offload/qengine-qwen3.8-flash-next-w8a16 --disk-cache-gb 200
```

> **Lower-RAM hosts (128–256 GB RAM):** set `-e FLASH_NGRAM_PIN=0` (or `--engram-ram 0`) to serve the 51.8 GB INT8 n-gram table from NVMe/page cache, and lower `FLASH_KV_RAM_TOKENS` (e.g. `1M` or `2M`).
> **CPU vision:** pass `--vision-device cpu` for native FP32 CPU encoding with 0 MiB VRAM and 0 CUDA context (`QE_VISION_CPU_BF16=1` opt-in).
> **Batched `c=4/c=8` decode on 4× 24 GB:** add `--cpu-lane 1` (achieves `352.0 tok/s` at `c=4`, `406.5 tok/s` at `c=8`).

---

## Verified Benchmarks & Quality Validation (4× RTX 3090 24 GB @ 290 W, No P2P)

### 1. Throughput & Long-Context Scaling (`--max-ctx 1M`, `2M–4M` verified, `0 B` swap)

| Benchmark / Workload | Measured Result | Notes |
|---|---|---|
| **[`club-3090`](https://github.com/noonghunna/club-3090) `bench.sh` — Narrative (`n=5`)** | **`202.61 tok/s`** decode (**`207.11`** peak) · `197.92` wall · `117 ms` TTFT | CV `1.8%`, `FLASH_CPU_LANE=auto` (OFF at `63.2%` VRAM), `FLASH_PCIE_BAL_ALPHA=0.25` |
| **[`club-3090`](https://github.com/noonghunna/club-3090) `bench.sh` — Code (`n=5`)** | **`248.3–260.9 tok/s`** decode (**`278.68`** peak) · `80–83 ms` TTFT | MTP `k=3` + prompt-lookup drafting |
| **Prefill-10K / Decode @ 10K depth** | **`2,213–2,386 tok/s`** prefill (`2,435.6` peak) · **`185.9–192.0 tok/s`** decode (`218.5` peak) | Streaming INT8 KV in host RAM (`4M` pool) |
| **Prefill-90K / Decode @ 90K depth** | **`2,679–2,692 tok/s`** prefill · **`209.5–235.2 tok/s`** decode | `0` graph evictions (`438 / 512 MB`) |
| **Long-Context `c=1` @ `250K` & `952K` (~1M)** | `250K` cold pf **`2,683 tok/s`** / `+2K` cont. **`1,207–1,335 tok/s`** · `952K` cold pf **`2,490 tok/s`** / warm dec **`197.9 tok/s`** | `p50 15.93 ms` @ `952K` (`attention_qsa` only `+0.94 ms` vs `250K`); `13×` lower continuation EC evictions |
| **Optional `2M` & `4M` Context Safety** | `--max-ctx 2M` (`YaRN 8.0`, `62.9%` VRAM) · `--max-ctx 4M` (`YaRN 16.0`, `62.1%` VRAM) | Verified with `FLASH_CHECK_POOL=1 FLASH_LEND_CHECK=1`: `0` pool errors, `0` overlaps, `0 B` swap |
| **[`club-3090`](https://github.com/noonghunna/club-3090) `verify-full.sh`** | **10 / 10 PASS** | MTP AL `5.90`, Vision **4/4** (`QE_VISION_ONDEMAND=1`, `0 B` VRAM retained), `0 B` swap |
| **Continuous Quality Marathon (`613` requests, `7.6 h` uptime)** | **`1.36M` tokens out · `46.08M` prompt tokens · `51` images · `0` errors · `0 B` swap** | `138.8 tok/s` avg across all 613 real-world requests (`step_ms = 14.30 ms`, `2.82 tok/step`) |

### 2. Full 319-Task Thinking-ON Intelligence & Quality Suite (`reasoning_effort=xhigh`)

Evaluated with [**`club-3090`**](https://github.com/noonghunna/club-3090) Official 8-Pack (`benchlocal-cli v0.11.0`, server defaults `T=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=4096`, `thinking_max_tokens=16384`) + the **7-Domain Evaluation Suite** (`169` tasks, `max_tokens=16384`, executed via [**`dgaglioni/local-llm-quality-pack`**](https://github.com/dgaglioni/local-llm-quality-pack) v1.0.0):

| Benchmark Suite / Domain | Tasks | Pass@1 | Pass@3 / Mean Score | Highlights |
|---|---:|---:|---:|---|
| **[`club-3090`](https://github.com/noonghunna/club-3090) Official 8-Pack (`xhigh`)** | **150** | **129 / 150 (86.0%)** | **138 / 150 (92.0% p@3)** | `58m26s` wall time; `hermesagent-20` `17/20` (85%) |
| **Domain 1 — [LiveCodeBench v6](https://github.com/LiveCodeBench/LiveCodeBench) (`lcb-v6-30`)** | 30 | **26 / 30 (86.7%)** | **29 / 30 (96.7% p@3)** | All 3 misses passed on `pass@2` (standalone `lcb-v6-30`: `29/30 = 97%` p@1 in `32m27s`) |
| **Domain 2a — [DevOps / Linux / Shell-Agent](https://github.com/miguelcallejasp/llm-devops-benchmark)** | 44 | **38 / 44 (86.4%)** | `shell_agent` **6 / 6** | 38 single-turn + 6 multi-turn sandboxed shell-agent episodes (`795.0 s`) |
| **Domain 2b — [Deep Platform Engineering](https://github.com/miguelcallejasp/llm-devops-benchmark)** | 8 | **7 / 8 (87.5%)** | — | Deep K8s / Linux / cloud troubleshooting (`123.5 s`) |
| **Domain 3 — Security Review** ([Rapticore](https://github.com/rapticore/llm-security-benchmark) `33` + [PinchBench](https://github.com/pinchbench/skill) `4`) | 37 | **25 / 37 (67.6%)\*** | mean **`0.777`** | `22/33` Rapticore (`9/13` OWASP mean `0.827`, `13/20` Python/C mean `0.750`) + `3/4` PinchBench forensics |
| **Domain 4 — Network Config** ([PeeringLLM-Bench](https://github.com/PeeringLLM-Bench/PeeringLLM-Bench) `8` + [NetOps](https://github.com/dgaglioni/local-llm-quality-pack) `10`) | 18 | **17 / 18 (94.4%)** | mean **`0.950`** | `7/8` PeeringLLM BGP (mean `0.944`) + perfect **`10/10`** Multi-Vendor NetOps (mean `0.954`) |
| **Domain 5 — Local Agent Assistant ([PinchBench](https://github.com/pinchbench/skill))** | 10 | **7 / 10 (70.0%)** | mean **`0.802`** | Official PinchBench automated workspace grading (`447.1 s`) |
| **Domain 6 — Document Production** ([WritingBench](https://github.com/X-PLUG/WritingBench) `8` + [PinchBench](https://github.com/pinchbench/skill) `4`) | 12 | **8 / 12 (66.7%)** | mean **`0.866`** | `5/8` WritingBench EN (mean `0.840`) + `3/4` PinchBench docs (mean `0.918`) |
| **Domain 7 — [Web Search & Multi-Hop Research](https://github.com/dgaglioni/local-llm-quality-pack)** | 10 | **7 / 10 (70.0%)** | mean **`0.774`** | Deterministic multi-hop `web_search` + `fetch_page` synthesis (`208.6 s`) |
| **Subtotal — 7-Domain Suite ([`local-llm-quality-pack`](https://github.com/dgaglioni/local-llm-quality-pack))** | **169** | **135 / 169 (79.9%)** | — | **`7,825.1 s` (`2h10m`)**, `1.166M` tokens out, `0` errors, `0 B` swap (**`113 / 136 = 83.1%`** excl. Rapticore regexes) |
| **Combined Grand Total (All 319 Thinking-ON Tasks)** | **319** | **264 / 319 (82.8%)** | — | **`242 / 286 (84.6%)`** on executable/objective subset (excl. 33 Rapticore regexes) |

*\*Rapticore's strict verbatim regexes can under-credit concise security shorthand; raw unmodified scores are reported above. All 7 domains can be reproduced end-to-end against any local OpenAI-compatible server using [**`dgaglioni/local-llm-quality-pack`**](https://github.com/dgaglioni/local-llm-quality-pack).*

---

## Credits & License

- **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — released under the **Qwen Community License 1.0** (see [`LICENSE`](./LICENSE)).
- **Inference engine:** [bpx03/QEngine](https://github.com/bpx03/QEngine) ([PR #202](https://github.com/bpx03/QEngine/pull/202)) · Qwen3.8-Flash-Next W8A16 + INT8 N-gram + zero-FP8 INT8 KV port at [dgaglioni/QEngine (`qfn-w8a16`)](https://github.com/dgaglioni/QEngine/tree/qfn-w8a16).
- **Quality & throughput suites:** [dgaglioni/local-llm-quality-pack](https://github.com/dgaglioni/local-llm-quality-pack) & [noonghunna/club-3090](https://github.com/noonghunna/club-3090).
