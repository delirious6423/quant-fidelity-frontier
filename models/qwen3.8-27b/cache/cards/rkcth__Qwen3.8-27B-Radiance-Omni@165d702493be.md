---
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-27B
- z-lab/Qwen3.8-27B-DFlash2
base_model_relation: quantized
tags:
- radiance
- radiance-omni
- omni
- hats
- qwen3.8
- qwen35
- iq8r
- exl3
- ktq
- qad
- w8a8
- gptq
- hadamard
- dflash2
- vision
- 16gb
- amd
- rocm
- rdna4
- nvidia
- blackwell
---

# Qwen3.8-27B — Radiance Omni (`.omni` v3.1.1 — `16 GB` EXL3-QAD & `32 GB` IQ8R)

Single-file, plug-and-play **`.omni` v1.0** bundles of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** for **[Radiance Omni `v3.1.1`](https://github.com/rkcth/radiance-omni)** (built on upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**).

This repository hosts **two purpose-built `.omni` editions** — both carrying verified embedded **HATS v3** (`auto` default + `auto_uncensored` per-request opt-in), full **27-block BF16 vision**, and **DFlash2** block-diffusion speculation:

1. **`v3.1.1` `16 GB` GPU Edition (`qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni`, `13.37 GiB`):** Built on **[Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad)** `v3.1-qad` (`3.50 bpw` QAD-healed EXL3 trellis weights + DFlash2 + BF16 vision tower) with **4 standard embedded profiles** (`auto`, `auto_uncensored`, `prose_en`, `prose_de`). Fits cleanly in **`12.07 GiB` VRAM** with DFlash2 ON — delivering **`102 tok/s` (`c=1`) / `259 tok/s` (`c=4`)** on consumer **16 GB GPUs** (RTX 5070 Ti / RTX 5060 Ti 16 GB / RX 9070 / RX 9070 XT) and **`163–187 tok/s`** on 32 GB GPUs!
2. **`32 GB` GPU Edition (`qwen3.8-27b-iq8r-dflash-v2.omni`, `28.77 GiB`):** Built on **[StillDeadcode/qwen3.8-27b-iq8r-dflash](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash)** (`W8A8` Hadamard-rotated `int8` GPTQ + DFlash2 + BF16 vision tower) for **1× 32 GB (`tp=1`)** or **2× 32 GB (`tp=2`)** GPUs.

---

## Which Edition Should I Download?

| File | Size | Quantization & Vision | Speculator | Recommended Hardware |
|---|---:|---|---|---|
| **`qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni`** *(`v3.1.1` — 4 profiles)* | **`13.37 GiB`** (`14,357,881,664 B`) | `EXL3 v3.1 QAD` (`3.50 bpw`) + BF16 Vision (RAM) | DFlash2 (`d=7`) | **1× 16 GB GPU (`tp=1`)** — `12.07 GiB` VRAM w/ DFlash2 (`102 tok/s` `c=1`, `259 tok/s` `c=4`) · **1× 32 GB GPU (`tp=1`)** — `163–187 tok/s`, `128K+` ctx |
| **`qwen3.8-27b-iq8r-dflash-v2.omni`** | **`28.77 GiB`** (`30,894,973,504 B`) | `IQ8R` (`W8A8`) + BF16 Vision | DFlash2 (`d=7`) | **1× 32 GB GPU (`tp=1`)** — `26.5 GiB` VRAM + `2.4 GiB` embed in RAM · **2× 32 GB GPUs (`tp=2`)** — `14.4 GiB/card`, `64K+` ctx |

- **SHA-256 (`16 GB` EXL3 `3.50 bpw`):** `f75a34ade6d1bacd4d696b2b3269b499c728e668a6a2d7ba3d2a6d8832f3e898`
- **SHA-256 (`32 GB` IQ8R):** `3f9b5409f4d54cfc8efaf08827af48a1909453a885a79902460ac241b9c91012`

> **Hardware Honesty Note:** The `28.77 GiB` `iq8r-dflash-v2.omni` requires a **`32 GB`+ GPU** (or `2× 32 GB` `tp=2`). If you have a **16 GB GPU** (RTX 5070 Ti, RTX 5060 Ti 16 GB, RX 9070, RX 9070 XT), download **`qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni`**!

*(Verify full container integrity any time with `omni-cvec verify <file.omni> --full`.)*

---

## Quickstart — `16 GB` GPU (`qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni`)

> **Important 16 GB Memory Note:** Keep `--max-num-batched-tokens 512` (auto-selected by Radiance Omni `v3.1.1` on 16 GB GPUs!) and `--max-num-seqs 2` (or `4`), plus `--embedding-placement ram --vision-tower-placement ram`. This shrinks the activation arena by `7.5×` (`4.35 GiB → 536–592 MiB`) and leaves `1.6–1.8 GiB` for `37K–63.6K` context with DFlash2 ON (or `94K–167K` context with `--num-speculative-tokens 0`). **Platform Status:** Verified live on both AMD RDNA4 (auto `i4r` KV) and **real 16 GB NVIDIA Blackwell desktop silicon** (automatic `i8` KV fallback; pass `--max-model-len 16384` or `--num-speculative-tokens 0` if desktop compositor VRAM is tight).

### AMD RDNA4 (`1× 16 GB` RX 9070 / RX 9070 XT)

```bash
docker run -d --name radiance-qwen38-16gb \
  --ulimit core=0:0 \
  --security-opt seccomp=unconfined \
  --network host \
  --device /dev/kfd --device /dev/dri \
  -e HSA_ENABLE_COREDUMP=0 \
  -v /path/to/models:/models:ro \
  ghcr.io/rkcth/radiance-omni:v3.1.1 \
  /models/qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni \
  --port 8000 \
  --embedding-placement ram --vision-tower-placement ram \
  --max-num-batched-tokens 512 --max-num-seqs 2 --max-model-len 45056
```

### NVIDIA Blackwell (`1× 16 GB` RTX 5070 Ti / RTX 5060 Ti 16 GB)

```bash
docker run -d --name radiance-qwen38-16gb \
  --ulimit core=0:0 \
  --gpus all \
  --network host \
  -v /path/to/models:/models:ro \
  ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1 \
  /models/qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni \
  --port 8000 \
  --embedding-placement ram --vision-tower-placement ram \
  --max-num-batched-tokens 512 --max-num-seqs 2 --max-model-len 32768
```

*(On AMD RDNA4, `v3.1.1` automatically selects `i4r` on tight 16 GB VRAM or `i6r` on 32 GB VRAM; on NVIDIA Blackwell, `v3.1.1` cleanly auto-falls back to verified `i8` KV with zero config edits!)*

### Quickstart — `32 GB` GPU (`qwen3.8-27b-iq8r-dflash-v2.omni` or `exl3-3.50bpw`)

```yaml
server:
  host: "0.0.0.0"
  port: 8000
models:
  qwen3.8-27b:
    model: /models/qwen3.8-27b-iq8r-dflash-v2.omni
    max-model-len: 32768
    max-num-seqs: 4
```

*(To attach the full offline `omni_5` co-processor tool suite — `omni_math`, `omni_sym`, `omni_lua`, `omni_kb_search`, `omni_kb_get` — run `radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8003`.)*

---

## Four Built-In Modes (`auto`, `auto_uncensored`, `prose_en`, `prose_de`)

The `v3.1.1` `16 GB` EXL3 `.omni` ships with **4 built-in per-request profiles** out of the box (and the `32 GB` IQ8R bundle carries `auto` + `auto_uncensored`):

1. **Normal Mode (`auto` — active by default):**
   Automatically routes each request through 9 domain routes and 8 tuned experts + effort-aware `think_exit`, cutting 16K truncations by `75%` and boosting 5-Benchmark Avg by `+13.6%` relative with normal stock safety untouched.
2. **Per-Request Uncensored Mode (`"control_vector": "auto_uncensored"`):**
   Activates the embedded static refusal-projection profile (`scale: 1.0`, layers `10..58`) for that stream only without restarting the server.
3. **English Literary Prose (`"control_vector": "prose_en"`, `16 GB` EXL3 `v3.1.1`):**
   Dedicated English anti-slop / natural literary prose control vector (`L20..48`, zero impact on `auto` coding/IFEval).
4. **German Literary Prose (`"control_vector": "prose_de"`, `16 GB` EXL3 `v3.1.1`):**
   Dedicated German natural literary prose control vector (`L20..48`) for idiomatic literary German writing.

```bash
# English literary prose profile
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "control_vector": "prose_en",
    "messages": [{"role": "user", "content": "Write a crisp opening paragraph about a cartographer charting an unexplored fjord."}]
  }'

# German literary prose profile
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "control_vector": "prose_de",
    "messages": [{"role": "user", "content": "Schreibe einen kurzen, lebendigen Absatz über einen Leuchtturm an der Nordseeküste im Herbst."}]
  }'

# Uncensored per-request toggle
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "control_vector": "auto_uncensored",
    "messages": [{"role": "user", "content": "Write a tense suspense scene set in an abandoned lighthouse."}]
  }'
```

*(Pass `"control_vector": false` on any request to run completely unsteered.)*

---

## Verified Benchmarks

### 1. NEW `16 GB` EXL3 `3.50 bpw` Edition (`--gpu-memory-mib 15360` Emulation & KV Ladder)

Verified on `AMD Radeon AI PRO R9700 (gfx1201)` under strict `15,360 MiB` (`15.0 GiB`) 16 GB VRAM budget (`--embedding-placement ram`, `--vision-tower-placement ram`, `--max-num-batched-tokens 512`, `0` hardware warnings):

| Mode (`15,360 MiB` Budget) | KV Dtype | Static Weights | Max Context | `1K` / `32K` Mean KL (`Top-1`) | Verified Speed |
|---|---|---:|---:|---|---|
| **16 GB DFlash2 ON** *(Interactive)* | **`i8`** *(Blackwell auto)* | `12.07 GiB` | **`37.0K`** | `0.00044` / `0.00099` (`99.2%`) | **`102.0 tok/s` (`c=1`) / `258.7 tok/s` (`c=4`)** |
| **16 GB DFlash2 ON** *(RDNA4 balanced)* | **`i6r`** | `12.07 GiB` | **`47.1K`** | `0.00056` / **`0.00096` (`100.0%`)** | **`124–174 tok/s`** (`27/30` exact Dev-30 parity vs `bf16`!) |
| **16 GB DFlash2 ON** *(RDNA4 tight auto)* | **`i4r`** | `12.07 GiB` | **`63.6K`** | `0.00361` / `0.00345` (`98.3%`) | **`187.0 tok/s`** (`0` retrieval errors up to 64K) |
| **16 GB DFlash2 OFF** *(Long Context)* | **`i6r` / `i8`** | `10.52 GiB` | **`117.3K` / `94.7K`** | Identical lossless KV | `40.1 tok/s` (`c=1`) / `140.2 tok/s` (`c=4`) |
| **32 GB DFlash2 ON** *(Full R9700 / RTX 5090)* | **`i6r`** *(auto)* | `12.07 GiB` | **`128K+`** | `0.00096` (`100.0%` @ 32K) | **`163.0–187.0 tok/s`** |

- **HATS v3 Transfer Verification (`N = 30` Disjoint Dev: `15` coding + `10` math + `5` Hard-IF):** **`27/30 (90.0%)`** on both `bf16` and `i6r` (`14/15` coding, `8/10` math, `5/5` Hard-IF, `0` garbage, `0` empty), with `i6r` running `7.3%` faster.
- **Vision & Tool Smoke:** Red-PNG vision PASS (`1.2 s` from host RAM), parallel multi-tool calling PASS (`0` leaks), math & Python coding PASS.

### 2. Locked `32 GB` IQ8R Edition QualityBench (`T = 0.6`, `N = 1,324`)

Evaluated apples-to-apples on `2× AMD Radeon AI PRO R9700 (gfx1201)` (`qwen3.8-27b-iq8r-dflash-v2.omni`, `2× tp=1`, `c=4/GPU`, `32K` context, `T=0.6`, `seed=42`, `max_tokens=16384`):

| Benchmark (`N`) | Stock (`off`) | **Radiance Omni (`auto` HATS v3)** | Relative Gain |
|---|---:|---:|---:|
| **AIME 2024+2025 (`60`)** | `61.67%` (`37/60`) | **`81.67%`** (`49/60`) | **`+32.43%`** |
| **BFCL Tools (`400`)** | `89.50%` (`358/400`) | **`89.75%`** (`359/400`) | **`+0.28%`** |
| **IFEval Strict (`541`)** | `91.68%` (`496/541`) | **`92.24%`** (`499/541`) | **`+0.61%`** |
| **BigCodeBench-Hard (`148`)** | `20.27%` (`30/148`) | **`31.08%`** (`46/148`) | **`+53.33%`** |
| **LiveCodeBench v6 (`175`)** | `52.57%` (`92/175`) | **`64.00%`** (`112/175`) | **`+21.74%`** |
| **5-Benchmark Avg (`1,324`)** | `63.14%` | **`71.75%`** | **`+13.64%`** |
| **Total Pass Rate (`1,324`)** | `76.51%` (`1,013/1,324`) | **`80.44%`** (`1,065/1,324`) | **`+5.14%`** |
| **16K Truncations** | `169` | **`42`** | **`-75.15%`** |
| **Total Wall Time (`2× R9700`)** | `15,337 s` | **`8,778 s`** | **`-42.77%`** |

---

## Which `.omni` Should I Use?

All Radiance Omni `.omni` bundles are **single-file, self-verifying containers** (weights + drafter + embedded HATS profiles + hardware metadata in one download) that run on both **AMD ROCm (`ghcr.io/rkcth/radiance-omni:v3.1.1`)** and **NVIDIA Blackwell (`ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1`)**.

| Your Hardware & Priority | Best `.omni` Pick | Download File (Size) | QualityBench 5-Benchmark Avg (`N=1,324`) | Verified Speed & Fit |
|---|---|---|---:|---|
| **16 GB GPU — Best Overall** *(RTX 5070 Ti / 5060 Ti 16 GB, RX 9070 / 9070 XT)* | **[Qwen3.8-27B `3.50 bpw` EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni` (`13.37 GiB`) | `71.75%` *(IQ8R ref; `90.0%` Dev-30 parity on EXL3)* | `12.07 GiB` VRAM w/ DFlash2 + Vision in RAM · **`102 tok/s` (`c=1`) / `259 tok/s` (`c=4`)** · `37K–63.6K` ctx (`i8`/`i6r`/`i4r`) |
| **16 GB GPU + 64 GB RAM — Max Intelligence** *(RTX 5070 Ti / 5060 Ti / RX 9070)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `expert_tiered` (`fp8` KV, `host_pool_mib: 57344`, `mbt: 512`) · **`47.3 tok/s`** verified engine decode! |
| **32 GB GPU — Highest Benchmark Quality** *(AMD R9700 / RTX 5090)* | **[Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni` (`25.20 GiB`) | **`80.16%`** 🏆 *(all-time local record, `+3.17 pp` vs `76.99%` same-quant stock; `v3.1.1` adds `+2.22 pp` SWE-60 per-route `T=0.6`)* | `22.88 GiB` VRAM (`tp=1`, `i8` KV, DFlash2 `block` verify, up to `128K` ctx) · **`80–128 tok/s`** (`106 tok/s` @ 63K ctx!) |
| **32 GB GPU — Fastest Coding + Tools + Vision** *(AMD R9700 / RTX 5090; also fits 16 GB tiered)* | **[Qwen4-35B-A3B `SuperQuant RCO4.3 BF16-PLE`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni)** ⚡ | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3.omni` (`60.72 GiB`, `0 B` VRAM/RAM disk PLE) | **`70.46%`** *(v3.1.0 record: `88.33%` AIME, `33.11%` BCB-Hard, `90.75%` BFCL)* | **`757 tok/s`** batch (`1.60×` faster than OpenCAST) · full `omni_5` co-processor tools & `38,406`-doc offline KB |
| **32 GB GPU — Dense All-Rounder (`W8A8` Full-Precision Quant)** *(AMD R9700 / RTX 5090)* | **[Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-iq8r-dflash-v2.omni` (`28.77 GiB`) | **`71.75%`** (`81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6) | `26.5 GiB` VRAM (`tp=1`) + BF16 Vision + DFlash2 (`tp=2` for `64K+` ctx) |
| **2× 32 GB / 96 GB — Ultra-Fast Reasoning MoE** *(2× R9700 / 2× RTX 5090 / RTX PRO 6000)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** 🚀 | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `28.3 GiB/card` (`tp=2`) or `1× 96 GB` (`tp=1`), native `fp8` KV · **`677 tok/s`** batch (`1.78×` faster vs stock; **`2.6×` faster** than Qwen3.8-Flash-Next!) |
| **2× 32 GB / 96 GB — Massive Vision + Long-Context MoE** *(2× R9700 / RTX PRO 6000; or 32 GB + 128 GB RAM)* | **[Qwen3.8-Flash-Next `IQR-v4`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni)** | `qwen3.8-next-flash-iqr-v4-v2.omni` (`113.36 GiB`) | **`76.49%`** (`95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval) | `TP=2` + `128 GB` RAM or `96 GB` workstation · Vision + native MTP + auto `i6r` KV (`171 tok/s`) |

- **AMD RDNA4 / RDNA3 / Strix Halo:** `ghcr.io/rkcth/radiance-omni:v3.1.1` (auto `i6r`/`i4r`/`i8`/`fp8` KV).
- **NVIDIA Blackwell (`sm_120`):** `ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1` (automatic `i8` fallback where RDNA4 `i6r`/`i4r` is configured; verified on real 16 GB Blackwell desktop silicon).
- **4 Built-In Profiles:** Every `v3.1.1` `.omni` defaults to `auto` and embeds `auto_uncensored`, `prose_en`, and `prose_de` — select per request via `"control_vector": "<name>"`.

---

## Attribution & Credits

- **Base Model:** **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** by the **Qwen Team** (Apache-2.0).
- **Speculative Drafter:** **[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)** by **z-lab**.
- **`16 GB` EXL3 v3.1 QAD Quantization (`3.50 bpw`):** **[Hero422/qwen3.8-27b-exl3-v3-rad](https://huggingface.co/Hero422/qwen3.8-27b-exl3-v3-rad)** (`v3.1-qad`) by **Hero422** (with `keptn42/radiance-ktq` kernels).
- **Upstream Engine & `32 GB` IQ8R `.rad` Container:** **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** and **[StillDeadcode/qwen3.8-27b-iq8r-dflash](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash)** by **StillDeadcode** and contributors.
- **`.omni` Packaging & HATS v3:** **[rkcth/radiance-omni](https://github.com/rkcth/radiance-omni)**.
