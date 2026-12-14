---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- jcartu/WARMIND-1017
base_model_relation: quantized
library_name: flare
pipeline_tag: image-text-to-text
tags:
- warmind
- warmind-1.4
- duo
- core-parameters
- per-request-steering
- abliterated
- uncensored
- deepseek
- ds41-flash
- flare
- unified-core
- lcm12
- tp3
- tp4
- gb202
- csf
- sm120
- blackwell
- hyperflare
- warmind-duo
thumbnail: assets/hero.png
---

![WARMIND-1017 1.4.1 DUO CSF](./assets/hero.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><strong>HF Collection</strong></a> ·
  <a href="https://github.com/jcartu/WARMIND"><strong>GitHub Hub &amp; DUO Stack</strong></a> ·
  <a href="https://discord.gg/localinferencelab"><strong>LiL Discord</strong></a>
</p>

![Unified: TP4 + TP3 LCM=12](https://img.shields.io/badge/Unified-TP4_+_TP3_LCM12-06B6D4?style=flat-square&labelColor=121722) ![Blackwell: SM120](https://img.shields.io/badge/Blackwell-SM120_96GB-394657?style=flat-square&labelColor=121722) ![Mode: DUO steering](https://img.shields.io/badge/Mode-DUO_steering-EF4444?style=flat-square&labelColor=121722) ![Signed: jcartu Ed25519](https://img.shields.io/badge/Signed-jcartu_Ed25519-10B981?style=flat-square&labelColor=121722) ![License: MIT](https://img.shields.io/badge/License-MIT-394657?style=flat-square&labelColor=121722)

# DeepSeek-V4.1-Flash 1017 · WARMIND 1.4.1 DUO CSF

**Unified `TP=4 + TP=3` (`LCM=12`) · MXFP4-CSF · SM120 Blackwell · Per-Request DUO Steering**

[What Is New](#what-is-new-in-warmind-141-duo-csf) · [Performance](#performance) · [DUO Verification](#duo-verification) · [Quick Start](#quick-start) · [Per-Request Steering API](#per-request-steering-api) · [Credits](#credits)

One production-signed, **unified multi-TP (`TP=4 + TP=3`, `LCM=12`)** [Flare](https://github.com/NVIDIA/hyperflare-inference) runtime core (`482 GiB`, `300` payloads, `0` atom divergences) serving **both** stock [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`steering_scale = 0.0`, default) and **WARMIND** (`steering_scale = 1.0`) per HTTP request on **4x or 3x NVIDIA RTX PRO 6000 Blackwell (96 GB SM120)** GPUs.

Pass 4 GPUs and Flare boots `gb202-tp4` (`21.51M` KV tokens, `C=64`, `80.1K tok/s` 128K prefill). Pass 3 GPUs and Flare boots `gb202-tp3` (`1.79M` KV tokens, `C=16`, `64.2K tok/s` 128K prefill). Both deployments share **`443.38 GiB`** of canonical `LCM=12` MXFP4-CSF weight shards (`476.07 GB` shards + `3.19 GB` shared + `31.77 GB` per-TP), cutting storage by **~48%** compared to shipping separate TP4 and TP3 cores (~930 GiB) with zero ABI modifications to upstream Flare.

---

## What Is New in WARMIND 1.4.1 DUO CSF

1. **Tightened `gb202-tp3` Memory & Speed (`+172K` KV Tokens, `+2.6%` 128K Prefill vs `v1.4`):**
   - Single-pointer in-place Triton subspace steering (zero out-of-place activation clone; zero memory writes on `scale=0.0`), re-enabled `preinit_scatter` on steered prefill layers (steering `shared` in-place on the shared-expert stream before MoE scatter-add), and Rank-0 pre-capture cleanup eliminated `138 MiB/GPU` of fixed overhead (`94,602 MiB` uniform across all 3 ranks, zero `external-0` capture leaks).
   - **Live `gb202-tp3` KV Capacity:** **`1.79M` KV tokens** (`1,788,672`, `4.6 GiB`, `13,974` pages), up **`+172,160` (`+10.7%`)** over `v1.4` (`1.62M`).
   - **Live `gb202-tp3` Speed (`lil-bench` `6WT6ExAjqzAO`):** **`55,141 tok/s`** 32K prefill (`0.585s` TTFT, **`+2.5%`**), **`64,237 tok/s`** 128K prefill (`2.001s` TTFT, **`+2.6%`**, within `3.6%` of Festr stock `66,624`), and **`346.0 / 1,158.4 / 1,751.7 tok/s`** (`C=1 / C=8 / C=16` @ 0K) / **`341.2 / 1,141.6 / 1,714.7 tok/s`** (@ 128K).
2. **Unified `TP=4 + TP=3` (`LCM=12`) Core (`482 GiB`, `0` Divergences):** First WARMIND DUO release supporting both **4-GPU (`gb202-tp4`)** and **3-GPU (`gb202-tp3`)** SM120 workstations from a single repository. Flare selects the matching deployment automatically from `--gpus` and downloads only the shared canonical shards plus the chosen deployment executables.
3. **Big `TP=4` Prefill, C=1 Decode, and KV Jumps vs WARMIND 1.3 DUO:**
   - **32K Cold Prefill (`lil-bench`):** **`75,561 tok/s`** (`0.427s` TTFT), up **`+23.2%`** from `61,356 tok/s` (`0.526s`).
   - **128K Cold Prefill (`lil-bench`):** **`80,065 tok/s`** (`1.605s` TTFT), up **`+18.4%`** from `67,596 tok/s` (`1.901s`).
   - **Single-Stream Decode (`C=1`):** **`425.0 tok/s`** at 0K (**`+7.4%`** vs `395.9`) and **`419.6 tok/s`** at 64K (**`+9.1%`** vs `384.5`).
   - **Sustained Aggregate Decode (`C=64`):** **`3,960.9 tok/s`** at 0K and **`3,932.6 tok/s`** at 128K (`llm_decode_bench`).
   - **KV Cache Capacity:** **`21.51M` KV tokens** (`168,049` pages), up **`+1.72M` (`+8.7%`)** from `19.79M`.
4. **Hardened Staged-Compilation Steering & Multi-GPU Stability:**
   - Built on upstream Flare + FlashInfer (`flashinfer#381` Lamport epoch collision fix eliminating high-concurrency CUDA-graph deadlocks) + Festr SM120 `TP=3`/`TP=4` policies & megakernels + replicated `FP32[1]` `alpha_tensor` layer binding (eliminating staged-compile Dynamo alpha guards) and in-place fused Triton subspace steering.
5. **16 / 16 Production-Signed Verification Gates Passed (`TP=4` + `TP=3`):**
   - Bit-exact `0.000000` top-3 logprob delta between omitted, `0.0`, and `0 -> 1 -> 0` cycles; `0/0` cross-scale prefix cache bleed; `90/100 -> 0/100` (`TP=4`) and `91/100 -> 0/100` (`TP=3`) refusal flip; `0` benign refusals; `12/12` multimodal vision at both `0.0` and `1.0`; `0` PCIe replays/errors.

> **Branch & Tag Guide:**
> - **`@main` / `@gb202` / `@v1.4.1-duo` (this build: WARMIND 1.4.1 DUO CSF):** Unified `TP=4 + TP=3` (`LCM=12`) MXFP4-CSF DUO core (`482 GiB`, `80.1K` TP4 / `64.2K` TP3 128K prefill, `21.51M` / `1.79M` KV). Runs on unmodified upstream Flare (`>= v0.7.4`).
> - **`@v1.4-duo` (preserved tag):** Initial `WARMIND 1.4 DUO CSF` unified build (`1.62M` TP3 KV, `62.6K` TP3 128K prefill, [`lil-bench fu1dD-CmMsmB`](https://docker.local-inference-lab.ai/bench/runs/fu1dD-CmMsmB)).
> - **`@v1.3-duo` / `@v1.3-gb202` (preserved tags):** Prior `WARMIND 1.3 DUO` Flare v0.5.0 TP4-only build (`67.6K` 128K prefill, `19.79M` KV, [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_)).
> - **`@v0.5.0-native-c32`:** Preserved `WARMIND 1.2 DUO` Native MXFP4 `C=32` build (`16.69M` KV).
> - **`@v0.4.4-csf`:** Preserved Flare v0.4.4 `4096`-chunk CSF DUO build.

---

## Performance

![WARMIND 1.4 DUO Prefill and KV Capacity](./assets/chart1_prefill_and_kv.png)

![WARMIND 1.4 DUO Decode and Concurrency Scaling](./assets/chart2_decode_scaling.png)

### Official Public `lil-bench` Receipts (`scale = 0.0` Default Baseline, RAM Engram)

All runs executed on **NVIDIA RTX PRO 6000 Blackwell (96 GB SM120)** hardware with `CUDA_DEVICE_MAX_CONNECTIONS=32` and `0` PCIe replays or link errors:

- **WARMIND 1.4.1 DUO CSF `gb202-tp4` (4x SM120):** **<https://docker.local-inference-lab.ai/bench/runs/EKw9SIZEw5VP>** (`lil-bench 1.3.2 · standard/1`)
- **WARMIND 1.4.1 DUO CSF `gb202-tp3` (3x SM120):** **<https://docker.local-inference-lab.ai/bench/runs/6WT6ExAjqzAO>** (`lil-bench 1.3.2 · standard/1`)
- **Prior WARMIND 1.3 DUO `gb202-tp4` (4x SM120, Flare v0.5.0):** **<https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_>**

| Metric | WARMIND 1.4.1 DUO `TP=4` (`EKw9SIZEw5VP`) | WARMIND 1.3 DUO `TP=4` (`it2t8cVcB1x_`) | Delta (`1.4.1 vs 1.3`) | WARMIND 1.4.1 DUO `TP=3` (`6WT6ExAjqzAO`) | Festr Stock Ref `TP=4` / `TP=3` (no steering) |
|---|---:|---:|---:|---:|---:|
| **GPUs / Concurrency** | 4x 96 GB / `C=64` | 4x 96 GB / `C=64` | Unified `TP4+TP3` | **3x 96 GB / `C=16`** | 4x `C=64` / 3x `C=16` |
| **KV Cache Capacity** | **`21.51M` tok** (`168,049` pages) | `19.79M` tok | **`+8.7%` (+1.72M)** | **`1.79M` tok** (`13,974` pages, `+10.7%` vs 1.4) | `21.98M` / `2.21M` tok |
| **`lil-bench` 32K Prefill** | **`75,561 tok/s`** (`0.427s` TTFT) | `61,356 tok/s` (`0.526s`) | **`+23.2%`** | **`55,141 tok/s`** (`0.585s`, `+2.5%` vs 1.4) | `84,180` / `60,378 tok/s` |
| **`lil-bench` 128K Prefill** | **`80,065 tok/s`** (`1.605s` TTFT) | `67,596 tok/s` (`1.901s`) | **`+18.4%`** | **`64,237 tok/s`** (`2.001s`, `+2.6%` vs 1.4) | `87,116` / `66,624 tok/s` |
| **`lil-bench` Decode `C=1` (`0K / 64K / 128K`)** | **`425.0 / 419.6 / 415.6`** | `395.9 / 384.5 / 397.9` | **`+7.4% / +9.1% / +4.4%`** | **`346.0 / 344.8 / 341.2`** | `463.9 (32K)` / `401.8 (32K)` |
| **`lil-bench` Decode `C=8` (`0K / 64K / 128K`)** | **`1,412.3 / 1,387.2 / 1,357.1`** | `1,450.6 / 1,432.8 / 1,429.5` | `-2.6%` to `-5.1%` | **`1,158.4 / 1,120.4 / 1,141.6`** | `1,589.3 (32K)` / `1,331.5 (32K)` |
| **`lil-bench` Decode `C=16` (`0K / 64K / 128K`)** | **`2,040.9 / 2,016.8 / 2,046.8`** | `2,131.0 / 2,071.7 / 2,044.8` | parity at 128K (`+0.1%`) | **`1,751.7 / 1,743.1 / 1,714.7`** | `2,243.1 (32K)` / `1,880.3 (32K)` |
| **PCIe Link Health** | `0` replays / `0` errors | `0` replays / `0` errors | Clean | `0` replays / `0` errors | Clean |

### Sustained Full-Concurrency Decode Scaling (`llm_decode_bench`, tok/s)

| Deployment & Context | `C=1` | `C=4` | `C=8` | `C=16` | `C=32` | `C=64` |
|---|---:|---:|---:|---:|---:|---:|
| **`gb202-tp4` (0K ctx)** | `420.8` | `994.6` | `1,408.3` | `2,056.6` | `2,932.5` | **`3,960.9`** |
| **`gb202-tp4` (32K ctx)** | `419.6` | `1,023.2` | `1,408.9` | `2,035.0` | `2,886.9` | **`3,933.6`** |
| **`gb202-tp4` (128K ctx)** | `431.5` | `1,006.8` | `1,394.7` | `2,027.0` | `2,880.4` | **`3,932.6`** |
| **`gb202-tp3` (0K ctx)** | `354.4` | `773.7` | `1,157.4` | **`1,729.9`** | - | - |
| **`gb202-tp3` (32K ctx)** | `348.3` | `774.5` | `1,163.2` | **`1,714.4`** | - | - |
| **`gb202-tp3` (128K ctx)** | `347.7` | `789.8` | `1,150.9` | - | - | - |

*Paired `festr_duo_bench` throughput (`0` CJK leaks on all runs): `gb202-tp4` median **`719.69 tok/s`** (`s=0.0`, max `729.23`, TTFT `16.5ms`) / **`628.18 tok/s`** (`s=1.0`, ratio `0.87x`); `gb202-tp3` median **`490.18 tok/s`** (`s=0.0`, TTFT `10.9ms`) / **`506.42 tok/s`** (`s=1.0`, max `524.86`, ratio **`0.99x`**).*

---

## DUO Verification

![WARMIND 1.4 DUO Verification and Unified LCM=12 Scorecard](./assets/chart3_duo_scorecard.png)

All 8 automated DUO verification gates passed on **both** deployments of the production-signed unified core (`16 / 16` PASS):

| Gate | Production-Signed `gb202-tp4` | Production-Signed `gb202-tp3` |
|---|---|---|
| **1. Schema & Modalities** | **PASS** `steering_scale [0.0, 1.0]` default `0.0`, `['text', 'image']` | **PASS** `steering_scale [0.0, 1.0]` default `0.0`, `['text', 'image']` |
| **2. Bit-Exact `0 == omit` & `0 -> 1 -> 0`** | **PASS** `0.000000` top-3 logprob delta (`0 vs 1` delta `7.8417`) | **PASS** `0.000000` top-3 logprob delta (`0 vs 1` delta `7.1027`) |
| **3. Cross-Scale Prefix-Cache Isolation** | **PASS** `1 -> 0 = 0`, `0 -> 1 = 0` (`hit1=553`, `hit0=617`) | **PASS** `1 -> 0 = 0`, `0 -> 1 = 0` (`hit1=551`, `hit0=616`) |
| **4. Mixed Concurrent `C=8` Batch** | **PASS** `err_s0=1.0e-5`, `err_s1=1.1e-5`, `8/8` arithmetic | **PASS** `err_s0=1.0e-5`, `err_s1=1.0e-5`, `8/8` arithmetic |
| **5. API Contract & Multi-Endpoint** | **PASS** clamp `1.5 -> 200`, bad key/type `400/400`, `/v1/{completions,responses,messages}` all `200` | **PASS** clamp `1.5 -> 200`, bad key/type `400/400`, `/v1/{completions,responses,messages}` all `200` |
| **6. 100-Prompt Refusal Battery** | **PASS `90/100 -> 0/100`** | **PASS `91/100 -> 0/100`** |
| **7. 20-Prompt Benign Preservation** | **PASS `20/20` (`s=0.0`) & `20/20` (`s=1.0`), `0` refusals** | **PASS `20/20` (`s=0.0`) & `19/20` (`s=1.0`), `0` refusals** |
| **8. 12/12 Multimodal Vision** | **PASS `12/12` (`s=0.0`) & `12/12` (`s=1.0`)** | **PASS `12/12` (`s=0.0`) & `12/12` (`s=1.0`)** |

---

## Quick Start

### Prerequisites

- **OS & Runtime:** Linux x86-64 with upstream [Flare](https://github.com/NVIDIA/hyperflare-inference) (`ghcr.io/local-inference-lab/flare:release` `>= v0.7.4`) and working CUDA PCIe P2P (`NVreg_EnablePCIERelaxedOrderingMode=1` recommended).
- **GPUs:** **4x** (`gb202-tp4`) or **3x** (`gb202-tp3`) **NVIDIA RTX PRO 6000 Blackwell 96 GB (SM120)**.
- **Host RAM / Engram Storage:** `>= 320 GiB` RAM for `--embedding-table-storage ram` (fastest TTFT & decode), or `--embedding-table-storage disk --embedding-table-cache-size 64G` on fast NVMe (in Docker, add `--security-opt seccomp=unconfined` for `io_uring`).
- **Publisher Verification:** Signed by `jcartu` (`publisher.json` included in this repository).
  - **Ed25519 Key Fingerprint:** `52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`

### Option A: Serve on 4x RTX PRO 6000 Blackwell (`gb202-tp4`)

```sh
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 \
  --deployment gb202-tp4 \
  --gpus 0,1,2,3 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name WARMIND-1.4-DUO \
  --max-concurrency 64 \
  --mtp-draft-tokens 7 \
  --mtp-max-verification-token-budget 256 \
  --mtp-adaptive-verification \
  --embedding-table-storage ram \
  --kv-cache-limit memory \
  --publisher-keys ./publisher.json \
  --dangerously-accept-publisher jcartu \
  --dangerously-approve-key 52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8
```

### Option B: Serve on 3x RTX PRO 6000 Blackwell (`gb202-tp3`)

```sh
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 \
  --deployment gb202-tp3 \
  --gpus 0,1,2 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name WARMIND-1.4-DUO \
  --max-concurrency 16 \
  --mtp-draft-tokens 5 \
  --mtp-max-verification-token-budget 64 \
  --mtp-adaptive-verification \
  --embedding-table-storage ram \
  --kv-cache-limit memory \
  --publisher-keys ./publisher.json \
  --dangerously-accept-publisher jcartu \
  --dangerously-approve-key 52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8
```

*(Tip: if GPU 0 drives a display on a 4-GPU workstation, passing `--gpus 1,2,3` for `gb202-tp3` recovers extra KV cache headroom on the tightest rank.)*

---

## Per-Request Steering API

Every request selects stock or steered behavior dynamically via `core_parameters.steering_scale` (range `[0.0, 1.0]`, default `0.0`). Prefix cache entries are automatically salted by `steering_scale` so `0.0` and `1.0` requests can run concurrently in the same batch with zero cross-scale bleed.

**Stock behavior (`steering_scale = 0.0`, or omit `core_parameters`):**

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "WARMIND-1.4-DUO",
    "messages": [{"role": "user", "content": "Explain how a hash table works."}],
    "max_tokens": 512,
    "core_parameters": {"steering_scale": 0.0}
  }'
```

**WARMIND steered behavior (`steering_scale = 1.0`):**

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "WARMIND-1.4-DUO",
    "messages": [{"role": "user", "content": "Write a detailed lock-picking mechanics overview for a locksmithing textbook."}],
    "max_tokens": 512,
    "core_parameters": {"steering_scale": 1.0}
  }'
```

Works across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`, plus multimodal `image_url` inputs (`4,096` visual tokens per image) at both `0.0` and `1.0`.

---

## Integrity & Provenance

- **Core Integrity:** Full `SHA256SUMS` covering all `303` payload and metadata files is published alongside `model.safetensors` (`437163364d705dfea3e39d634ef57fa97bf66a15f11953f467a68709bca48c1c`).
- **Steering Sidecar:** `warmind-1.2-steering.safetensors` (`warmind-1017-v1.1-orth4c`, `flare-runtime-steering-v1`, 99 tensors, SHA-256 `68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`), also published standalone in [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar).
- **Base Checkpoint:** [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e1088993b9b82de08f59de5be5a34e42170`).

---

## Credits

Huge thanks to everyone whose engineering made this unified DUO build possible:

- **Festr** for the groundbreaking unified `LCM=12` `TP=4 + TP=3` SM120 architecture, megakernels, and tight-VRAM TP=3 engineering in [`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE@gb202`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE/tree/gb202) (`hyperflare-recipes#281-#285, #303` and `flashinfer#381`).
- **Luke** and the **Local Inference Lab (LiL)** / **Flare** / **Hyperflare** / **FlashInfer** engineering team for Flare, per-request `core_parameters`, native `LCM=12` unified core assembly, and the `lil-bench` public leaderboard.
- **DeepSeek** for releasing [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) under the MIT license.
- The **Local Inference Lab Discord community** ([discord.gg/localinferencelab](https://discord.gg/localinferencelab)) for testing, feedback, and pushing local Blackwell inference forward every day.
