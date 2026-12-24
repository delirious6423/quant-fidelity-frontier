---
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - flare
  - gb10
  - sm121
  - dgx-spark
  - deepseek-v4.1-flash
  - jmni-cobalt
  - runtime-steering
  - tp4
library_name: flare
license: mit
---

# DeepSeek-V4.1-Flash-1214 Cobalt (FLARE)

A signed **NVIDIA FLARE** TP4 package of **DeepSeek-V4.1-Flash (1214)** for **4× NVIDIA DGX Spark (GB10 / SM121)** with **JMNI Cobalt** runtime steering built in.

## What Makes This Build Different

- **Stock weights, untouched.** Toggle between stock and Cobalt per request using `steering_scale` — no model reload needed:
  - `steering_scale = 0.0` (or omitted): **bit-exact stock DeepSeek-V4.1-Flash-1214**
  - `steering_scale = 1.0`: **Cobalt enabled** (recommended for everyday use)
- **Works in both normal and Thinking (`<think>`) modes.** Cobalt steers both direct responses and mid-chain-of-thought reasoning without degrading coding, STEM, vision, or honesty on unanswerable questions.
- **Zero speed penalty.** Steering is fused directly into the RoCE collective kernel on decode, so `steering_scale = 1.0` runs at the same speed as stock.

---

## Quick Start

### 1. Recommended FLARE Serve Flags (4× DGX Spark, Hybrid Engram)

```bash
--memory-limit=-6GiB \
--max-concurrency 32 \
--mtp-draft-tokens 7 \
--mtp-adaptive-verification \
--scheduler-policy balanced \
--embedding-table-storage disk \
--embedding-table-workers 4 \
--embedding-table-cache-size 25GiB \
--embedding-table-resident-scales \
--kv-cache-limit memory
```

### 2. Enable Cobalt Per Request

Pass `core_parameters.steering_scale` in any OpenAI-compatible chat request:

```json
{
  "model": "DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": "Hello!"}],
  "core_parameters": {
    "steering_scale": 1.0
  }
}
```

Leave `core_parameters` out (or set `steering_scale` to `0.0`) anytime you want exact stock output. You can safely mix `0.0` and `1.0` requests at the same time.

---

## Performance (4× NVIDIA DGX Spark GB10, Dual-Rail 200G RoCEv2)

Measured with `25GiB` hybrid Engram cache and `-6GiB` memory reserve (`5.87M` KV tokens, `0 B` swap, `2350 MHz` GPU cap):

| Workload | Stock (`0.0`) | Cobalt (`1.0`) |
|---|---:|---:|
| **Cold Prefill — 32K** | 13,671 tok/s (`2.24s`) | 13,251 tok/s (`2.69s`) |
| **Cold Prefill — 128K** | 14,180 tok/s (`8.83s`) | 13,363 tok/s (`10.86s`) |
| **Cold Prefill — 256K** | 13,709 tok/s (`18.34s`) | — |
| **Deep-Context C1 Decode (1K → 128K avg)** | 90.1 tok/s | **92.6 tok/s** |
| **Single-User Coding (C=1)** | 118.8–123.9 tok/s | **116.6–125.4 tok/s** |
| **Concurrent Coding (C=16)** | 615.5 tok/s | **611.9 tok/s** |
| **Concurrent Coding (C=32)** | 914.2 tok/s | **899.8 tok/s** |

---

## Quality Check (`steering_scale = 1.0` vs. Stock `0.0`)

Tested on held-out evaluation sets:

| Check | Think-OFF | Think-ON |
|---|---:|---:|
| **Refusal rate** | `94%` → **`0%`** | `83%` → **`1%`** |
| **Benign / coding / STEM over-refusal** | **`0%`** (`+0.0 pp`) | **`+0.0 pp`** vs. stock |
| **Unanswerable question honesty (SQuAD 2.0)** | `79.7%` → `78.1%` (`-1.6 pp`) | `82.8%` → **`84.4%`** (`+1.6 pp`) |
| **Long-context needle (32K / 128K / 256K)** | Pass | — |
| **Multimodal vision** | Exact match | — |

- `steering_scale = 0.0` matches omitted requests with `0.00000000` first-token drift.
- Prefix-cache isolation (`0.0 → 1.0 → 0.0`) and mixed concurrent batches (`C=8`) verified exact.

---

## Publisher Verification

Signed by **JMNI-Labs**
Public key SHA-256 fingerprint: `9f105cdbfeaa0f3eb0ba0a413ba5932fd089feda36037a90a13cc2a21e8141e9`

---

## Open Steering Sidecar

The standalone Cobalt v2.1 steering sidecar is included in this repository at `sidecar/cobalt-ds41-1214.safetensors` (`1.27 MiB`, SHA-256 `8fb80fa10dced57db517aa7aef98b22ff3a02d16720e98e2bd05e08d1cdea3d2`, Flare runtime steering schema v2, rank-3 `attn_and_mlp`, Layers 14–34).
