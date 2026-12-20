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
- w8a8
- gptq
- hadamard
- dflash2
- vision
- amd
- rocm
- rdna4
---

# Qwen3.8-27B — Radiance Omni (`IQ8R` + DFlash2, `.omni` v3.0.0)

Single-file, plug-and-play **`.omni` v1.0** bundle of **[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** for **[Radiance Omni](https://github.com/rkcth/radiance-omni)** (built on upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**).

This `.omni` container packages everything in one self-verifying file:
- **IQ8R (`W8A8` Hadamard-rotated `int8` GPTQ)** weights + BF16 vision tower from **[StillDeadcode/qwen3.8-27b-iq8r-dflash](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash)**
- Bundled **[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)** block-diffusion speculative drafter
- Verified **`v3.0.0` embedded HATS control-vector profiles** (`auto` default + `auto_uncensored` per-request mode)
- Automatic hardware & sampling defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, `i8` KV cache)

---

## File Details & Hardware Fit

| File | Size | Weights | Speculator | Recommended Hardware |
|---|---:|---|---|---|
| **`qwen3.8-27b-iq8r-dflash-v2.omni`** | **`28.77 GiB`** (`30,894,973,504 B`) | IQ8R (`W8A8`) + BF16 Vision | DFlash2 | **1× 32 GB GPU (`tp: 1`)** fully GPU-resident (`32K` `i8` KV), or **1× 16 GB GPU + 48 GB RAM** layer-tiered |

*(Verify full container integrity any time with `omni-cvec verify qwen3.8-27b-iq8r-dflash-v2.omni --full`.)*

---

## Quickstart — Plug-and-Play Launch

### 1. Minimal Config (`radiance.yaml` — Zero Extra Flags)

```yaml
server:
  host: "0.0.0.0"
  port: 8000
models:
  qwen3.8-27b:
    model: /models/qwen3.8-27b-iq8r-dflash-v2.omni
```

### 2. Launch via Docker (ROCm / AMD RDNA4)

```bash
docker run -d --name radiance-qwen38-27b \
  --ulimit core=0:0 \
  --security-opt seccomp=unconfined \
  --network host \
  --device /dev/kfd --device /dev/dri \
  -e HSA_ENABLE_COREDUMP=0 \
  -v /path/to/models:/models:ro \
  -v /path/to/radiance.yaml:/etc/radiance/radiance.yaml:ro \
  ghcr.io/rkcth/radiance-omni:latest \
  --config /etc/radiance/radiance.yaml
```

*(Native binary: `radiance --config radiance.yaml`. To attach the full offline `omni_5` co-processor tool suite — `omni_math`, `omni_sym`, `omni_lua`, `omni_kb_search`, `omni_kb_get` — run `radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8003`.)*

---

## Two Built-In Modes

Every `.omni` file ships with two ready-to-use modes out of the box — no extra downloads or flags required:

1. **Normal Mode (`auto` — active by default):**
   Automatically routes each request through tuned reasoning, coding, math, and formatting profiles, dramatically reducing runaway thinking loops and boosting accuracy with zero extra API fields.
2. **Per-Request Uncensored Mode (`"control_vector": "auto_uncensored"`):**
   Add one JSON field to any `/v1/chat/completions` request to switch that single request to the embedded static refusal-projection profile (`scale: 1.0`, layers `10..58`) without restarting the server or affecting other requests:

```bash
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

## Locked `v3.0.0` QualityBench Results (`T=0.6`, `N=1,324`)

Evaluated apples-to-apples on `2× AMD Radeon AI PRO R9700 (gfx1201)` (`qwen3.8-27b-iq8r-dflash-v2.omni`, `2× tp=1`, `c=4/GPU`, `32K` context, `T=0.6`, `seed=42`, `max_tokens=16384`):

| Benchmark (`N`) | Stock (`off`) | **Radiance Omni `v3.0.0`** | Relative Gain |
|---|---:|---:|---:|
| **AIME 2024+2025 (`60`)** | `61.67%` (`37/60`) | **`81.67%`** (`49/60`) | **`+32.43%`** |
| **BFCL Tools (`400`)** | `89.50%` (`358/400`) | **`89.75%`** (`359/400`) | **`+0.28%`** |
| **IFEval Strict (`541`)** | `91.68%` (`496/541`) | **`92.24%`** (`499/541`) | **`+0.61%`** |
| **BigCodeBench-Hard (`148`)** | `20.27%` (`30/148`) | **`31.08%`** (`46/148`) | **`+53.33%`** |
| **LiveCodeBench v6 (`175`)** | `52.57%` (`92/175`) | **`64.00%`** (`112/175`) | **`+21.74%`** |
| **5-Suite Macro (`1,324`)** | `63.14%` | **`71.75%`** | **`+13.64%`** |
| **5-Suite Micro (`1,324`)** | `76.51%` (`1,013/1,324`) | **`80.44%`** (`1,065/1,324`) | **`+5.14%`** |
| **16K Truncations** | `169` | **`42`** | **`-75.15%`** |
| **Total Completion Tokens** | `5,272,595` | **`4,042,514`** | **`-23.33%`** |
| **Total Wall Time (`2× R9700`)** | `15,337 s` | **`8,778 s`** | **`-42.77%`** |

---

## Attribution & Credits

- **Base Model:** [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the **Qwen Team** (Apache-2.0).
- **Speculative Drafter:** [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) by **z-lab**.
- **Upstream Engine & Base IQ8R `.rad` Container:** [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) and [StillDeadcode/qwen3.8-27b-iq8r-dflash](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) by **StillDeadcode** and contributors.
- **`.omni` Packaging & HATS v3:** [rkcth/radiance-omni](https://github.com/rkcth/radiance-omni).
