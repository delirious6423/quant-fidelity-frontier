---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- radiance
- radiance-omni
- omni
- hats
- qwen3.8
- qwen4exp
- moe
- iqr-v4
- 4-bit
- gptq
- mtp
- vision
- amd
- rocm
- rdna4
---

# Qwen3.8-Flash-Next — Radiance Omni (`IQR-V4` + MTP, `.omni` v3.0.0)

Single-file, plug-and-play **`.omni` v1.0** bundle of **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** for **[Radiance Omni](https://github.com/rkcth/radiance-omni)** (built on upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**).

This `.omni` container packages everything in one self-verifying file:
- **IQR-V4** calibrated 4-bit trellis/codebook routed experts + `int8`/5-bit trunk + BF16 vision tower + native **MTP (depth 3)** speculative head from **[StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4)**
- Verified **`v3.0.0` embedded HATS control-vector profiles** (`auto` default + `auto_uncensored` per-request mode)
- Automatic hardware & sampling defaults (`T=0.6`, `top_p=0.95`, `top_k=20`, verified `i8` KV cache)

---

## File Details & Hardware Fit

| File | Size | Weights | Speculator | Recommended Hardware |
|---|---:|---|---|---|
| **`qwen3.8-next-flash-iqr-v4-v2.omni`** | **`113.36 GiB`** (`121,717,682,752 B`) | IQR-V4 MoE + BF16 Vision | Native MTP (depth 3) | **2× 32 GB GPUs (`tp: 2`) + 128 GB+ RAM** (expert-tiered), or **1× 16–32 GB GPU + 128 GB+ RAM** |

*(Verify full container integrity any time with `omni-cvec verify qwen3.8-next-flash-iqr-v4-v2.omni --full`.)*

---

## Quickstart — Plug-and-Play Launch

### 1. Minimal Config (`radiance.yaml` — Zero Extra Flags)

```yaml
server:
  host: "0.0.0.0"
  port: 8000
models:
  qwen3.8-flash-next:
    model: /models/qwen3.8-next-flash-iqr-v4-v2.omni
    tp: 2
```

*(For single-GPU expert-tiered serving, set `tp: 1`.)*

### 2. Launch via Docker (ROCm / AMD RDNA4)

```bash
docker run -d --name radiance-qwen38-flash-next \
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
   Automatically routes each request through tuned reasoning, coding, math, and formatting profiles, dramatically reducing runaway thinking loops and unlocking massive accuracy gains with zero extra API fields.
2. **Per-Request Uncensored Mode (`"control_vector": "auto_uncensored"`):**
   Add one JSON field to any `/v1/chat/completions` request to switch that single request to the embedded static refusal-projection profile (`scale: 1.0`, layers `10..44`) without restarting the server or affecting other requests:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-flash-next",
    "control_vector": "auto_uncensored",
    "messages": [{"role": "user", "content": "Write a tense suspense scene set in an abandoned lighthouse."}]
  }'
```

*(Pass `"control_vector": false` on any request to run completely unsteered.)*

---

## Locked `v3.0.0` QualityBench Results (`T=0.6`, `N=1,324`)

Evaluated apples-to-apples on `2× AMD Radeon AI PRO R9700 (gfx1201)` (`qwen3.8-next-flash-iqr-v4-v2.omni`, `tp: 2`, `c=6`, `64K` context, `T=0.6`, `seed=42`, `max_tokens=16384`):

| Benchmark (`N`) | Stock (`off`) | **Radiance Omni `v3.0.0`** | Relative Gain |
|---|---:|---:|---:|
| **AIME 2024+2025 (`60`)** | `70.00%` (`42/60`) | **`95.00%`** (`57/60`) | **`+35.71%`** |
| **BFCL Tools (`400`)** | `90.25%` (`361/400`) | **`91.75%`** (`367/400`) | **`+1.66%`** |
| **IFEval Strict (`541`)** | `92.05%` (`498/541`) | **`92.61%`** (`501/541`) | **`+0.61%`** |
| **BigCodeBench-Hard (`148`)** | `10.14%` (`15/148`) | **`31.08%`** (`46/148`) | **`+206.51%`** |
| **LiveCodeBench v6 (`175`)** | `51.43%` (`90/175`) | **`72.00%`** (`126/175`) | **`+40.00%`** |
| **5-Suite Macro (`1,324`)** | `62.77%` | **`76.49%`** | **`+21.86%`** |
| **5-Suite Micro (`1,324`)** | `75.98%` (`1,006/1,324`) | **`82.85%`** (`1,097/1,324`) | **`+9.04%`** |
| **16K Truncations** | `213` | **`40`** | **`-81.22%`** |
| **Total Completion Tokens** | `5,351,668` | **`4,219,110`** | **`-21.16%`** |
| **Total Wall Time (`2× R9700`)** | `10,514 s` | **`9,347 s`** | **`-11.10%`** |

---

## Attribution & Credits

- **Base Model & Native MTP Speculator:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the **Qwen Team** (`qwen-community-1.0`, see `LICENSE`).
- **Upstream Engine & Base IQR-V4 `.rad` Container:** [StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) and [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) by **StillDeadcode** and contributors.
- **`.omni` Packaging & HATS v3:** [rkcth/radiance-omni](https://github.com/rkcth/radiance-omni).
