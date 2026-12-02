---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - radiance
  - exl3
  - gf2
datasets:
  - StillDeadcode/qwen3.8-27b-quant-challenge
---

# Qwen3.8-27B — GF2 EXL3-V3 (Tiny, 3.994 bpw)

Single `.rad` container of `Qwen/Qwen3.8-27B` for [radiance](https://codeberg.org/StillDeadcode/radiance) on AMD RDNA4 (`gfx1201`), quantized with the GF2 trellis codebook, per-tensor bit allocation, zero-byte Jensen-Walsh MLP + KV/Q-gate isomorphic packing, sequential Qronos, and direct Layer-64 R16 calibration-weighted head/embedding. Includes the BF16 vision tower and BF16 MTP head.

| | |
|---|---|
| File | `qwen3.8-27b-gf2-3.99bpw-tiny-r16.rad` |
| SHA-256 | `755f080523d571b38ac85f4dda91f4a5ce892cf714098fa63e7f7b9e8a9bde8a` |
| Text plane | `13,428,261,888 B` (`13.428 GB`, `3.9941 bpw`) |
| Encoding | EXL3-V3 `codebook=gf2`, `rows=r16` on `token_embd` (`K=3.0`) and `output` (`K=4.5`) |
| `golden/public` (`gen.u8`) | `0.006693` mean KLD / `97.22%` top-1 across all 596 docs (`0.005700` across 595/596 ex-`doc=93`) |

## Running

Requires the `gf2` EXL3-V3 radiance plugins ([Dyluhn/radiance `gf2-v3-q27`](https://github.com/Dyluhn/radiance/tree/gf2-v3-q27)):

```bash
radiance --model qwen3.8-27b-gf2-3.99bpw-tiny-r16.rad --tp 2 --kv-cache-dtype bf16 --max-model-len 262144
```
