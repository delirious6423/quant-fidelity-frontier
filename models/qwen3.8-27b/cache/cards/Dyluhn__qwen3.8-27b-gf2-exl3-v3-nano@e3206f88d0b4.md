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

# Qwen3.8-27B — GF2 EXL3-V3 (Nano, 2.995 bpw)

Single `.rad` container of `Qwen/Qwen3.8-27B` for [radiance](https://codeberg.org/StillDeadcode/radiance) on AMD RDNA4 (`gfx1201`), quantized with the GF2 trellis codebook, per-tensor bit allocation, sequential Qronos, and R16 calibration-weighted head/embedding. Includes the BF16 vision tower and BF16 MTP head.

| | |
|---|---|
| File | `qwen3.8-27b-gf2-2.99bpw-nano-r16.rad` |
| SHA-256 | `4142051081cfd6fa151e3537e22e309bc1e55e528b8603a36711cfcfb404966c` |
| Text plane | `10,069,541,888 B` (`10.070 GB`, `2.9951 bpw`) |
| Encoding | EXL3-V3 `codebook=gf2`, `rows=r16` on `token_embd` (`K=2.0`) and `output` (`K=3.5`) |

## Running

Requires the `gf2` EXL3-V3 radiance plugins ([Dyluhn/radiance `gf2-v3-q27`](https://github.com/Dyluhn/radiance/tree/gf2-v3-q27)):

```bash
radiance --model qwen3.8-27b-gf2-2.99bpw-nano-r16.rad --tp 2 --kv-cache-dtype bf16 --max-model-len 262144
```
