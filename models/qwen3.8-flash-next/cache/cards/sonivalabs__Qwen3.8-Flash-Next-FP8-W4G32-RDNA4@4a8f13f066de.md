---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-license-1.0
license_link: LICENSE
pipeline_tag: text-generation
tags:
  - qwen3
  - moe
  - fp8
  - int4
  - quantized
  - rdna4
  - gfx1201
  - rocm
  - amd
  - sonivalabs
---

# Qwen3.8-Flash-Next — FP8-Dense + W4G32-MoE (RDNA4)

Soniva Labs quantized build. Every quantized tensor here was produced by us from the
**official upstream BF16 checkpoint**; no third-party quantized tensor or metadata was
reused.

| | |
| --- | --- |
| base model | `Qwen/Qwen3.8-Flash-Next` |
| base revision | `812d96e10a0dd82b69d749e68693698cf6c36daa` (BF16, 131 shards / 360 GB) |
| dense trunk | **FP8 E4M3**, one `float32` scale per row (`s = absmax(row)/448`) |
| routed experts | **W4A16 g32 INT4**, group 32, zero point 8, `s = absmax(group)/7` |
| kept in BF16 | router, `shared_expert_gate`, shared expert, all norms, conv taps, `A_log`, `dt_bias`, `embed_tokens`, `lm_head`, the final mixer, the MTP drafter's dense tensors, the visual tower |
| PLE | F8_E4M3 with one global scale (`ngram_embedding.weight_scale`) |

## Tensor layout

Dense projections (attention + hyper-connection mixers):

```
<name>          F8_E4M3  [N, K]
<name>_scale    F32      [N]        one scale per row
```

Routed experts (512 per layer, and 512 in the MTP drafter):

```
<name>.weight_packed   I32   [N, K/8]    one uint4 per 32 K-elements
<name>.weight_scale    BF16  [N, K/32]   one scale per group
```

Packing, for group `u` (32 K-elements) and word `wi` (0..3) of the `uint4`: element
`32u + 8wi + 2j` is the low nibble of byte `j`, and element `32u + 8wi + 2j + 1` is the
high nibble. Nibble `n` decodes to `(n - 8) * scale`. The scale is stored bf16 and the
weights were rounded against the bf16-rounded scale, so dequantization is exact with
respect to the stored value.

## Why this split

- FP8 dense keeps the original 2-ops/byte kernel path. A g32 dense trunk measured
  ALU-bound (~12 ops/byte of nibble unpack) and *slower* than FP8 while also missing a
  0.998 layer-cos gate; FP8 is at 0.9997 weight cos.
- g32 experts are *slightly larger* in bits-per-weight than the g128 INT4 they replace —
  4.5 bpw vs 4.125 bpw, which costs **+1.24 GB/card** of VRAM — but they quantize more
  faithfully: 0.9953 vs 0.9925 weight cos against the same reference.

## Measured

Gate results and the interleaved benchmark against the locked FP8/g128 build are
published at https://sonivalabs.ai. Summary of the run that produced this directory:

| metric | value |
| --- | --- |
| worst-layer cos vs a BF16 numpy oracle (layers 0-3, positions 1-19) | **0.998730** (0.996537 including position 0, the cold-PLE outlier) |
| per-layer worst cos | 0.99961 / 0.99915 / 0.99885 / 0.99873 |
| weight cos vs BF16 | dense 0.99961 min / 0.99972 mean; experts 0.98983 / 0.99525 |
| VERIFYCHK M=4 vs M=1 argmax | **0 differences over 7 rounds** |
| round time, `engine_fp8s` (4× Radeon AI PRO R9700, HIP Graphs) | **16.1–16.3 ms/round** across six 32–128-token windows |
| throughput, chat windows (32→128 new tokens) | **151–189 tok/s** (code windows 132–185; tok/s tracks drafter accept rate, round time does not) |
| round time vs the FP8/g128 baseline (32-token) | +0.07 ms (chat), +0.09 ms (code) |
| 128-token repetition onset | chat token 44 (baseline 43), code token 59 (baseline 52) |
| VRAM per card (TP4, 4x 32 GB) | 22.34 GB |

The reference for the cos numbers is a numpy transcription of layers 0-3 run on the
upstream BF16 checkpoint, not on any quantized build.

## Cold prefill — 8-stage sprint (`soniva-infer` v0.6.0, 2027-01-01)

The v0.6.0 runtime closes the cold-prefill sprint to its eighth stage: the
**`SNV_CMAX=512`** chunked prefill (two-half dense GEMM `snv_gemm_t_2h`, runtime
cap `SONIVA_PREFILL_CMAX`, GDN chunk arrays 512), **BF16 AllReduce**
(`SONIVA_AR_BF16=1`, default) and a **BF16 ring Reduce-Scatter + All-Gather**
(`SONIVA_AR_RING=1`, default when `TP == 4 && chunk_C > 1`; `SONIVA_AR_RING=0`
restores the exact direct all-to-all bf16 path on the same binary; 1.5P
egress/rank instead of 3P, reuses the existing `ar_recv` slots, 0 new VRAM).
Library build **`1141604e14d7d94fd6c89c1a591ca33d`** (guarded build PASS: 89,917
instructions, 0 unknown, 173/173 barrier pairs, 143 kernels, 51/51 dry-run spec,
dry run 55/0, 32 `soniva_*` exports unchanged, 335/335 unit tests; ring kernels
0 scratch / 0 spills).

Live cold TTFT on the reference 4× Radeon AI PRO R9700 node (TP4, this
checkpoint, thinking off, medians n=3):

| workload | before (v0.4.2) | **v0.6.0 live** | Δ vs v0.4.2 | prefill tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4K cold TTFT | 3.238 s | **1.387 s** | **−57.2 %** | **3,523** |
| 64K cold TTFT | 53.692 s | **21.183 s** | **−60.5 %** | **3,096** |
| 128K cold TTFT | 119.475 s | **47.305 s** | **−60.4 %** | **2,754** |
| decode round p50 | — | flat | 1.0008–1.0082× (ring arm) | — |
| GSM8K (`exact_match,flexible-extract`, n=400, `enable_thinking=False`) | — | **0.905** | PASS (baseline 0.9075, Δ −0.0025) | — |

- The last stage alone (BF16 ring RS+AG, `SONIVA_AR_RING`) measured **−12.29 %
  (4K) / −9.12 % (64K) / −7.66 % (128K)** TTFT against the previous production
  build (`7dc63e5a…`, which already had `SNV_CMAX=512` + `SONIVA_AR_BF16=1`),
  prefill 3,523 / 3,096 / 2,754 tok/s, decode round p50 1.0008–1.0082×, warm
  turn-2 5/5 prefix hits, `errored=0`, 0 new VRAM.  That stage missed its
  pre-registered promotion bar (each of 4K/64K/128K cold TTFT ≤ −10 %) at
  64K/128K and was promoted on an explicit operator override.
- Post-deploy 64K cold probe on the deployed default (`SONIVA_AR_RING=1`):
  **20.568 s** TTFT, `prefill_ms` 20,354.7 → **3,153 tok/s**.
- Cumulative stages below the 5-stage section: v0.5.2 1.926 / 29.334 / 62.999 s
  (SNV_CMAX 512 chunk, `c5571a07…`), BF16 AllReduce 1.572 / 23.322 / 51.152 s
  (`7dc63e5a…`).

## Cold prefill — 5-stage sprint (`soniva-infer` v0.5.1, 2026-12-31)

Five prefill device-kernel changes in the `soniva-infer` runtime (library build
`880c5dd9af871199e81fca10d464f14b`, guarded build PASS, 272 tests, decode kernels
untouched) cut cold prefill TTFT on the reference 4× Radeon AI PRO R9700 node
(TP4, this checkpoint) with decode flat and accuracy unchanged:

| workload | before (v0.4.2) | after (v0.5.1) | Δ |
| --- | ---: | ---: | ---: |
| 4K cold TTFT | 3.238 s | **2.129 s** | **−34.2 %** |
| 64K cold TTFT | 53.692 s | **32.606 s** | **−39.3 %** |
| 128K cold TTFT | 119.475 s | **69.607 s** | **−41.7 %** |
| decode round p50 | — | flat | +0.09 % (matched-prompt pooled) |
| GSM8K (`exact_match,flexible-extract`, n=400) | — | **0.905** | PASS (baseline 0.910, tol 0.025) |

Changes: GDN register-resident chunk prefill (`SONIVA_GDN_REG`), dense GEMM NT=64
retile + fused/coalesced epilogue (`SONIVA_GEMM_OPT`), MoE down kernel v2
(`snv_down_wmma_part` + `snv_moe_down_red`, `SONIVA_MOE_DOWN_OPT`, C ≥ 32),
flash-attention split-KV (`snv_attn_flash_split_c` + `snv_attn_flash_combine_c`,
`SONIVA_FLASH_OPT`) and the flash P×V rewrite (`snv_attn_flash_pv_c`,
`SONIVA_FLASH_PV_OPT`; 1.47× / 1.74× / 1.67× standalone at 32K / 64K / 128K, bit-exact
vs the split kernel, P×V 36.9 → 70.2 TFLOPS). All five default on; each has a `=0`
escape hatch. All five are prefill-path only — decode kernels are untouched.

## Serving

These are the weights for the Soniva Labs `engine_fp8s` TP4/EP decode engine
(4× Radeon AI PRO R9700, `gfx1201`, ROCm 7.2.4, HIP Graphs). The tensor names follow
that engine's loader: dense rows are sharded per rank at load time, so the files hold
the full, unsharded model.

Serve these weights with the open-source **`soniva-infer`** runtime (Apache-2.0):
**https://github.com/sonivalabs/soniva-infer**

```bash
# Docker — ROCm 7.2.4 base; builds libsoniva_infer.so for gfx1201 at image-build time
docker build -t soniva-infer:0.6.0 .
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=16g -p 8000:8000 \
  -v /path/to/Qwen3.8-Flash-Next-FP8-W4G32-RDNA4:/models \
  soniva-infer:0.6.0

# or from source
cd engine && python3 make_libsoniva.py \
  && hipcc -O3 -std=c++17 --offload-arch=gfx1201 -fPIC -shared -I. \
            libsoniva.hip -o ../libsoniva_infer.so
python3 -m venv venv && venv/bin/pip install -e .
venv/bin/soniva-infer serve \
  --model-dir /path/to/Qwen3.8-Flash-Next-FP8-W4G32-RDNA4 \
  --lib ./libsoniva_infer.so --host 0.0.0.0 --port 8000 --max-ctx 65536
```

The server exposes an OpenAI-compatible API over SSE (`/v1/chat/completions`,
`/v1/completions`). Greedy decode runs the engine's MTP speculative loop under HIP graphs,
reaching ~190–207 tok/s at 128 tokens on 4× R9700 (see the runtime README for the full
benchmark table).

## License

Follows the upstream model license (`LICENSE` in this directory). This directory is a
quantization of that model, not a new base model.
