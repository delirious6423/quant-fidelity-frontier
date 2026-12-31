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
  - int3
  - int4
  - quantized
  - rdna4
  - gfx1201
  - rocm
  - amd
  - sonivalabs
---

# Qwen3.8-Flash-Next-W3W4-RDNA4

**Soniva Labs** quantized build of `Qwen/Qwen3.8-Flash-Next` tuned for **AMD RDNA4 (gfx1201)**
inference with our `soniva-infer` engine (ROCm 7.2.4, HIP graphs, MTP spec decode, chunked
prefill + sessions). Every quantized tensor was produced by us from the official BF16 upstream
checkpoint; no third-party quantized tensor or metadata was reused.

| | |
| --- | --- |
| base model | `Qwen/Qwen3.8-Flash-Next` |
| base revision | `812d96e10a0dd82b69d749e68693698cf6c36daa` (BF16) |
| architecture | `Qwen4ExpForConditionalGeneration` (`qwen4_exp`): 48 layers = 36 Gated DeltaNet + 12 full-attention (interval 4); hidden 2560, HC 4×2560 (low-rank 320); 24 Q / 2 KV heads × 256, QSA indexer; 512 routed experts top-10 (intermediate 640) + shared expert; 3-gram PLE on layer 2 |
| parameters | 123.96 B total, ~5.52 B active/token (text backbone) |
| release candidate | 106 GB, 134 shards, 152,517 tensors (pure W3W4 export) |
| context served | **TP2: 98,304 tokens (96K)**; **TP4: 262,144 tokens (native 256K+)** |
| license | follows the upstream model licence (`LICENSE` in this directory) |

## Precision map

| component | precision | layout / detail |
| --- | --- | --- |
| target MoE routed experts (48 layers × 512 × gate/up/down) | **W3G32** | 3-bit, group-32, bf16 scale per 32, zero point 4, MSE-clipping grid; `weight_packed` I32 `[N, 3*K/32]`, `weight_scale` BF16 `[N, K/32]` |
| MTP drafter routed experts (1 layer × 512) | **W4G32** | int4 group-32, zero point 8, `weight_packed` I32 `[N, K/8]`, `weight_scale` BF16 `[N, K/32]` |
| dense attention / GDN / hyper-connection projections | **FP8 E4M3** | one fp32 row scale (`absmax/448`), stored as `<name>_scale` F32 `[N]` |
| router, shared expert, embed, lm_head, PLE projections, norms, conv, visual, MTP dense | BF16 copied through | engine quantises the tensors it loads to FP8 at load time, exactly as the FP8-W4G32 baseline |
| PLE 3-gram embedding (51.20 GB) | **FP8 n-gram** | F8_E4M3 with one global scale (`ngram_embedding.weight_scale = 0.00019945416715927422`), pinned in host RAM |

W3G32 packing: for group `u` (32 K-elements), word `3u+0` holds low 2 bits of elements 0..15,
`3u+1` holds low 2 bits of elements 16..31, and `3u+2` holds the high bits of all 32 elements;
nibble/bit fields decode as `(code - zero_point_4) * bf16_scale`. The engine's W3G32 and W4G32
kernels are identical except for this packing and the zero point; no dense/attention kernel changes.

## Quality Proof (vs the FP8-W4G32 control `Qwen3.8-Flash-Next-FP8-W4G32-RDNA4`)

Same prompts, tokenizer, seeds, and thinking mode (`enable_thinking=false`, T=0), measured on
a single node with 4× AMD Radeon AI PRO R9700 32 GB (gfx1201).

### Perplexity / logit gate

| metric | value | note |
| --- | ---: | --- |
| ΔPPL (16 × 1024-token windows) | **+0.0614** | TP2 W3W4 2.839096 vs control 2.777652; TP4 reference +0.0504 |
| Top-1 agreement (2048 positions) | **97.17%** | same as TP4 reference 97.17% |
| Median KLD | **0.00130** | TP4 reference 0.00111 |
| Raw Mean KLD | **0.06076** | single-run; see noise floor below |
| Control-vs-control noise floor | **0.0197** | two runs of the identical control model/library differ by 0.01968 mean KLD (all-W4 overlay vs control: 0.02311); single-run mean KLD differences below ~0.02 are engine run-to-run noise |

### Downstream eval slices (TP2 pure W3W4, 96K ctx; same local task configs and seed 1234)

| task | slice | FP8-W4G32 control | W3W4 TP2 | Δ |
| --- | --- | ---: | ---: | ---: |
| GSM8K (flexible-extract) | 200 | 0.9250 ± 0.0187 | **0.9350 ± 0.0175** | +1.0 pp |
| MMLU-Pro (7 subjects) | 7 × 30 = 210 | 0.6857 | **0.6429** (per-subtask stderr ~0.07–0.09) | −4.3 pp (~1.3σ) |
| HumanEval (pass@1) | 150 | 0.9467 ± 0.0184 | **0.9267 ± 0.0214** | −2.0 pp (~0.7σ) |

All gaps are within binomial sampling noise at these slice sizes; no statistically significant
reasoning or coding degradation was detected. Sample `prompt_hash`/`doc_hash` were verified identical
between control and W3W4 runs.

### NIAH (passphrase retrieval, needle depth 0.5 / 0.95, 64 greedy tokens)

| arm | context | 0.5 depth | 0.95 depth |
| --- | ---: | --- | --- |
| W3W4 TP2 (96K) | 65,536 | found | found |
| W3W4 TP2 (96K) | 81,920 | found | found |
| W3W4 TP4 (262K) | 131,072 | found | found |
| W3W4 TP4 (262K) | 204,800 | found | found |
| FP8-W4G32 TP4 control | 131,072 / 204,800 | found / found | found / flaky-then-found (64-token retry) |

## Throughput & VRAM (`bench_shared.py`, thinking off, max_tokens 128; medians, n=3 for 4K/warm, n=1 long)

| cell | FP8-W4G32 TP4 | **W3W4 TP2 (96K)** | **W3W4 TP4 (262K)** |
| --- | ---: | ---: | ---: |
| 4K greedy TTFT / decode | 3.27 s / 137.7 tok/s | 3.65 s / 121.0 tok/s | 3.25 s / 149.4 tok/s |
| 4K sampled chat / code | 3.27 s / 143.8 · 3.41 s / 134.9 tok/s | 3.67 s / 108.9 · 3.75 s / 120.0 tok/s | 3.26 s / 148.7 · 3.23 s / 123.0 tok/s |
| 64K cold TTFT / decode | 53.78 s / 130.3 tok/s | 64.48 s / 102.3 tok/s | 53.90 s / 133.7 tok/s |
| 128K cold TTFT / decode | 119.41 s / 106.0 tok/s | — (96K max) | 120.57 s / 95.4 tok/s |
| warm turn-2 TTFT (prefix hit) | 0.359 s (96.6%) | 0.379 s (96.6%) | 0.355 s (96.6%) |
| weights+scaffold + KV idle VRAM / card | 23.49 GiB (25.22 GB) | **31.44 GiB** (free 0.42 GiB) | **20.02 GiB** (free 11.84 GiB) |
| peak VRAM / card (sysfs) | 27.15 GiB (bench sweep) | **31.45 GiB** | **24.69 GiB** (200K NIAH) |
| host RSS / FP8 PLE pinned | — / 51.20 GB | 50.58 GB / 51.20 GB | 50.87 GB / 51.20 GB |
| KV-pool headroom vs control | — | — | **+3.72 GB/card (+3.47 GiB/card)** |

- TP2 runs with `max_sessions=1`, `kv_pool_gb=1.0` (tight 96K VRAM headroom) and serves one 96K session.
- TP4 saves 3.47 GiB/card idle VRAM vs FP8-W4G32 (W3 expert size) which can be used as extra KV pool;
  peak during 200K NIAH (24.69 GiB/card) is below the FP8-W4G32 bench peak (27.15 GiB/card).
- Greedy parity: TP2 vs TP4 on the same checkpoint agree on 4/5 prompts over 32 tokens (prose 25/32);
  TP4 vs FP8-W4G32 control share exact code tokens (32/32) and partial chat/prose prefixes, as
  expected for a different expert quantization.

## Serving

These weights target the Soniva Labs `engine_fp8s` RDNA4 engine (`soniva-infer`), loaded with the fixed
RoPE TP2 (`6f6e0e69b7cefc406f730911c29c2c7f`) and TP4 (`7d7a228c1bf5e13ea2d63f03a4da8463`) libraries.
Tensor names follow the baseline export so the loader is unchanged; dense rows are sharded per rank
at load time, files hold the full unsharded model.

### Engine notes (2026-12-30) — 4-stage cold-prefill kernels ported

The `soniva-infer` engine branch for this checkpoint (`w3w4-tp2`) now carries the same
four-stage cold-prefill kernels as the FP8-W4G32 engine — GDN register-resident
chunk prefill, dense GEMM NT=64 retile + fused/coalesced epilogue, flash-attention
split-KV — plus an adapted MoE down v2 partial-epilogue kernel for **W3G32 experts**
(`snv_down_wmma_part_w3` + the shared `snv_moe_down_red`, `SONIVA_MOE_DOWN_OPT`).
Guarded staging builds PASS on the reference 4× RDNA4 node: TP4
`042f9853cdf363f2bd2e07681631dfc8` (verify 88,128 instr / 0 unknown / 143-143
barriers / 47-47 custom kernels, dry-run 49/0), TP2
`80baa9b61d938bafb90d4567779f9145` (85,937 instr / 0 / 143-143 / 47-47, dry-run
49/0); 263/263 unit tests; the new W3G32 down kernel matches a double-precision host
reference (C=32, 320 pairs, 4 experts incl. partial M-tiles, `lk` 1..10: cos
1.000000000000, rel_l2 1.4e-7). **Live throughput for this checkpoint has not been
re-benchmarked with the new kernels** — every throughput figure above was measured
on the pre-sprint engine build (TP2 `6f6e0e69…`, TP4 `7d7a228c…`).

## License

Follows the upstream model licence (`LICENSE` in this directory). This directory is a quantization of
that model, not a new base model.
