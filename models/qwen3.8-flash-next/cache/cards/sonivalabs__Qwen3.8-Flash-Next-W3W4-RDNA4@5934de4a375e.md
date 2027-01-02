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

These weights target the Soniva Labs `engine_fp8s` RDNA4 engine (`soniva-infer`), in the
`w3w4-tp2` engine branch. Tensor names follow the baseline export so the loader is unchanged;
dense rows are sharded per rank at load time, files hold the full unsharded model.

### Engine notes (2027-01-01) — `soniva-infer` v0.6.0: `SNV_CMAX=512` + `snv_gemm_t_2h`, BF16 AllReduce, BF16 ring RS+AG

The `w3w4-tp2` engine branch now carries the v0.6.0 stack: the **`SNV_CMAX=512`**
chunked prefill (two-half dense GEMM `snv_gemm_t_2h`, runtime cap
`SONIVA_PREFILL_CMAX`, GDN chunk arrays 512), the **BF16 AllReduce**
(`SONIVA_AR_BF16=1`, default) and the **BF16 ring RS+AG** (`SONIVA_AR_RING=1`,
default when `TP == 4 && chunk_C > 1`; the TP2 arm stays on the direct
all-to-all bf16 path).  Guarded staging builds PASS on the reference 4× RDNA4
node (verify 0 unknown, 177/177 barrier pairs, 54 custom kernels; dry run 58/0;
34 `soniva_*` exports = 32 + `soniva_advance` + `soniva_last_logits_all`; ring
kernels 36 SGPR / 29 VGPR and 33 / 9, 0 scratch, 0 spills; **339/339** unit
tests each):

| arm | library md5 | verify | dry run |
| --- | --- | --- | --- |
| W3W4 TP4 | **`bde6a98c1a45995d7941f62d527fae12`** | 97,381 instr / 150 functions, 0 unknown, 177/177 barriers | 58/0 |
| W3W4 TP2 | **`0c93dbc8c6063d5df452996eec89dc58`** | 94,772 instr / 150 functions, 0 unknown, 177/177 barriers | 58/0 |

Live bench on the same node (`bench_shared.py`, thinking off, max_tokens 128;
medians, **n=3** per cell, warm cell first; TP4 at ctx 262,144 / 6.5 GiB pool /
`--max-sessions 32`, TP2 at ctx 98,304 / 1.0 GiB pool / `--max-sessions 1`):

| cell | v0.5.1 TP4 | **v0.6.0 TP4** | Δ | v0.5.1 TP2 | **v0.6.0 TP2** | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K greedy TTFT | 2.173 s | **1.530 s** | −29.6 % | 2.103 s | **1.779 s** | −15.4 % |
| 64K cold TTFT | 33.104 s | **22.138 s** | −33.1 % | 39.041 s | **30.074 s** | −23.0 % |
| 128K cold TTFT | 70.842 s | **49.398 s** | −30.3 % | — (96K max) | — | — |
| 96K cell (94.0K prompt tokens) | — | — | — | 63.444 s | **47.388 s** | −25.3 % |
| warm turn-2 TTFT (prefix hit) | 0.310 s | **0.296 s** (3/3) | −4.5 % | 0.313 s | **0.312 s** (3/3) | −0.3 % |
| decode round p50 (4K / 64K / long) | — | 16.92 / 20.69 / 25.30 ms | — | — | 21.40 / 27.46 / 30.60 ms | — |

- Server-side `prefill_ms` p50 tracks TTFT: TP4 1,292.5 / 21,676.6 / 48,701.0 ms
  at 4K / 64K / 128K; TP2 1,558.7 / 29,648.2 / 46,860.7 ms at 4K / 64K / 96K.
- Prefill tok/s: TP4 **3,143 / 2,963 / 2,635**; TP2 **2,605 / 2,165 / 2,007**
  (4K / 64K / 128K-or-96K cell).
- Warm turn-2: TP4 3/3 hits (cached 4,186–4,199 tokens of 4,334–4,350); TP2 3/3
  hits (cached 4,181–4,204 of 4,329–4,355).
- TP2 `--max-sessions 32` is not feasible on this checkpoint: the resident set
  leaves 0.28 GiB VRAM free per card, so a second concurrent session fails its
  KV allocation (`soniva_session_bind rc=-5`, `kv alloc failed`); the arm runs
  `--max-sessions 1` at 96K, as in the v0.5.1 window.

### Engine notes (v0.5.1, 2026-12-31) — 5-stage cold-prefill kernels, live TP4 / TP2 numbers

The `soniva-infer` engine branch for this checkpoint (`w3w4-tp2`) carries the same five
cold-prefill kernels as the FP8-W4G32 engine — GDN register-resident chunk prefill, dense
GEMM NT=64 retile + fused/coalesced epilogue, MoE down kernel v2 with the adapted **W3G32**
twin `snv_down_wmma_part_w3` (reduced by the shared `snv_moe_down_red`,
`SONIVA_MOE_DOWN_OPT`), flash-attention split-KV, and the flash P×V rewrite
`snv_attn_flash_pv_c` (`SONIVA_FLASH_PV_OPT`; 1.47× / 1.74× / 1.67× standalone at
32K / 64K / 128K, bit-exact vs the split kernel) — all default on.

Guarded staging builds PASS on the reference 4× RDNA4 node: TP4
`192deb4f8a6143e450982c53041125b0` (verify 144 functions / 90,657 instructions, 0
unknown, 146/146 barrier pairs, 48/48 custom kernels, 0 violations, dry-run 50/0), TP2
`3d1de1cb872011546a9573f0230c2700` (88,466 instructions, otherwise identical gates);
402 dynsyms / 31 `soniva_*` exports; 276/276 unit tests; the W3G32 down kernel matches a
double-precision host reference (C=32, 320 pairs, 4 experts incl. partial M-tiles, `lk`
1..10: cos 1.000000000000, rel_l2 1.4e-7).

Live bench on the same node (`bench_shared.py`, thinking off, max_tokens 128; medians —
n=3 for 4K/warm, n=1 for the long cells, TP2 96K cell n=3; TP2 at ctx 98,304 with
`max_sessions=1`, `kv_pool_gb=1.0`; TP4 at ctx 262,144 with a 6.5 GiB pool):

| cell | pre-sprint TP4 | **5-stage TP4** | Δ | pre-sprint TP2 | **5-stage TP2** | Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K greedy TTFT | 3.25 s | **2.173 s** | **−33.1 %** | 3.65 s | **2.103 s** | **−42.4 %** |
| 64K cold TTFT | 53.90 s | **33.104 s** | **−38.6 %** | 64.48 s | **39.041 s** | **−39.5 %** |
| 128K cold TTFT | 120.57 s | **70.842 s** | **−41.2 %** | — (96K max) | — | — |
| 96K cell (94.0K prompt tokens) | — | — | — | — | **63.444 s** | new cell |
| warm turn-2 TTFT (prefix hit) | 0.355 s | **0.310 s** | −12.7 % | 0.379 s | **0.313 s** | −17.4 % |
| decode round p50, 4K / 64K / 128K | — | 16.92 / 20.66 / 25.23 ms | — | — | 21.39 / 27.46 / 30.56 ms | — |
| decode tok/s p50, 4K / 64K / 128K | 149.4 / 133.7 / 95.4 | 150.9 / 114.4 / 103.7 | — | 121.0 / 102.3 / — | 117.3 / 100.0 / 84.4 | — |

- Server-side `prefill_ms` p50 tracks TTFT: TP4 1,939 / 32,676 / 70,164 ms at 4K / 64K /
  128K; TP2 1,881 / 38,832 / 62,918 ms (4K / 64K / 96K cell).
- Decode tok/s is content-driven (drafter accept length — prompt text differs per run), so
  compare the round p50 row across windows rather than tok/s.
- Warm turn-2, TP4: 6/8 prefix hits over two arms — hits reused 4,178–4,208 tokens
  (`cache_hit_tokens`), ttft 0.309–0.311 s, `prefill_ms` 91–92; 2 requests missed with
  `cache_hit_tokens = 0` (full 2.3 s re-prefill), the same session-cache artifact class
  observed on the pre-sprint engine, not a kernel property. TP2: 3/3 hits, cached
  4,188–4,191 tokens, ttft 0.283–0.315 s.
- Idle VRAM after load, measured in this run: TP4 20.04 GiB/card used (11.82 GiB free);
  TP2 31.47 GiB/card used at 96K (0.39 GiB free) — unchanged from the pre-sprint builds.
- The throughput and VRAM table above was measured on the pre-sprint engine builds
  (TP2 `6f6e0e69…`, TP4 `7d7a228c…`); its prefill TTFT column is superseded by the
  table here.

## License

Follows the upstream model licence (`LICENSE` in this directory). This directory is a quantization of
that model, not a new base model.
