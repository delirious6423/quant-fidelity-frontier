---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - Qwen/Qwen3.8-Flash-Next-FP8
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: image-text-to-text
inference: false
tags:
  - qwen
  - gguf
  - amd
  - rocm
  - gfx1151
  - strix-halo
  - iu4
  - mtp
  - long-context
  - vision
---

# Qwen3.8 Flash CIRU Strix IU4 — v7.0.2

Compact weights and a native CIRU runtime for AMD Strix Halo. **The original
v4.4.1 GGUF remains in this repository** at its existing filename. v5.0 is
an additional, versioned GGUF. Both use the same multi-token prediction
(MTP) draft model and the required SSD-paged embedding files under
`ple/`.
This package is for Flash. Orca uses a separate model package and its own
matching draft; do not interchange their model or draft files.

> [!IMPORTANT]
> This is a custom-runtime model with text and image input. Stock llama.cpp and hosted
> inference do not support its compact expert format or required SSD-paged
> embedding table.
> Build the included matching [CIRU runtime](INSTALL.md)
> and keep all three `ple/` files on fast local storage.

## Runtime v7.0.3

> [!IMPORTANT]
> **Recommended upgrade (critical speculative-decoding correctness fix):** `v7.0.3` fixes a recurrent-state (`n_rs_seq`) rollback bug in `v7.0.1`–`v7.0.2` where `ngram-simple,draft-mtp` (`PLD_SIZE_M=7`) exceeded `n_rs_seq=4`, causing partial draft rejections to roll back GDN recurrent layers to stale snapshot slots and duplicate/stutter lines during thinking-on code generation.
> - **Fixes:** `common/common.h` (`need_n_rs_seq()` now accounts for `ngram-simple` / `ngram-map` draft lengths up to 16, allocating `n_rs_seq=7` for `PLD_SIZE_M=7`) and `tools/server/server-context.cpp` (triggers checkpoint fallback whenever `spec_draft.size() > n_rs_seq`, matching `delta-net-base.cpp`).
> - **Verified quality (with full `ENABLE_PLD=1` `ngram-simple,draft-mtp` active):** Restores thinking-on coding/math/tool-calling accuracy from `17/30` (`1/12` code) on `v7.0.2` to **`28/30 (93.3%)`** (`10/12` code, `10/10` math, `8/8` tool) — matching the Apple M5 Ultra `W8+BF16` reference oracle (`28/30`) — while retaining full `v7.0.2` ~2,000 tok/s prefill, Vision (`6,383` tok PASS), and C4 384K 4-slot concurrent serving (IU4 `24.7 tok/s` agg, Orca `20.1 tok/s` agg).
> - **No weight re-download needed:** Rebuild the runtime into `runtime-v7.0.3`; existing GGUF, MTP draft, `ple/`, and `vision/` files are unchanged.

### Previous: Runtime v7.0.2

> [!IMPORTANT]
> **Recommended upgrade:** `v7.0.2` delivers a **+27.4% prefill speedup** (`pp4096 = 1,996 tok/s`, `pp8192 = 1,914 tok/s`, live-served MTP PP `1,612-1,686 tok/s`) on AMD Strix Halo (`gfx1151`, ROCm 10.2.0) with **zero perplexity degradation (`1.3321`)** while keeping full `tg128`, MTP4+PLD4 speculative decoding, Vision, and C4 384K unified concurrency. **Rebuild the runtime into `runtime-v7.0.3`; existing model GGUF, MTP draft, `ple/`, and `vision/` files are unchanged so no weight re-download is needed.**

### What changed in v7.0.2

- **Per-channel weight x per-token activation `W8A8` INT8 WMMA dense prefill (`CIRU_W8A8_PC=5`, `mmb_tq8pc_w8a8_db_kernel`):** Double-buffered, XOR-swizzled RDNA 3.5 `v_wmma_i32_16x16x16_iu8` dense prefill across all `Q5_K` and `Q5_1` dense layers (including `ffn_down_shexp`), backed by zero-spill specialized activation quantizers (`k2560`, `k6144`, `k640`, `spill=0`, `priv=0`), sustaining `52+ TOPS` while preserving bit-exact `1.3321` perplexity.
- **Double-buffered F16 WMMA MoE router prefill (`CIRU_ROUTER_F16_PREFILL=1`, `mmb_f16_router_kernel`):** Reuses the existing `F16` router shadow and `hc_gate_mix` F16 activation cache to cut the 47 router matmuls nearly in half (`46.6 ms -> 24.3 ms`) with zero extra VRAM and `0.0000` perplexity change.
- **2-ring parallel Linux `io_uring` PLE sidecar pager (`CIRU_PLE_URING=1`, `qwen4exp-ple-pager.cpp`):** Dual `QD=256` `IORING_OP_READ` rings + generation-stamped flat miss map + flat open-addressing cache table + dual SPSC non-blocking background cache inserter cut cold `pp4096` PLE gather from `329 ms` down to `~62 ms` (`~1.18M IOPS` on NVMe) while retaining **99.96% cache hit rate (`~25 ms`)** on repeated/multi-turn prompts.
- **GDN prefill convolution fix (`gdn-conv.cu`):** Accepts `GGML_OP_CPY` views in `gdn_conv_check`, restoring fused GDN prefill convolution across all 36 GDN layers (`+150 tok/s`).
- **Vectorized HC combine/norm & 8-way MoE reduction (`hc_combine_norm_f32_v320`, `moe_weighted_reduction_bf16_v8_merge`) + `UBATCH_SIZE=4096`:** Single-block-per-token 16-byte `uint4` vectorized reduction and optimal 4K microbatching for async PLE overlap.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo` & `ciru`, NixOS, ROCm/TheRock 10.2.0 + CIRU PM4 HIP runtime, full production env):

| Benchmark (Qwen3.8 Flash CIRU Strix IU4) | v7.0.1 | **v7.0.2** | Delta |
| --- | ---: | ---: | ---: |
| `llama-perplexity` (`2x4096` tokens, `-fa on`) | 1.3321 +/- 0.02567 | **1.3321 +/- 0.02566** | **0.0000 (Exact)** |
| `llama-bench` `pp4096` (`-ngl 99 -fa on -lm none -t 8 -b 16384 -ub 4096`, `sozo`) | 1,566.75 tok/s | **1,995.97 +/- 11.26 tok/s** | **+27.4%** |
| `llama-bench` `pp8192` (`ub=4096`, `sozo`) | 1,595.85 tok/s | **1,914.30 +/- 6.00 tok/s** | **+20.0%** |
| `llama-bench` `tg128` (`sozo`) | 34.12 +/- 0.21 tok/s | **33.80 +/- 0.22 tok/s** | -0.9% |
| `llama-bench` `pp5` / `pp8` (`sozo`) | 92.86 / 114.6 tok/s | **92.80 / 117.10 tok/s** | +2.2% `pp8` |

#### Served speculative decoding (`v7.0.2`, 256K F16 KV, C1, `UBATCH_SIZE=4096`, `MTP_DEPTH=4`, `PLD4 cd=8`, `--backend-sampling`, `sozo`)

| Prompt (IU4, `sozo`) | Prompt tokens | v7.0.1 Spec PP (`tok/s`) | **v7.0.2 Spec PP (`tok/s`)** | **v7.0.2 Spec TG (`tok/s`)** |
| --- | ---: | ---: | ---: | ---: |
| Python LRU cache (`code_256`) | 46 | — | — | **48.05** |
| Technical prose (`prose_256`) | 54 | — | — | **42.48** |
| 6K-context code (`ctx4k_code`) | 5,934 | 1,485.1 | **1,628.2** (+9.6%) | **67.32** |
| 4.6K code edit (`code_edit_4k`) | 4,660 | 1,535.0 | **1,611.5** (+5.0%) | **66.39** |
| 12K cold prompt (`pp8k_cold`) | 12,121 | 1,459.2 | **1,686.1** (+15.6%) | **54.49** |
| Structured counting (`p4k_counting`) | 4,746 | 1,531.1 | **1,616.1** (+5.6%) | **77.91** |

- **Long-prompt Vision (`ENABLE_VISION=1`, 6,383 prompt tokens, `sozo`):** Passed cleanly.
- **C4 384K Unified Concurrency (`PARALLEL_SLOTS=4`, 393,216 shared / 262,144 per slot, `sozo`):** Passed (4/4 HTTP 200, 211 completion tokens in 7.92s, **`26.6 tok/s` aggregate**).

## Runtime v7.0.1

> [!IMPORTANT]
> **Recommended upgrade from v7.0.0:** Runtime `v7.0.1` supersedes `v7.0.0` with major single-token decode, MTP draft replay, TTFT, and quantization-quality improvements on AMD Strix Halo (`gfx1151`, ROCm 10.2.0). **Rebuild the runtime into a new `runtime-v7.0.1` directory; model weights (`v5.0` GGUF), MTP draft, `ple/` files, and vision projector are unchanged.**

### What changed in v7.0.1

- **Dedicated 1-token MTP draft scheduler + incremental QSA cache commit (`src/llama-context.cpp`, `src/models/qwen4exp.cpp`):** Isolates the 1-layer MTP draft model onto a dedicated `sched_1tok` with incremental QSA cache updates during decode catch-up (`CIRU_MTP_KV_ONLY=1`), achieving **100% HIP graph replay (`graph=1 upd=0`)** across all draft steps (`-6.5 ms/round`).
- **Fused HyperConnection decode (`CIRU_HC_DECODE_FUSE=1`):** Fuses `w_down [10240x320, Q8_0] + w_inject [10240x4, Q8_0] + SCALE(0.25) + SiLU` into a single 324-block launch for `T=1..8`, eliminating 285 tiny kernel launches per forward pass (`pp5: 86.02 -> 92.86 tok/s`, `pp8: 108.55 -> 115.92 tok/s`, `tg128: 33.75 -> 34.12 tok/s`).
- **Optimized `T=1` C1 decode (`CIRU_C1_DECODE_OPT=1`) & fused GDN decode (`CIRU_GDN_DECODE_FUSE=1`):** Zero-scratch fused Gate+Up+SwiGLU + 100%-lane `8x5` Down kernel for `T=1` and contiguous-free fused GDN decode across all 36 GDN layers (`T=1..8`).
- **Fused QSA gate epilogue (`CIRU_QSA_GATE_FUSE=1`), `F32 -> F16` MoE router shadow (`CIRU_ROUTER_F16_SHADOW=1`), per-graph Q8_1 input cache (`CIRU_Q8_1_CACHE=1`), & async PLE ring prefetch (`LLAMA_PLE_ASYNC=1`):** Eliminates standalone gate sigmoid/mul passes, cuts router bandwidth in half, and overlaps SSD PLE reads across microbatches.
- **Zero-reallocation `--backend-sampling` (`sched_reserved_with_sampler`):** Fixes a `350-450 ms` per-request TTFT penalty when `--backend-sampling` is enabled.
- **Fast 1-pass bucket MTP shortlist + cooldown-gated dual speculation (`ngram-simple,draft-mtp`):** Replaces the `1.48 ms/round` top-32K shortlist selection with a `~0.18 ms/round` 4096-bin L1 histogram (retaining `CIRU_MTP_SHORTLIST=32768`) and enables prompt-lookup n-gram drafting with per-sequence miss cooldown (`CIRU_PLD_COOLDOWN=8`) by default.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo`, NixOS, ROCm/TheRock 10.2.0 + CIRU PM4 HIP runtime, full production env):

| Benchmark (Flash IU4 v5.0 weights) | v7.0.0 | **v7.0.1** | Delta |
| --- | ---: | ---: | ---: |
| `llama-perplexity` (`2x4096` tokens, `-fa on`) | 1.3365 (prod env) | **1.3321 +/- 0.02567** | **Improved (-0.0044)** |
| `llama-bench` `tg128` (`-ngl 99 -fa on -lm none -t 8 -ub 4096`) | 31.87 +/- 0.06 tok/s | **34.12 +/- 0.21 tok/s** | **+7.1%** |
| `llama-bench` `pp5` (MTP4 verify batch) | — | **92.86 tok/s** | — |
| `llama-bench` `pp8` | — | **113.28-115.92 tok/s** | — |
| `llama-bench` `pp4096` (`ub=4096`) | — | **1,566.75 tok/s** | — |
| `llama-bench` `pp8192` (`ub=4096`, cold unique PLE / warm) | 1,588.60 tok/s | **1,761.92 / 1,595.85 tok/s** | **+10.9% cold** |

#### Served speculative decoding (`v7.0.1`, 256K F16 KV, C1, `UBATCH_SIZE=8192`, `MTP_DEPTH=4`, `PLD4 cd=8`, `--backend-sampling`)

| Prompt (Flash IU4 v5.0, `sozo`) | Prompt tokens | Serial PP / TG (`tok/s`) | **v7.0.1 Spec PP (`tok/s`)** | **v7.0.1 Spec TG (`tok/s`)** |
| --- | ---: | ---: | ---: | ---: |
| Python LRU cache (`code_256`) | short | — / 34.20 | — | **45.17** |
| Technical prose (`prose_256`) | short | — / 33.99 | — | **45.96** |
| 6K-context code (`ctx4k_code`) | 5,934 | 1,634.6 / 33.27 | **1,485.1** | **60.17** |
| 4.6K code edit (`code_edit_4k`) | 4,660 | 1,595.2 / 34.23 | **1,535.0** | **66.33** |
| 12K cold prompt (`pp8k_cold`) | 12,121 | 1,617.5 / 31.82 | **1,459.2** | **45.46** |
| Structured counting (`p4k_counting`) | 4,746 | 1,607.0 / 33.27 | **1,531.1** | **78.26** (`81.42` at MTP5) |

- **Long-prompt Vision (`ENABLE_VISION=1`, 6,383 prompt tokens, `sozo`):** Passed cleanly.
- **C4 384K Unified Concurrency (`PARALLEL_SLOTS=4`, 393,216 shared / 262,144 per slot, `sozo`):** Passed (4/4 HTTP 200, 239 completion tokens in 11.19s, `21.4 tok/s` aggregate).

## Runtime v7.0.0

v7.0.0 upgrades the unified CIRU runtime to **ROCm/TheRock 10.2.0 (`amdclang++` / Clang 24)** and adds major RDNA 3.5 (`gfx1151`) prefill and decode optimizations while maintaining or improving quantization quality. **Rebuild the runtime to apply it; model weights (`v5.0` GGUF), MTP draft, `ple/` files, and vision projector are unchanged.** One slot remains the default.

### What changed in v7.0.0

- **Tile-16 + `FAST_DQ` C1 F16-WMMA routed experts (`c1-f16-prefill.cuh`):** In-place tile-16 weight repacking (`perm_nibble`) and zero-copy F16 GLU->Down WMMA (`BN=128`) for the compact `C1` MoE experts.
- **`Q5_K` -> `TQ8` dense weight shadow (`mmb_tq8_dense_kernel`):** Compact `2.77 GiB` tiled INT8 shadow for dense `Q5_K` layers paired with direct F16 activation slots from `hc_gate_mix` and the GDN output-norm epilogue.
- **Zero-VRAM `W8A8` INT8 WMMA HyperConnection down/inject (`mmb_hcd_w8a8_kernel`) + fused `xnq8`:** Native RDNA 3.5 INT8 WMMA directly on `Q8_0` HC weights with half-warp register quantization fused into `hc_combine_norm_f32_b256`, saving shadow VRAM and eliminating the standalone activation quantization pass on FFN HC blocks.
- **Gated DeltaNet v2 (`gdn_prep2` / `gdn_scan2`) + fused GDN decode (`CIRU_GDN_DECODE_FUSE=1`):** Faster chunked prefill with direct F16 output-norm write-out for `ssm_out` and fused decode chain across all 36 GDN layers.
- **QSA, routing & MTP speedups:** `O(ns)` rank compaction in `qsa3_rows_kernel`, `<4,3>` grouped `qsa3_attn_kernel` (`CIRU_QSA_QUERY_GROUP=0`), unlocked `mm_ids_bounded` for wide batches (`>= 128`), RDNA3 `mmvq` batch threshold bumped `4 -> 8`, and optional contiguous static MTP shortlist (`CIRU_MTP_CONTIG_SHORTLIST=0` by default to keep dynamic top-32K shortlist acceptance).
- **Shadow lifetime & full `v6.0.0` feature preservation:** Weight shadows are scoped to their resident model buffer lifetime (avoiding rebuilds during draft-model initialization), while retaining long-prompt vision, C4 384K unified multi-slot serving, and optional disk prompt cache.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo`, NixOS, ROCm 10.2.0 build + CIRU PM4 HIP runtime, `-ngl 999 -fa 1 -lm none`):

| Benchmark (Flash IU4 v5.0 weights) | v6.0.0 | v7.0.0 | Delta |
| --- | ---: | ---: | ---: |
| `llama-bench` `pp4096` (`b=4096, ub=4096`) | 1,272.39 tok/s | **1,698.18 +/- 28.23 tok/s** | **+33.5%** |
| `llama-bench` `pp4096` (`b=8192, ub=4096`) | — | **1,667.39 +/- 24.26 tok/s** | **+31.0%** vs v6.0.0 |
| `llama-bench` `pp8192` (`b=8192, ub=4096`) | — | **1,588.60 +/- 22.39 tok/s** | — |
| `llama-bench` `tg128` (no MTP) | 32.12 +/- 0.23 tok/s | **31.87 +/- 0.06 tok/s** | -0.8% |
| Live-served `p4096` PP (256K F16 KV, C1) | 1,147.91 tok/s | **1,451.14-1,465.63 tok/s** | **+26.4% to +27.7%** |
| Live-served `p4096` TG (C1: v6 MTP3 -> v7 MTP4) | 63.81 tok/s (95.7% acc) | **67.62 tok/s (99.0% acc)** | **+6.0%** |
| Live-served `p4096` total wall time (C1) | 11,771.9 ms | **10,542.3 ms** | **-1,230 ms** |
| `llama-perplexity` (`2x4096` tokens, `-fa on`) | 1.3345 +/- 0.02592 | **1.3319 +/- 0.02569** | **Improved (-0.0026)** |


#### Real-world speculative decoding (MTP4, 256-token completions, `CIRU PM4 HIP`, dynamic top-32K shortlist)

| Prompt (Flash IU4 v5.0, MTP4) | Prompt tokens | PP (`tok/s`) | Spec Decode TG (`tok/s`) | Draft Acceptance |
| --- | ---: | ---: | ---: | ---: |
| Python LRU cache (`code_256`) | 55 | 150.7 | **60.65** | `190/256` (`74.2%`) |
| Technical prose (`prose_256`) | 50 | 144.5 | **48.12** | `173/327` (`52.9%`) |
| 6K-context log parser (`ctx4k_code`) | 6,048 | **1,473.4** | **48.77** | `185/277` (`66.8%`) |

- **Long-prompt Vision (`ENABLE_VISION=1`, 4,016 prompt tokens):** Passed (accurately identified image colors/layout with no dropped image attention).
- **C4 384K Unified Concurrency (`PARALLEL_SLOTS=4`, 393,216 shared / 262,144 per slot, vision enabled):** Passed (4/4 concurrent slots clean).
- **Note on MTP4 for single-slot IU4:** On C1 single-slot serving, `MTP_DEPTH=4` with `CIRU_Q5_SHORT_F32_T5=1` achieved `67.62 tok/s` TG with `408/412 (99.0%)` draft acceptance and identical greedy output to `MTP_DEPTH=3`. Multi-slot C4 profiles keep `MTP_DEPTH=3`.

## Runtime v6.0.0

v6.0.0 fixes image input in long prompts, makes multi-slot serving several
times faster, and can keep evicted conversations on disk instead of re-reading
them. **Rebuild the runtime to apply it; model weights, draft, PLE files and
projector are unchanged.** One slot remains the default.

**Image fix.** From v5.5.0 through v5.5.8, an image in a prompt longer than
about 2,048 tokens was effectively invisible to the model: for example, a
photograph sent with eight or more tool definitions produced tool calls that
went looking for the image. v6.0.0 restores image input at these lengths.
Thanks to jack3149813146 for the [report and reproduction](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-Orca/discussions/5).
Four photographs, Orca weights, one slot, temperature 0; a request passes when
the reply names the subject without a tool call:

| Tool definitions | Prompt tokens | v5.0.1 | v5.5.0 | v5.5.8 | v6.0.0 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,110 | 4/4 | 4/4 | 4/4 | 12/12 |
| 4 | 1,853 | 4/4 | 4/4 | 4/4 | 12/12 |
| 8 | 2,509 | 4/4 | 0/4 | 0/4 | 12/12 |
| 16 | 3,821 | 4/4 | 0/4 | 0/4 | 12/12 |
| 32 | 6,415 | 2/4 | 0/4 | 0/4 | 6/12 |

At 32 tool definitions the two misses are the same two photographs on v5.0.1
and v6.0.0: the model picks a file tool from the list. v6.0.0 was run three
times per photograph.

**Multi-slot speed.** Pooled slots that are generating now share one pass, and
each slot scores only its own index rows. Greedy output and log-probabilities
matched the previous one-slot-per-pass decode on all four slots (300/300 tokens
each at 20,000 and at 100,000 tokens per slot). Measured on a Radeon 8060S with
the IU4 weights:

| Case (four pooled slots, MTP3, thinking on) | v5.5.8 | v6.0.0 |
| --- | ---: | ---: |
| 4 slots generating, about 240k tokens pooled, total | 21.4 tok/s | 49.9 tok/s |
| 4 slots generating, about 328k tokens pooled, total | 11.3–12.1 tok/s | 42.0–42.6 tok/s |
| 2 slots generating, about 328k tokens pooled, total | 11.5 tok/s | 37.3 tok/s |
| 1 slot generating, about 328k tokens pooled | 12.6 tok/s | 24.5 tok/s |

The single-slot profile is unchanged (34.9 tok/s on v5.5.8 and 35.5 on v6.0.0
at 20,000 tokens). A lone request in a multi-slot pool is still slower than the
single-slot profile.

**Prompt cache on disk (optional).** Set `PROMPT_CACHE_DISK_MIB=65536` to keep
saved conversation states that do not fit in RAM as files. Returning to an
evicted 65,000–92,000-token conversation then re-read 55 tokens and took about
3 s instead of re-reading the whole prompt.

**Also:** long prompt reads no longer stall slots that are generating, and
draft rollback no longer scans the whole pool. No broad model-quality benchmark
was rerun for this release.
[Patch notes, settings and validation](https://github.com/ciru-ai/Qwen3.8-Flash-CIRU-STRIX-IU4/blob/v6.0.0/docs/qualification/v6.0.0/RELEASE-NOTES.md) ·
[multi-slot guide](CONCURRENCY.md)

## Runtime patch v5.5.8

v5.5.8 clears the owning HIP/CUDA graph cache after the legacy temporary-buffer
pool physically frees memory. This prevents cached graphs from retaining
references to those freed buffers. It carries the upstream correction from
[llama.cpp PR #26771](https://github.com/ggml-org/llama.cpp/pull/26771)
and retains the v5.5.7 recurrent-state and OpenVINO reset fixes.
**Rebuild the runtime to apply the fix; model weights are unchanged.**
This fixes a graph-buffer lifetime defect; it does not establish the cause of
every reported repetition incident or claim a performance gain.
[Patch notes and validation](https://github.com/ciru-ai/Qwen3.8-Flash-CIRU-STRIX-IU4/blob/v5.5.8/docs/qualification/v5.5.8/RELEASE-NOTES.md).

## Runtime patch v5.5.7

v5.5.7 clears recycled recurrent state with a literal zero fill. The previous
multiply-by-zero reset could retain NaN/Inf values and leave reused slots
producing repeated output. OpenVINO reset handling is updated to match.
**Rebuild the runtime to apply the fix; model weights are unchanged.** This
repairs reset recovery; the first source of nonfinite state in the reported
incident remains unconfirmed. [Patch notes and validation](https://github.com/ciru-ai/Qwen3.8-Flash-CIRU-STRIX-IU4/blob/v5.5.7/docs/qualification/v5.5.7/RELEASE-NOTES.md).

## Runtime patch v5.5.6

v5.5.6 automatically selects the existing R4 expert kernels for eligible
AMD C1 batches of 9–16 rows. No new option is needed. Model weights,
MTP settings and the default one-slot serving configuration are unchanged.
Rebuild the runtime to install the correction; updating only the launcher
does not apply it.

The correction passed 47 CPU dispatch checks and a native incremental
build; all 150 compiled HIP device-text images matched the prior qualified
build. The earlier serving and vision checks below retain their original
v5.5.0 scope. This patch does not establish a new whole-model speed ratio
or broad quality result. [Source and optimization workflow](https://github.com/ciru-ai/Qwen3.8-Flash-CIRU-STRIX-IU4/blob/v5.5.6/OPTIMIZATION.md).

## One slot by default; optional multi-slot serving

> **v6.0.0:** the multi-slot measurements in this section are the historical v5.5.0 record. Current multi-slot speed and settings are under [Runtime v6.0.0](#runtime-v600) and in [CONCURRENCY.md](CONCURRENCY.md).

Runtime **v5.5.0** retains the v5 model and runtime features, adding the
corrected concurrent MTP/attention paths and post-image memory-pressure fix.
The existing v5.0 weights are unchanged.
The default remains **one slot, 262,144 context tokens, MTP3**, with a
16,384-token batch and an **8,192-token microbatch**.

After rebuilding the matching source as described in [INSTALL.md](INSTALL.md),
opt into two slots by adding `PARALLEL_SLOTS=2` to the launch command:

```bash
PARALLEL_SLOTS=2 MODEL_VARIANT=IU4 MODEL_RELEASE=5.0 ENABLE_UI=0 \
  MODEL_DIR="$MODEL_DIR" RUNTIME_DIR="$RUNTIME_DIR" \
  bash "$RUNTIME_DIR/scripts/ciru/run-server.sh"
```

Two slots share **one 262,144-token context pool**, use microbatch 2,048 and
four retained checkpoints per slot. A request can borrow most of the pool
while its peer is idle; both requests cannot each consume the full pool at
the same time. **Multi-slot mode has a performance penalty:** it disables
the single-slot MTP draft-head shortlist. MTP itself remains enabled.
The matched IU4 test measured **47.00 to 42.20 tok/s (-10.21%)** for one
active request when the second slot was configured but idle. Both test arms
used microbatch 2,048; this is not a comparison of the launcher defaults.

The completed IU4 226,712-token, two-image replay finished without swap or
OOM. Its minimum available RAM improved from **7.788 to 13.162 GiB** with
the fenced single-copy input path at microbatch 8,192. This addresses the
demonstrated replay workspace pressure; it is not a claim that all possible
image-memory failures or an idle leak have been eliminated.

The rebuilt runtime also passed **eight image checks across IU4 and Orca,
each in one- and two-slot modes** on Ciru. Orca's separate 226,712-token
two-image replay completed with **13.490 GiB minimum available RAM**,
no swap and no memory-guard event. This confirms the shared correction is
installed and exercised for both variants; there is no matched Orca
before/after memory-gain claim. See the [release check record](benchmarks/release-20261006/validation.json).

See [multi-slot instructions, sweeps and machine/settings details](CONCURRENCY.md)
for the 256K pool comparison, the separate 1/2/4-request diagnostic, optional
GDN prefill results, memory budgets and validation limits. The historical
IU4 measurements must not be read as Orca benchmark results. Existing v5.0
and v5.0.1 benchmark and vision records below remain preserved.

## Earlier vision update in v5.0.1

The v5.0.1 runtime enables image input by default with the matching
projector and keeps MTP depth 3. It restores the QSA attention
position-gap correction needed when image tokens are followed by
speculative decoding. Model, draft and projector weights are unchanged.
Install the new source package and rebuild the runtime; replacing only
the launcher does not apply this fix. Existing v5 users can apply the
[small source update](INSTALL.md#update-an-existing-v50-build) without
rebuilding GPU kernels. Set `ENABLE_VISION=0` for a
text-only launch. See [vision setup and validation](vision/README.md).

On Radeon 8060S, Flash IU4 passed six functional checks with its
default MTP depth 3: two separate image descriptions, image
follow-up, two images in one request, a thinking-mode image request,
and a text regression. These are synthetic-image smoke tests, not a
broad vision benchmark. [Validation record](vision/validation-v5.0.1.json).
The speed and memory tables below remain the v5.0 text-only measurements.
Loading the vision projector adds encoder memory; those tables do not
measure the new image-enabled default.

## What changed in v5.0

The routed expert weights use a **4.5175-bits-per-weight compact indexed
affine representation**. Its GGUF is 72,112,333,312 bytes (67.16 GiB),
6.785 GiB smaller than the retained v4.4.1 GGUF. The runtime uses native
packed IU4 for short expert operations and tiled BF16 decoding for matrix
prefill. Projection, recurrent-state, SSD paging and long-context attention
paths were also improved. IU4 here means four-bit integer dot-product arithmetic
on the AMD GPU; it does not mean every model weight uses four-bit storage.
These are complete-model gains: the large prefill improvements are **not
established as IU4-specific**. The limits of the same-value IU8
comparison are explained in [BENCHMARKS.md](BENCHMARKS.md#interpretation).

## How the model works

Qwen3.8 Flash is a mixture-of-experts model: each token activates a
selected subset of expert networks. This release adapts its storage and
inference kernels for 128-GiB AMD Strix Halo systems. It is intended for
local chat, coding and tool-enabled applications. It is a quantized adaptation of the base model with a matching native runtime.

The v5.0 expert representation stores four-bit weight codes plus compact
indices into scale/offset tables and per-row multipliers. Including those
extra values, the expert bank averages 4.5175 bits per weight. The rest
of the model keeps mixed higher-precision formats; the entire model is
not uniformly four-bit.

For short expert operations, the runtime uses packed four-bit integer
dot products, activation scaling and sums, and the matching affine
corrections. For long prompt batches, it reconstructs only the temporary
BF16 tiles needed by the GPU and reuses efficient batched expert matrix
kernels. The resident expert weights remain compact. These two paths let
the runtime use appropriate arithmetic for different workloads.

A separate large n-gram embedding table is paged from fast local NVMe
through the three required `ple/` files. It is distinct from the compact
routed experts. Multi-token prediction (MTP) uses the matching draft to
propose tokens that the main model verifies; the default depth is three.
Thinking can be enabled for reasoning or disabled for direct responses.
The published task comparison below uses thinking off throughout.

## Benchmarks at a glance

The complete [benchmark report](BENCHMARKS.md) contains **all six tested
stacks**: CIRU v4.4.1, CIRU v5.0, HaloBox, Gufo, AgentionAI AP-Q5_K_XL,
and Halogen. It includes all **18 prompt/depth points per stack through
256,000 prior tokens**, each requesting 512 output tokens; full-prefix
prefill; objective accuracy; resident memory; HumanEval 0–9 speed;
the 15-case hard tool set; and two HermesAgent-20 passes. Download the
[108-row speed CSV](speed-grid.csv) or [numerical results](benchmark-data.json).

### Historical v5.0 versus retained v4.4.1

Same Ryzen AI Max+ 395 / Radeon 8060S, one slot, 262,144 context,
F16 attention cache and MTP depth 3. Each request appends 2,048 new tokens
to the cached depth, then generates 512. Each row is one observation;
PP is prompt tok/s and TG is generation tok/s. TG uses the server's
511 inter-token timing convention.

| Prior depth | v4.4.1 PP | v5.0 PP | v4.4.1 TG | v5.0 TG |
| --- | --- | --- | --- | --- |
| 64,000 | 716.52 | 902.73 | 42.91 | 55.48 |
| 256,000 | 453.78 | 675.56 | 32.58 | 51.39 |

The full six-stack suite used the preceding v5.0 build. The release build
above preserves the measured output token IDs and selected attention
positions/scores, but the full quality panel and task suite were not rerun
after its final long-context change.

### Complete-suite quality, memory and behavior

The objective panel scores 2,048 next-token positions against the same
BF16 full-vocabulary reference. Lower KL/PPL is better; higher top-1
agreement is better. Native rows use their actual width-four path.
Memory below is loaded GPU-visible unified-memory allocation, not total
physical memory. These are different complete weights/runtime stacks.

| Stack | KL ↓ | Top-1 ↑ | Tail PPL ↓ | Ready GPU GiB |
| --- | --- | --- | --- | --- |
| CIRU v4.4.1 | 0.056117 | 93.750% | 2.05516 | 90.60 |
| CIRU v5.0 | 0.050030 | 94.482% | 2.04505 | 87.20 |
| HaloBox | 0.029182 | 96.143% | 2.03642 | 93.40 |
| Gufo | 0.027966 | 96.436% | 2.03502 | 88.54 |
| AgentionAI AP | 0.029135 | 96.436% | 2.02636 | 99.64 |
| Halogen | 0.085905 | 92.773% | 2.07968 | 34.47† |

† Halogen also had 78.16 GiB engine process PSS at 64K. GTT, RSS/PSS and
system RAM overlap on unified memory and must not be added. See the
[resident-memory details](BENCHMARKS.md#actual-resident-memory).
The small quality panel does not establish long-context factual accuracy.

| Stack | HumanEval speed TG | Hard tools /100 | Hermes pass 1 /100 | Hermes pass 2 /100 |
| --- | --- | --- | --- | --- |
| CIRU v4.4.1 | 60.77 | 67 | 89 | 88 |
| CIRU v5.0 | 55.70 | 80 | 93 | 96 |
| HaloBox | 45.84 | 63 | 90 | 96 |
| Gufo | 58.75 | 73 | 95 | 95 |
| AgentionAI AP | 46.42 | 73 | 91 | 91 |
| Halogen | 69.28 | 70 | 93 | 92 |

HumanEval 0–9 produced ten normal first responses on every stack and was
used for speed, **not code pass@1**. v5.0 was slower on this short-generation
check than v4.4.1. Hermes uses a fixed turn budget, and scores can coexist
with incomplete runs; exact completion counts, harness corrections and
client-error audits are in [the report](BENCHMARKS.md#thinking-off-task-checks).

## Choose a version

| File | Purpose | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `Qwen3.8-Flash-CIRU-STRIX-IU4.gguf` | Retained v4.4.1 | 79,397,818,720 | `c0ea11e4e24d0f909720b6c4e7462aa1e6fbf5e0f6acc796063f2aed4cf46ed0` |
| `Qwen3.8-Flash-CIRU-STRIX-IU4-v5.0.gguf` | New compact v5.0 | 72,112,333,312 | `745bf5b48ef5bd4ded36b3136cde3d35145b2ec5a3aabf03da0e5a792bc5a27d` |
| `mtp/Qwen3.8-Flash-CIRU-STRIX-IU4-MTP-Q8_0.gguf` | Shared draft | 4,135,893,248 | `e6743badef1f2619fcb5addfa4344a2a3368cb75214735117e3af80c70b80642` |
| `ple/ple.payload.bin` | Required SSD-paged embedding table | 52,429,053,952 | `687fc742efb6888c6cd7cf9c80cb4b1ac8cb4707b9409c206699c43363e239b2` |

The other required embedding files are `ple.manifest.json` and
`ple.scale.bf16`; the v5.0 model and installation files are listed in
[`checksums-v7.0.1.sha256`](checksums-v7.0.1.sha256). The v4.4.1 file is retained
unchanged for existing users and can be downloaded alone with its matching
runtime.

## Download and run v7.0.1

Download the versioned GGUF, matching MTP draft, the three embedding-table
files, the matching vision projector, and the complete source package. Existing users can reuse the same
verified MTP and `ple/` files.

```bash
python3 -m venv .venv-hf
.venv-hf/bin/pip install --upgrade huggingface_hub
.venv-hf/bin/hf download jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4 \
  --revision v7.0.1 \
  Qwen3.8-Flash-CIRU-STRIX-IU4-v5.0.gguf \
  mtp/Qwen3.8-Flash-CIRU-STRIX-IU4-MTP-Q8_0.gguf \
  ple/ple.payload.bin ple/ple.manifest.json ple/ple.scale.bf16 \
  vision/mmproj-Qwen3.8-Flash-F16.mmproj \
  source-tree-flash-v7.0.1.tar.gz run-server-v7.0.1.sh INSTALL.md CONCURRENCY.md checksums-v7.0.1.sha256 \
  --local-dir ./flash-model
cd flash-model
sha256sum -c checksums-v7.0.1.sha256
```

On Ubuntu/Debian, install `python3-venv` first if needed. Continue with
**[INSTALL.md](INSTALL.md)** for the complete source build and launch steps.
The included source archive supplies the v7.0.1 runtime for the unchanged v5.0 weights; the guide builds
its pinned AMD SDK and custom HIP/ROCr dependencies from public sources.
It also covers health checks, chat, function calling, thinking settings,
image input, and common setup errors. No earlier CIRU installation is required. The guide also covers building
from the matching public GitHub source tag.

Use 128 GiB unified memory and fast local NVMe for the measured configuration.
The model files take about 120 GiB, with additional space needed for the SDK
and build. The default local server uses one slot, 16,384-token batches and 8,192-token microbatches,
262,144-token context, F16 attention cache, and MTP depth three.
Performance was measured on NixOS; the Ubuntu/Debian guide is a source-build
route, not a claim of equal measured performance on every distribution.

The download includes the matching vision projector, and the v7.0.1
launcher enables it by default. Text benchmark results do not measure image
performance. See [vision/README.md](vision/README.md) for the image test scope.

To keep using v4.4.1, follow its
[retained model card and instructions](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-IU4/blob/b5c87a5f009fec986f94f2f6acd40f7c4046e591/README.md).
Its GGUF, matching runtime packages, original launcher, and checksums remain
available. The new model, source archive and launcher use separate filenames.

## Historical v4 benchmark record

Earlier 2026 builds of the retained v4 model recorded
HumanEval **160/164**, HumanEval+ **155/164**, ARC-Challenge
**1,143/1,172**, ToolEval Standard **115/138** and ToolEval Hard
**23/30**. These were separate local runs with earlier runtime/settings,
not reruns of the v5.0 model and not directly comparable to the small
thinking-off checks above. The [release history](HISTORY.md) preserves v4.1–v4.4.1 changes,
v3 comparisons, their caveats and immutable old instructions. Detailed
quality history is in [BENCHMARKS.md](BENCHMARKS.md#historical-published-results).

## Credits

Qwen produced [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
and its FP8 source. CIRU builds on
[llama.cpp/ggml](https://github.com/ggml-org/llama.cpp). The Strix Halo
runtime draws on the work of
[pwilkin](https://github.com/pwilkin/strix-halo) and the
[Halogen project](https://github.com/peonist-ai/halogen-flash-server).
Ported Q5 kernels and the expert prefill architecture use
[Gufo](https://github.com/gufo-org/gufo) work; relevant source notices
and its MIT terms are retained. The Qwen experimental/MTP work credits
Ryan Monsurate; the chunked GDN gate incorporates a
[HaloBox](https://github.com/halo-box/strix-llama.cpp) lead. AMD's
ROCm/TheRock projects provide the toolchain. See [NOTICE.md](NOTICE.md)
and the runtime source notices for provenance. This community release
is independent of Qwen and AMD.
