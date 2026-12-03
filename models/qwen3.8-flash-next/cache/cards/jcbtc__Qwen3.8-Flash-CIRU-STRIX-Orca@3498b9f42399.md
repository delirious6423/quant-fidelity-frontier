---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - orcarouter/Qwen3.8-Flash-Next-Uncensored
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: image-text-to-text
inference: false
tags:
  - gguf
  - amd
  - rocm
  - gfx1151
  - strix-halo
  - mixture-of-experts
  - mtp
  - long-context
  - vision
---

![Qwen3.8 Flash CIRU Strix Orca](assets/qwen38-flash-ciru-strix-orca.png)

# Qwen3.8 Flash CIRU Strix Orca — v7.0.2

OrcaRouter's Qwen3.8 Flash research checkpoint, converted to a compact expert
format for AMD Strix Halo and the native CIRU v5 runtime. **The original Orca
version remains available through its existing download parts and assembly
helper.** The v5.0 GGUF is an additional, versioned choice. Both versions use Orca's matching Q8 multi-token prediction (MTP) draft,
the required paged token-embedding files, and the matching Orca vision projector.

> [!IMPORTANT]
> The compact expert format needs the matching CIRU runtime. Stock llama.cpp
> and Hugging Face hosted inference do not load it. Keep the required `ple/`
> token-embedding files on fast local storage.

## Runtime v7.0.3

> [!IMPORTANT]
> **Recommended upgrade (critical speculative-decoding correctness fix):** `v7.0.3` fixes a recurrent-state (`n_rs_seq`) rollback bug in `v7.0.1`–`v7.0.2` where `ngram-simple,draft-mtp` (`PLD_SIZE_M=7`) exceeded `n_rs_seq=4`, causing partial draft rejections to roll back GDN recurrent layers to stale snapshot slots and duplicate/stutter lines during thinking-on code generation.
> - **Fixes:** `common/common.h` (`need_n_rs_seq()` now accounts for `ngram-simple` / `ngram-map` draft lengths up to 16, allocating `n_rs_seq=7` for `PLD_SIZE_M=7`) and `tools/server/server-context.cpp` (triggers checkpoint fallback whenever `spec_draft.size() > n_rs_seq`, matching `delta-net-base.cpp`).
> - **Verified quality (with full `ENABLE_PLD=1` `ngram-simple,draft-mtp` active):** Restores thinking-on coding/math/tool-calling accuracy from `17/30` (`1/12` code) on `v7.0.2` to **`28/30 (93.3%)`** (`10/12` code, `10/10` math, `8/8` tool) — matching the Apple M5 Ultra `W8+BF16` reference oracle (`28/30`) — while retaining full `v7.0.2` ~2,000 tok/s prefill, Vision (`6,383` tok PASS), and C4 384K 4-slot concurrent serving (IU4 `24.7 tok/s` agg, Orca `20.1 tok/s` agg).
> - **No weight re-download needed:** Rebuild the runtime into `runtime-v7.0.3`; existing GGUF, MTP draft, `ple/`, and `vision/` files are unchanged.

### Previous: Runtime v7.0.2

> [!IMPORTANT]
> **Recommended upgrade:** `v7.0.2` delivers a **+26.1% prefill speedup** (`pp4096 = 1,985 tok/s`, `pp8192 = 1,903 tok/s`, live-served MTP PP `1,573-1,645 tok/s` on `ciru`) on AMD Strix Halo (`gfx1151`, ROCm 10.2.0) with **exact baseline perplexity (`1.3312`)** while keeping full `tg128`, MTP4+PLD4 speculative decoding, Orca Vision, and C4 384K unified concurrency. **Rebuild the runtime into `runtime-v7.0.3`; existing model GGUF, Orca MTP draft, `ple/`, and Orca `vision/` files are unchanged so no weight re-download is needed.**

### What changed in v7.0.2

- **Per-channel weight x per-token activation `W8A8` INT8 WMMA dense prefill (`CIRU_W8A8_PC=5`, `mmb_tq8pc_w8a8_db_kernel`):** Double-buffered, XOR-swizzled RDNA 3.5 `v_wmma_i32_16x16x16_iu8` dense prefill across all `Q5_K` and `Q5_1` dense layers (including `ffn_down_shexp`), backed by zero-spill specialized activation quantizers (`k2560`, `k6144`, `k640`, `spill=0`, `priv=0`), sustaining `52+ TOPS` while preserving exact `1.3312` perplexity.
- **Double-buffered F16 WMMA MoE router prefill (`CIRU_ROUTER_F16_PREFILL=1`, `mmb_f16_router_kernel`):** Reuses the existing `F16` router shadow and `hc_gate_mix` F16 activation cache to cut the 47 router matmuls nearly in half (`46.6 ms -> 24.3 ms`) with zero extra VRAM and `0.0000` perplexity change.
- **2-ring parallel Linux `io_uring` PLE sidecar pager (`CIRU_PLE_URING=1`, `qwen4exp-ple-pager.cpp`):** Dual `QD=256` `IORING_OP_READ` rings + generation-stamped flat miss map + flat open-addressing cache table + dual SPSC non-blocking background cache inserter cut cold `pp4096` PLE gather from `329 ms` down to `~62 ms` (`~1.18M IOPS` on NVMe) while retaining **99.96% cache hit rate (`~27 ms`)** on repeated/multi-turn prompts.
- **GDN prefill convolution fix (`gdn-conv.cu`):** Accepts `GGML_OP_CPY` views in `gdn_conv_check`, restoring fused GDN prefill convolution across all 36 GDN layers (`+150 tok/s`).
- **Vectorized HC combine/norm & 8-way MoE reduction (`hc_combine_norm_f32_v320`, `moe_weighted_reduction_bf16_v8_merge`) + `UBATCH_SIZE=4096`:** Single-block-per-token 16-byte `uint4` vectorized reduction and optimal 4K microbatching for async PLE overlap.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo` & `ciru`, NixOS, ROCm/TheRock 10.2.0 + CIRU PM4 HIP runtime, full production env):

| Benchmark (Qwen3.8 Flash CIRU Strix Orca) | v7.0.1 | **v7.0.2** | Delta |
| --- | ---: | ---: | ---: |
| `llama-perplexity` (`2x4096` tokens, `-fa on`, `ciru`) | — | **1.3312 +/- 0.02514** | **Exact baseline** |
| `llama-bench` `pp4096` (`-ngl 99 -fa on -lm none -t 8 -b 16384 -ub 4096`, `sozo`) | 1,573.99 tok/s | **1,985.00 +/- 9.83 tok/s** | **+26.1%** |
| `llama-bench` `pp8192` (`ub=4096`, `sozo`) | 1,597.46 tok/s | **1,902.86 +/- 10.60 tok/s** | **+19.1%** |
| `llama-bench` `tg128` (`sozo`) | 34.01 +/- 0.26 tok/s | **33.73 +/- 0.18 tok/s** | -0.8% |
| `llama-bench` `pp5` / `pp8` (`sozo`) | 94.26 / 114.40 tok/s | **91.66 / 112.47 tok/s** | ~same |

#### Served speculative decoding (`v7.0.2`, 256K F16 KV, C1, `UBATCH_SIZE=4096`, `MTP_DEPTH=4`, `PLD4 cd=8`, `--backend-sampling`, `ciru`)

| Prompt (Orca, `ciru`) | Prompt tokens | v7.0.1 `ciru` PP (`tok/s`) | **v7.0.2 `ciru` PP (`tok/s`)** | **v7.0.2 `ciru` Spec TG (`tok/s`)** |
| --- | ---: | ---: | ---: | ---: |
| Python LRU cache (`code_256`) | 46 | — | — | **52.42** |
| Technical prose (`prose_256`) | 54 | — | — | **41.62** |
| 6K-context code (`ctx4k_code`) | 5,934 | 1,373.3 | **1,354.3** | **66.25** |
| 4.6K code edit (`code_edit_4k`) | 4,660 | 1,388.9 | **1,573.3** (+13.3%) | **63.78** |
| 12K cold prompt (`pp8k_cold`) | 12,121 | 1,461.7 | **1,645.1** (+12.5%) | **54.15** |
| Structured counting (`p4k_counting`) | 4,746 | 1,380.1 | **1,589.3** (+15.2%) | **74.63** |

- **Long-prompt Vision (`ENABLE_VISION=1`, 6,383 prompt tokens, Orca projector, `ciru`):** Passed cleanly.
- **C4 384K Unified Concurrency (`PARALLEL_SLOTS=4`, 393,216 shared / 262,144 per slot, `ciru`):** Passed (4/4 HTTP 200, 210 completion tokens in 7.90s, **`26.6 tok/s` aggregate**).

## Runtime v7.0.1

> [!IMPORTANT]
> **Recommended upgrade from v7.0.0:** Runtime `v7.0.1` supersedes `v7.0.0` with major single-token decode, MTP draft replay, TTFT, and quantization-quality improvements on AMD Strix Halo (`gfx1151`, ROCm 10.2.0). **Rebuild the runtime into a new `runtime-v7.0.1` directory; model weights (`v5.0` GGUF), Orca MTP draft, `ple/` files, and Orca vision projector are unchanged.**

### What changed in v7.0.1

- **Dedicated 1-token MTP draft scheduler + incremental QSA cache commit (`src/llama-context.cpp`, `src/models/qwen4exp.cpp`):** Isolates the 1-layer MTP draft model onto a dedicated `sched_1tok` with incremental QSA cache updates during decode catch-up (`CIRU_MTP_KV_ONLY=1`), achieving **100% HIP graph replay (`graph=1 upd=0`)** across all draft steps (`-6.5 ms/round`).
- **Fused HyperConnection decode (`CIRU_HC_DECODE_FUSE=1`):** Fuses `w_down [10240x320, Q8_0] + w_inject [10240x4, Q8_0] + SCALE(0.25) + SiLU` into a single 324-block launch for `T=1..8`, eliminating 285 tiny kernel launches per forward pass.
- **Optimized `T=1` C1 decode (`CIRU_C1_DECODE_OPT=1`) & fused GDN decode (`CIRU_GDN_DECODE_FUSE=1`):** Zero-scratch fused Gate+Up+SwiGLU + 100%-lane `8x5` Down kernel for `T=1` and contiguous-free fused GDN decode across all 36 GDN layers (`T=1..8`).
- **Fused QSA gate epilogue (`CIRU_QSA_GATE_FUSE=1`), `F32 -> F16` MoE router shadow (`CIRU_ROUTER_F16_SHADOW=1`), per-graph Q8_1 input cache (`CIRU_Q8_1_CACHE=1`), & async PLE ring prefetch (`LLAMA_PLE_ASYNC=1`):** Eliminates standalone gate sigmoid/mul passes, cuts router bandwidth in half, and overlaps SSD PLE reads across microbatches.
- **Zero-reallocation `--backend-sampling` (`sched_reserved_with_sampler`):** Fixes a `350-450 ms` per-request TTFT penalty when `--backend-sampling` is enabled.
- **Fast 1-pass bucket MTP shortlist + cooldown-gated dual speculation (`ngram-simple,draft-mtp`):** Replaces the `1.48 ms/round` top-32K shortlist selection with a `~0.18 ms/round` 4096-bin L1 histogram (retaining `CIRU_MTP_SHORTLIST=32768`) and enables prompt-lookup n-gram drafting with per-sequence miss cooldown (`CIRU_PLD_COOLDOWN=8`) by default.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo` & `ciru`, NixOS, ROCm/TheRock 10.2.0 + CIRU PM4 HIP runtime, full production env):

| Benchmark (Orca v5.0 weights) | v7.0.0 | **v7.0.1** | Delta |
| --- | ---: | ---: | ---: |
| `llama-perplexity` (`2x4096` tokens, `-fa on`, `sozo`) | 1.3284 +/- 0.02494 | **1.3268 +/- 0.02499** | **Improved (-0.0016)** |
| `llama-bench` `tg128` (`-ngl 99 -fa on -lm none -t 8 -ub 4096`, `sozo`) | 30.96 +/- 0.48 tok/s | **34.01 +/- 0.26 tok/s** | **+9.9%** |
| `llama-bench` `pp5` (MTP4 verify batch, `sozo`) | — | **94.26 tok/s** | — |
| `llama-bench` `pp8` (`sozo`) | — | **114.40 tok/s** | — |
| `llama-bench` `pp4096` (`ub=4096`, `sozo`) | — | **1,573.99 tok/s** | — |
| `llama-bench` `pp8192` (`ub=4096`, `sozo`) | 1,470.69 tok/s | **1,597.46 tok/s** | **+8.6%** |

#### Served speculative decoding (`v7.0.1`, 256K F16 KV, C1, `UBATCH_SIZE=8192`, `MTP_DEPTH=4`, `PLD4 cd=8`, `--backend-sampling`)

| Prompt (Orca v5.0) | Prompt tokens | **`ciru` PP (`tok/s`)** | **`sozo` PP (`tok/s`)** | **`ciru` Spec TG (`tok/s`)** |
| --- | ---: | ---: | ---: | ---: |
| Python LRU cache (`code_256`) | short | — | — | **46.13** |
| Technical prose (`prose_256`) | short | — | — | **40.99** |
| 6K-context code (`ctx4k_code`) | 5,934 | **1,373.3** | **1,526.2** | **62.83** |
| 4.6K code edit (`code_edit_4k`) | 4,660 | **1,388.9** | **1,532.7** | **63.78** |
| 12K cold prompt (`pp8k_cold`) | 12,121 | **1,461.7** | **1,513.3** (8.15s TTFT) | **33.93** (`48.63` at MTP5) |
| Structured counting (`p4k_counting`) | 4,746 | **1,380.1** | **1,526.5** | **74.99** (`78.71` MTP5; `79.60` `sozo`) |

- **Long-prompt Vision (`ENABLE_VISION=1`, 6,383 prompt tokens, Orca projector, `ciru`):** Passed cleanly.
- **C4 384K Unified Concurrency (`PARALLEL_SLOTS=4`, 393,216 shared / 262,144 per slot, `ciru`):** Passed (4/4 HTTP 200, 202 completion tokens in 16.93s, `11.9 tok/s` aggregate).

## Runtime v7.0.0

v7.0.0 upgrades the unified CIRU runtime to **ROCm/TheRock 10.2.0 (`amdclang++` / Clang 24)** and brings the full suite of RDNA 3.5 (`gfx1151`) prefill and decode optimizations to **Qwen3.8 Flash CIRU Strix Orca** while maintaining or improving quantization quality. **Rebuild the runtime to apply it; model weights (`v5.0` GGUF), Orca MTP draft, `ple/` files, and Orca vision projector are unchanged.** One slot remains the default.

### What changed in v7.0.0

- **Tile-16 + `FAST_DQ` C1 F16-WMMA routed experts (`c1-f16-prefill.cuh`):** In-place tile-16 weight repacking (`perm_nibble`) and zero-copy F16 GLU->Down WMMA (`BN=128`) for the compact `C1` MoE experts.
- **`Q5_K` -> `TQ8` dense weight shadow (`mmb_tq8_dense_kernel`):** Compact `2.77 GiB` tiled INT8 shadow for dense `Q5_K` layers paired with direct F16 activation slots from `hc_gate_mix` and the GDN output-norm epilogue.
- **Zero-VRAM `W8A8` INT8 WMMA HyperConnection down/inject (`mmb_hcd_w8a8_kernel`) + fused `xnq8`:** Native RDNA 3.5 INT8 WMMA directly on `Q8_0` HC weights with half-warp register quantization fused into `hc_combine_norm_f32_b256`.
- **Gated DeltaNet v2 (`gdn_prep2` / `gdn_scan2`) + fused GDN decode (`CIRU_GDN_DECODE_FUSE=1`):** Faster chunked prefill with direct F16 output-norm write-out for `ssm_out` and fused decode chain across all 36 GDN layers.
- **QSA, routing & MTP speedups:** `O(ns)` rank compaction in `qsa3_rows_kernel`, `<4,3>` grouped `qsa3_attn_kernel` (`CIRU_QSA_QUERY_GROUP=0`), unlocked `mm_ids_bounded` for wide batches (`>= 128`), RDNA3 `mmvq` batch threshold bumped `4 -> 8`, and optional contiguous static MTP shortlist (`CIRU_MTP_CONTIG_SHORTLIST=0` by default to keep dynamic top-32K shortlist acceptance).
- **Shadow lifetime & full `v6.0.0` feature preservation:** Weight shadows are scoped to their resident model buffer lifetime, while retaining long-prompt vision, C4 384K unified multi-slot serving, and optional disk prompt cache.

### Measured speed & quality on Strix Halo (`gfx1151`, 128 GB UMA)

Measured on AMD Radeon 8060S (`sozo`, NixOS, ROCm 10.2.0 build + CIRU PM4 HIP runtime, `-ngl 999 -fa 1 -lm none`):

| Benchmark (Orca v5.0 weights) | Baseline | v7.0.0 | Delta |
| --- | ---: | ---: | ---: |
| `llama-bench` `pp4096` (`b=8192, ub=4096`) | ~1,272 tok/s (v6.0.0 engine) | **1,618.75 +/- 26.45 tok/s** | **+27.2%** |
| `llama-bench` `pp8192` (`b=8192, ub=4096`) | — | **1,470.69 tok/s** | — |
| `llama-bench` `tg128` (no MTP) | — | **30.96 +/- 0.48 tok/s** | — |
| Live-served `p4096` PP (256K F16 KV, C1) | 1,146.81 tok/s (v6.0.0) | **1,373.12-1,469.53 tok/s** | **+19.7% to +28.1%** |
| `llama-perplexity` (`2x4096` tokens, `-fa on`) | 1.3297 +/- 0.02516 (v7 flags-off) | **1.3284 +/- 0.02494** | **Improved (-0.0013)** |


#### Real-world speculative decoding (MTP4, 256-token completions, `CIRU PM4 HIP`, dynamic top-32K shortlist)

| Prompt (Orca v5.0, MTP4) | v6.0.0 TG / Acc | v7.0.0 PP (`tok/s`) | **v7.0.0 TG (`tok/s`)** | **v7.0.0 Draft Acc** |
| --- | --- | ---: | ---: | ---: |
| Python LRU cache (`code_256`, 55 tok) | 61.55 / `72.1%` (`189/262`) | 152.1 (+33%) | **60.04** | **`189/262` (`72.1%`)** |
| Technical prose (`prose_256`, 50 tok) | 48.50 / `50.0%` (`170/340`) | 147.9 (+38%) | **46.97** | **`170/340` (`50.0%`)** |
| 6K-context log parser (`ctx4k_code`, 6,048 tok) | 51.96 / `65.7%` (`184/280`) | **1,366.6** | **49.24** | **`184/275` (`66.9%`)** |

- **Long-prompt Vision (`ENABLE_VISION=1`, 4,016 prompt tokens, Orca projector):** Passed (accurately identified image colors/layout with no dropped image attention).
- **Unified C4 384K Multi-Slot Engine:** Built from the identical unified `v7.0.0` runtime verified at 4 concurrent slots (`393,216` shared / `262,144` per slot, vision enabled).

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

## One slot by default; optional multi-slot serving

> **v6.0.0:** the multi-slot measurements in this section are the historical v5.5.0 record. Current multi-slot speed and settings are under [Runtime v6.0.0](#runtime-v600) and in [CONCURRENCY.md](CONCURRENCY.md).

Runtime **v5.5.0** retains the v5 model and runtime features, adding the
corrected concurrent MTP/attention paths and post-image memory-pressure fix.
The existing v5.0 weights are unchanged.
The default remains **one slot, 262,144 context tokens, MTP4**, with a
16,384-token batch and an **8,192-token microbatch**.

After rebuilding the matching source as described in [INSTALL.md](INSTALL.md),
opt into two slots by adding `PARALLEL_SLOTS=2` to the launch command:

```bash
PARALLEL_SLOTS=2 MODEL_VARIANT=Orca MODEL_RELEASE=5.0 ENABLE_UI=0 \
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
projector and keeps MTP depth 4. It restores the QSA attention
position-gap correction needed when image tokens are followed by
speculative decoding. Model, draft and projector weights are unchanged.
Install the new source package and rebuild the runtime; replacing only
the launcher does not apply this fix. Existing v5 users can apply the
[small source update](INSTALL.md#update-an-existing-v50-build) without
rebuilding GPU kernels. Set `ENABLE_VISION=0` for a
text-only launch. See [vision setup and validation](vision/README.md).

On Radeon 8060S, Orca passed six functional checks with its
default MTP depth 4: two separate image descriptions, image
follow-up, two images in one request, a thinking-mode image request,
and a text regression. These are synthetic-image smoke tests, not a
broad vision benchmark. [Validation record](vision/validation-v5.0.1.json).
The speed and memory tables below remain the v5.0 text-only measurements.
Loading the vision projector adds encoder memory; those tables do not
measure the new image-enabled default.

## What changed

The v5.0 GGUF is **72,112,333,504 bytes (67.16 GiB)**, saving **6.785 GiB**
on disk relative to the original Orca GGUF. The measured GPU-visible memory
saving after loading was **6.88 GiB** with the same serving settings.

### How the compact format works

Each routed expert weight is stored as a four-bit integer code. Groups of
16 weights share an index into a table of scales and offsets, with a scale
for each output row. Including those tables and scales, the expert format
averages **4.5175 bits per weight**. This figure describes the routed expert
weights, not the entire model or its auxiliary files.

For short batches, the runtime uses Strix Halo's packed four-bit integer dot
instructions (IU4). For long prompt processing, it decodes compact weights
into temporary 16-bit floating-point (BF16) tiles and uses fused matrix kernels. The weights stay
compact in memory; the complete model is not expanded to BF16. This lets
prefill and generation use different arithmetic while sharing one small
weight file. The complete-model measurements below include both paths and
are not an isolated measure of IU4 acceleration.

### What was kept from Orca

The nonexpert weights, tokenizer and model metadata are retained from the
original Orca conversion. Expert down projections were fitted from Orca's
BF16 weights using Orca calibration activations. The expert gate/up source
shards were byte-identical to the Qwen source used for CIRU Flash v5, so their
already-fitted compact weights were reused after SHA-256 verification. This
preserves the Orca checkpoint's changed expert weights.

The required `ple/` files contain a large per-layer token-embedding lookup
table inherited from the Qwen FP8 release. These n-gram/hash embeddings help
the model represent token sequences. The runtime reads needed portions from
SSD, avoiding a full copy in RAM. They are separate from the routed expert
matrices stored in the GGUF. Keep the matching files on fast local NVMe;
both Orca versions share them.

## Prefill in the native v5 runtime

The measured v5.0 model processed a fresh **64,000-token prompt at
1,251.39 tok/s** and a fresh **256,000-token prompt at 1,002.96 tok/s**.
The second 64K observation was 1,267.40 tok/s. These measure full-prefix
ingest from zero cached tokens; each prefix setup generated one token.
A GPU trace confirmed use of the compact expert matrix kernels, dense Q5
projections, token-embedding convolution and chunked Gated DeltaNet kernels.

## Weight-format comparison within v5

**Both columns below use the v5 runtime.** The retained-weight column is not
the original Orca runtime deployment. These measurements isolate the storage
format tradeoff and do not measure the runtime upgrade from v4.4.1.

Both files ran on the same AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`)
system with the same native v5 runtime, one slot, 262,144-token context,
16-bit (F16) attention cache, 16,384-token batch, Orca MTP depth 4, and matching Orca draft.
Each row is one served observation: append 2,048 prompt tokens after the
listed cached depth, then generate 512 tokens. PP here is append processing and TG
is generation tokens per second, calculated as 512 outputs divided by the
server generation duration. Model loading is excluded. The two 64K passes
used opposite model order. The detailed report explains the small counting
convention difference from the Flash tables.

| Cached depth | Pass | Retained Orca PP | Orca v5.0 PP | Retained Orca TG | Orca v5.0 TG |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64,000 | Initial | 926.0 | 780.0 | 57.7 | 59.2 |
| 64,000 | Reversed | 906.5 | 903.8 | 58.2 | 58.7 |
| 256,000 | Initial | 667.0 | 655.2 | 54.6 | 56.5 |

The initial 64K v5.0 prefill result was lower, but the reversed pass was
nearly tied. The short diagnostic GPU trace also did not reproduce a compact
expert slowdown. At 256K, prefill is close in its one pass. These few runs do
not establish a stable prefill or generation speed difference. The 512
generated token IDs matched exactly in every pair. Complete request wall time
was **11.15 / 11.35 seconds** in the initial 64K pass, **11.11 / 11.05** in
the reversed pass, and **12.67 / 12.41** at 256K for retained Orca / v5.0.
[Full protocol and results](BENCHMARKS-v5.md) explain the model storage
difference between these runs.

The independent objective panel used sixteen fixed 512-token text windows,
scoring 2,048 tail positions. Against the retained Orca output, v5.0 achieved
**95.21% strict top-1 agreement** and **0.047966 mean KL divergence**. Label
negative log-likelihood was **0.710105 / 0.716220** for retained Orca /
v5.0, corresponding to PPL **2.03421 / 2.04668**. This is a short-text
diagnostic. A full-precision Orca logit reference was not available, so
old-to-new agreement is not BF16 agreement. Orca v5.0 task scores have
not been rerun. The separate v5.0.1 image checks do not extend these text metrics.

GPU-visible unified-memory use after loading was **94.19 / 87.31
GiB** for retained Orca / v5.0. Shared-memory GPU and process readings overlap
and should not be added. A fast NVMe drive and 128 GiB unified memory were
used in these measurements.

## More precise projections during speculative decoding

Orca's MTP draft proposes up to four tokens at a time, which the main model
checks together with the next target token. The included runtime keeps
activations in 32-bit floating point for selected dense projections during
these five-token verification batches. On a separate
2,048-position teacher-forced panel, tail perplexity improved from **2.0595
to 2.0516**, while next-token label accuracy changed from **83.50% to 83.20%**
(six fewer correct tokens). This is a small, mixed accuracy tradeoff; there is
no full-precision Orca reference. The same fixed 64K-depth served request
measured **59.04 / 59.79 generation tok/s** with the update off/on and identical
512-token output. Prefill was effectively unchanged. One pair does not
establish a repeatable speed gain. This dense-projection change is independent
of IU4 expert acceleration. [Method and scope](BENCHMARKS-v5.md).

## Choose a version

| File | Purpose | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `Qwen3.8-Flash-CIRU-STRIX-Orca.gguf` | Original Orca, assembled from retained parts | 79,397,818,912 | `c2596055edc45003be20028fa9755d4cdbb46bf18a1035285a88729c8878451e` |
| `Qwen3.8-Flash-CIRU-STRIX-Orca-v5.0.gguf` | Compact v5.0 | 72,112,333,504 | `4512ebcc2b867fc5d34575c418f050fdaff40a850dfed14e71d33dcc586b57fd` |
| `mtp/Qwen3.8-Flash-CIRU-STRIX-Orca-MTP-Q8_0.gguf` | Shared Orca draft | 4,135,893,440 | `0af1741e45b930fb96a55f3ec8c701e59be5a807b8191a33bc2f643700a88f0e` |

The v5.0 target model is provided as a complete `.gguf` file. Download it
with the matching Orca MTP draft and required `ple/` token-embedding files;
the vision projector is included for image input by default. The original [`parts.json`](parts.json),
[`assemble.py`](assemble.py), and original download parts remain available
for the retained Orca version.

Hugging Face counts downloads of actual GGUF files automatically. The complete
v5.0 GGUF therefore uses the Hub's normal download-counting mechanism; the
older byte-split `.part` layout did not provide a GGUF download. This counter
measures file requests rather than unique users or successful installations.
See [Hugging Face's download-counting rules](https://huggingface.co/docs/hub/models-download-stats#how-are-gguf-files-handled).

To use the retained release, follow the
[original v4.4.1 Orca card](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-Orca/blob/8a40c7e9d72f73eb20b802ed26a7ce92c1f351a5/README.md):
download its original parts, run `assemble.py`, and use the corresponding
runtime and launcher. The v5.0 GGUF, launcher, and source archive have separate
filenames, preserving the original installation instructions and files.

## Download and run v7.0.1

Download the model, its matching draft, the embedding-table files, the
matching vision projector, and the complete runtime source. v5.0 is a normal GGUF download; no file assembly is
needed. Existing verified draft and `ple/` files can be reused.

```bash
python3 -m venv .venv-hf
.venv-hf/bin/pip install --upgrade huggingface_hub
.venv-hf/bin/hf download jcbtc/Qwen3.8-Flash-CIRU-STRIX-Orca \
  --revision v7.0.1 \
  Qwen3.8-Flash-CIRU-STRIX-Orca-v5.0.gguf \
  mtp/Qwen3.8-Flash-CIRU-STRIX-Orca-MTP-Q8_0.gguf \
  ple/ple.payload.bin ple/ple.manifest.json ple/ple.scale.bf16 \
  vision/mmproj-Qwen3.8-Flash-Orca-F16.mmproj \
  source-tree-orca-v7.0.1.tar.gz run-server-v7.0.1.sh INSTALL.md CONCURRENCY.md checksums-v7.0.1.sha256 \
  --local-dir ./orca-model
cd orca-model
sha256sum -c checksums-v7.0.1.sha256
```

On Ubuntu/Debian, install `python3-venv` first if `venv` is unavailable.
Follow **[INSTALL.md](INSTALL.md)** to build the included source and matching
AMD runtime, start the server, and send a chat or tool request. The guide
includes driver checks, the pinned SDK/runtime dependencies, context and
memory settings, thinking controls, and troubleshooting. A new installation
does not require the earlier CIRU package or an unpublished GitHub tag.

Use 128 GiB unified memory and fast local NVMe for the measured settings.
The required model files take about 120 GiB; allow additional space for the
SDK and build. The default server is local at `http://127.0.0.1:8080`, with
one slot, 262,144-token context, F16 attention cache, 16,384-token batches and 8,192-token microbatches,
and Orca MTP depth four. The matching build was measured on NixOS; the
Ubuntu/Debian guide is a source-build route, not a claim of measured equal
speed on every distribution.

The download includes the matching vision projector, and the v7.0.1
launcher enables it by default. Text benchmarks do not measure image handling.
See [vision/README.md](vision/README.md) for the separate image test scope.

## Historical Orca results

These results use the original Orca weights and earlier runtimes. They were
**not rerun on v5.0**, and the different task selections and settings prevent
a direct speed comparison with the deep-context v5.0 measurements above.

| Release | Test | Recorded result |
| --- | --- | --- |
| v3 | HumanEval 0–19 | 20/20 base and 20/20 extended |
| v4.3 | HermesAgent 20, two passes | Mean scores 92.5 / 98.5 out of 100; 17/20 / 19/20 full-score tasks |
| v4.4 | HumanEval 0–9, thinking off | 10/10 base and 10/10 extended; 61.57 pooled generation tok/s |
| v4.4 | HermesAgent 20, one pass | Mean 95.25/100; 18/20 full-score tasks |

The historical Hermes scorer missed some instruction-following failures,
including storing a prohibited instruction outside the file it checked.
An earlier trace also retried a deployment after permission was denied.
The scores therefore need to be read alongside the trace review. See the
[benchmark history and limitations](BENCHMARKS-v5.md#historical-task-results)
and the [original v4.4.1 model card](https://huggingface.co/jcbtc/Qwen3.8-Flash-CIRU-STRIX-Orca/blob/8a40c7e9d72f73eb20b802ed26a7ce92c1f351a5/README.md).

## Source and credits

The source checkpoint is
[OrcaRouter's Qwen3.8 Flash at revision 8336e613](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored/tree/8336e613ea508b13c2159bd0f68965d97a606b95).
[Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) made the base model.
CIRU/Crown (`jcbtc`, `ciru-ai`) converted the Orca checkpoint, fitted the
compact expert weights, built the native runtime, and measured this package.
The runtime builds on [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp),
[pwilkin's Strix Halo work](https://github.com/pwilkin/strix-halo),
[Halogen](https://github.com/peonist-ai/halogen-flash-server), and
[Gufo](https://github.com/gufo-org/gufo). Its long-context implementation
also incorporates ideas from [HaloBox](https://github.com/halo-box/strix-llama.cpp).
AMD provides ROCm/TheRock. See the source archive's notices for
licenses and contributor provenance, and this package's
[NOTICE.md](NOTICE.md). This community release is independent
of Qwen, OrcaRouter, and AMD.

The upstream describes its checkpoint as refusal-removed. This package
retains that provenance and does not add a safety alignment layer. Consult
the [upstream model card](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)
for intended research use. The source checkpoint's
[Qwen Community License](LICENSE) is preserved.
