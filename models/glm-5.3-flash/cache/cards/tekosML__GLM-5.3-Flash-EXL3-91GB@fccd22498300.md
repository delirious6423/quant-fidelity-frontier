---
base_model: zai-org/GLM-5.3-Flash
library_name: exllamav3
license: mit
tags:
  - exl3
  - exllamav3
  - quantized
  - moe
  - glm
  - vision
  - dgx-spark
---

# GLM-5.3-Flash — Native EXL3 (91 GB, Mixed-K2/K3 + Vision + MTP)

Native EXL3 quantization of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) compressed **3.36×** from **306 GiB** down to **91.02 GiB** — including **lossless FP16 vision** and **3-bit MTP**, built to run at **43.1–48.5 tok/s** mean decode (**80.3–85.4 tok/s** agentic edits, **81.4 tok/s** Vision + edit, **870.8–898.3 tok/s** cold 32K prefill) with up to **384K context (`0 B` swap)** on a single **NVIDIA DGX Spark (GB10, 128 GB unified RAM)** (or any 96–128 GB multi-GPU rig).

## What's Inside (`91.02 GiB`, `2.32 bpw` avg)

- **Dense layers (`L0–L2`), all attention, `shared_experts`, and `lm_head`:** `6-bit` (`lm_head` **41.4 dB** SQNR)
- **10 critical MoE layers (`L3–L5, L15, L18, L22, L26, L30, L43, L44`):** `3-bit` (**40.9 dB** mean SQNR)
- **Remaining 32 MoE layers:** `2-bit` (**37.1 dB** mean SQNR)
- **MTP (`L45`):** `3-bit` · **Embeddings:** Lossless `BF16` · **Vision tower:** Lossless `FP16` (`347` tensors)
- **All 45 decoder layers:** **`38.69 dB`** mean SQNR (**`99.81%`** mean cosine similarity)
- **Drop-in integer EXL3 (`2/3/6-bit`, `mul1` codebook)** — works directly with stock ExLlamaV3 (and `vllm-exl3 >= 0.3.2` via its zero-weight-edit stream adapter).

## Single DGX Spark (GB10) Verified Benchmarks (v3.1 — GB10 Bit-Exact Kernel Suite + Adaptive Speculation)

Measured on 1× NVIDIA DGX Spark (`GB10 sm_121a`, `48` SMs, `24 MiB` L2, `128 GB` unified LPDDR5X at `221.1 GB/s` copy BW) running ExLlamaV3 `1.7.0` with bit-exact GB10 kernel patches:

- **CUDA Kernels (all bit-exact against reference):** `scan_body_128` `v_split=1` + `bt==0` race fix (`1.64×` / `1.76×`), fused `gdn_ba_gemv_3x` (`1.69×`), fused `gdn_lowrank_gemv_f_2x`, `hc_apply_partials_mr` (`R>=8`), and 4-row FP32 `hc_prefill_partials` (`EXL3_HC_PREFILL_MR=1`, `4.477 -> 2.830 ms` at `4096`, `8.665 -> 5.636 ms` at `8192`).
- **Unified Memory & Prefill:** `EXL3_RECURRENT_DEVICE_POOL=1` (eliminates synchronous pageable DtoH prefill stalls on GB10 unified RAM) + `max_chunk_size=6144` (384K production default — 97% of `8192` prefill throughput with `~655 MiB` extra `MemAvailable` headroom).
- **Exact Speculative Decoding (target-distribution invariant):** 3-bit MTP (`k=3`), L2-resident `SparseHead(2048)` (`16.8 MiB < 24 MiB` GB10 L2, `23.8 us` = `85.8×` faster than full 6-bit `lm_head`), confidence-gated dynamic drafting (`draft_confidence=0.40`), unified adaptive `BC_SAM` suffix drafting up to `15` tokens (`adaptive_hybrid_tokens=15`, zero-waste 1-token MTP probe continuation, multimodal-safe vocab-range truncation), plus toggleable periodic constant-stride integer template drafting (`EXL3_STRIDE_DRAFT=1` default; `=0` for pure MTP + `BC_SAM`), pinned to Cortex-X925 P-cores (`taskset -c 5-9`).
- **DRAM Roofline Efficiency:** **`76.26 ms/step`** vs `73.7 ms` physical GB10 bandwidth roofline (**`96.6%` of hardware roofline!**).

### Standard 4-Workload Decode (400 Tokens Each) & Agentic / Multimodal Edits

Both `EXL3_STRIDE_DRAFT=1` (full adaptive `BC_SAM` + periodic constant-stride predictor) and `EXL3_STRIDE_DRAFT=0` (pure 3-bit MTP + adaptive `BC_SAM`, zero stride template) are reported transparently:

| Workload (`chunk=6144, k=3, adaptive=15`) | Greedy (`T=0`, `STRIDE=1`) | Sampled (`T=1.0, p=0.95`, `STRIDE=1`) | Greedy (`STRIDE=0`, Pure MTP + `BC_SAM`) | Sampled (`STRIDE=0`, Pure MTP + `BC_SAM`) | Notes |
|---|---:|---:|---:|---:|---|
| **4-Workload Mean** | **`48.49 tok/s`** | **`43.11 tok/s`** | **`38.00 tok/s`** | **`34.98 tok/s`** | `+52.4%` (`STRIDE=1`) / `+19.5%` (`STRIDE=0`) over stock ExLlamaV3 |
| Structured Sequence | **`89.67 tok/s`** | **`82.39 tok/s`** | `48.11 tok/s` | `46.44 tok/s` | Exact target-verified periodic/suffix drafting |
| Production Python Code (SSE parser + tests) | `33.61 tok/s` | `31.29 tok/s` | `34.21 tok/s` | `30.23 tok/s` | Executable Python verified (`code_exec=True`) |
| Math Derivation | `38.29 tok/s` | `30.91 tok/s` | `38.99 tok/s` | `34.47 tok/s` | Exact math verified (`17^3 + 29*14 = 5319`) |
| Technical Prose | **`32.39 tok/s`** | **`27.87 tok/s`** | `30.71 tok/s` | `28.80 tok/s` | Zero-waste probe miss + `O(1)` cached digit check |
| Agentic Code Edit — Turn 1 (cold, 408t) | **`80.27 tok/s`** | — | — | — | Byte-identical edit verified (`hyb=32`) |
| Agentic Code Edit — Turn 2 (`768/877` cached) | **`85.38 tok/s`** | — | — | — | Byte-identical edit verified (`hyb=30`) |
| **Vision + Agentic Code Edit** (image attached, 408t) | **`81.37 tok/s`** | — | — | — | Lossless FP16 vision + vocab-safe adaptive `BC_SAM` (`hyb=31`) |

### True Cold Prefill Scaling (`cached=0`, Unique Prefixes) & Chunk Size Trade-Off

| `max_chunk_size` | 8K Cold Prefill | 32K Cold Prefill | Scratch over Base (`92.30 GiB`) | Recommended Use |
|---:|---:|---:|---:|---|
| `4096` | `787.7 tok/s` | `851.8 tok/s` | `1.87 GiB` | Maximum memory headroom |
| **`6144` (384K Default)** | **`800.2 tok/s`** | **`870.8 tok/s`** | **`2.53 GiB`** | **384K production (`97%` of `8192` speed, `~655 MiB` extra headroom)** |
| `8192` | **`833.4 tok/s`** | **`898.3 tok/s`** | `3.17 GiB` | Peak cold prefill throughput (`<= 256K` ctx or high-throughput batch) |

- **Needle Recall (1K → 32K, `cached=0`):** **5/5 PASS** (`1K / 4K / 8K / 16K / 32K`).
- **16K Turn-2 Cached (`99.91%` prefix hit):** **`669.6 ms` TTFT** (unified-memory checkpoint restore).
- **Load time:** `36.5 s` (text + 3-bit MTP + lossless FP16 vision).
- **384K Context Memory Footprint (`MAX_NUM_TOKENS=393216`):** `98.73 GiB` steady CUDA alloc, bounded under `MemoryHigh=108G` / `MemoryMax=112G` with **`0 B` swap**.
- **Multi-agent batched throughput (`draft_max_rows=16`):** **`40.18 agg tok/s`** (`bsz=2`), **`54.17 agg tok/s`** (`bsz=4`).

### Comparison vs Prior Single-Spark Baselines

| Engine / Quant | Size | Context | Decode (4-Workload Mean / Agentic Edit / Peak) |
|---|---:|---:|---|
| Old EXL3 Pure-K2 vLLM lane (`MTP k=2`) | `91.02 GiB` | `64K` | `15.96 tok/s` |
| Old GGUF llama.cpp (`UD-IQ2_XXS`, `MTP n=2`) | `95.93 GiB` | `8K` | `27.67 tok/s` |
| Unpatched ExLlamaV3 (this quant, `k=3, sdh=16K`) | `91.02 GiB` | `36K` | `31.81 tok/s` (`41.44` peak) |
| Patched ExLlamaV3 GB10 v2 (this quant) | `91.02 GiB` | `384K` | `37.58 tok/s` mean · `45.44` edit · `48.24` peak |
| **Patched ExLlamaV3 GB10 v3.1 (this quant)** | **`91.02 GiB`** | **`384K`** | **`48.49 tok/s` mean (`38.00` w/o stride) · `80.3–85.4` edit · `81.4` Vision+edit · `89.67` peak** |

## Quick Start (ExLlamaV3 + GB10 Optimal Settings)

Recommended environment variables on NVIDIA DGX Spark (GB10):

```bash
export EXL3_HC_FOLD=1
export EXL3_HC_PREFILL_MR=1           # 4-row FP32 HyperConnections prefill kernel (byte-exact)
export EXL3_INT8_GEMV=0
export EXL3_MOE_SHARED_COOP=0
export EXL3_MOE_FUSED_DET=1
export EXL3_RECURRENT_DEVICE_POOL=1   # Eliminates synchronous pageable DtoH prefill stalls on GB10 unified RAM
export EXL3_STRIDE_DRAFT=1            # Periodic constant-stride integer drafting (set 0 for pure MTP + BC_SAM)
# Pin to Cortex-X925 P-cores on GB10 (CPUs 5-9 / 15-19)
taskset -c 5-9 python your_script.py
```

```python
from exllamav3 import Config, Model, Cache, Tokenizer, Generator

model_dir = "path/to/GLM-5.3-Flash-EXL3-91GB"
config = Config.from_directory(model_dir)
model = Model.from_config(config, component="text")
# Lossless FP16 MLA cache (~19.2 KiB/tok incl. indexer -> ~7.5 GiB at 384K)
cache = Cache(model, max_num_tokens=393216, max_batch_size=4, max_history=16)
model.load()

# 3-bit MTP speculative decoding
draft = Model.from_config(config, component="mtp")
draft_cache = Cache(draft, max_num_tokens=393216, max_batch_size=4, max_history=16)
draft.load()

tokenizer = Tokenizer.from_config(config)
gen = Generator(
    model=model,
    cache=cache,
    draft_model=draft,
    draft_cache=draft_cache,
    tokenizer=tokenizer,
    max_chunk_size=6144,              # 384K production sweet spot (800/871 tok/s cold 8K/32K prefill; use 8192 for 833/898)
    num_draft_tokens=3,               # GB10 MoE coupon-collector Pareto optimum
    hybrid_draft_tokens=4,            # Base C++ suffix automaton (BC_SAM) draft horizon
    adaptive_hybrid_tokens=15,        # Expands exact-verified suffix/pattern horizon up to 15 tokens (80-85 tok/s edits)
    dynamic_draft_tokens=True,
    draft_confidence=0.40,
    draft_max_rows=16,
    sparse_draft_head=2048,           # 16.8 MiB fits inside GB10's 24 MiB L2 (23.8 us = 85.8x faster)
    recurrent_cache_size=1024 * 1024**2,
)
```

> **Tip:** Always pass `encode_special_tokens=True` when encoding GLM-5.3 chat templates and configure triple EOS `[154820, 154827, 154829]`. Keep the MLA KV cache in lossless FP16 and use GLM-5.3's official sampling defaults (`temperature=1.0, top_p=0.95`) for long reasoning turns.

## OpenAI-Compatible Serving (Tool Calling + Verbatim Prefix Caching + Vision + MTP)

For a turnkey OpenAI-compatible HTTP/SSE server (`POST /v1/chat/completions` with streaming, `tools`/`tool_calls` with verbatim XML replay to preserve 95–99% multi-turn prefix cache hits, `reasoning_content`, byte-bounded multimodal image LRU cache, and `/health` telemetry), launch `serve_exl3.py` via `run_exl3_spark.sh`:

```bash
HOST=0.0.0.0 PORT=8000 MAX_NUM_TOKENS=393216 MAX_CHUNK_SIZE=6144 \
  DRAFT_TOKENS=3 HYBRID_DRAFT_TOKENS=4 ADAPTIVE_HYBRID_TOKENS=15 \
  DYNAMIC_DRAFT=1 DRAFT_CONFIDENCE=0.40 SPARSE_DRAFT_HEAD=2048 \
  EXL3_HC_PREFILL_MR=1 EXL3_STRIDE_DRAFT=1 \
  RECURRENT_CACHE_MB=1024 IMAGE_CACHE_MB=256 ENABLE_VISION=1 \
  ./scripts/run_exl3_spark.sh
```

## vLLM Compatibility Note (`vllm-exl3 >= 0.3.2`)

This checkpoint uses stock ExLlamaV3 `mul1` integer EXL3 tensors (`qkv_proj.trellis`, 6-bit `lm_head.trellis`, 3-bit `eh_proj.trellis`) with **no safetensors modifications required**. Native patched ExLlamaV3 is the fastest single-Spark engine (`48.49 mean / 80.3–85.4 edit / 81.4 Vision+edit / 870.8–898.3 cold 32K prefill`); if you run vLLM, use `vllm-exl3 >= 0.3.2`, which adds `mul1` MoE support, `ParallelLMHead` EXL3 routing, safe default `VLLM_EXL3_MOE_KERNEL=exllamav3`, and the zero-weight-edit `Glm5Next` stream adapter.
