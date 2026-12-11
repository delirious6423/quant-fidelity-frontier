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

Native EXL3 quantization of [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) compressed **3.36×** from **306 GiB** down to **91.02 GiB** — including **lossless FP16 vision** and **3-bit MTP**, built to run at **37.6–48.2 tok/s** with up to **384K context (`0 B` swap)** on a single **NVIDIA DGX Spark (GB10, 128 GB unified RAM)** (or any 96–128 GB multi-GPU rig).

## What's Inside (`91.02 GiB`, `2.32 bpw` avg)

- **Dense layers (`L0–L2`), all attention, `shared_experts`, and `lm_head`:** `6-bit` (`lm_head` **41.4 dB** SQNR)
- **10 critical MoE layers (`L3–L5, L15, L18, L22, L26, L30, L43, L44`):** `3-bit` (**40.9 dB** mean SQNR)
- **Remaining 32 MoE layers:** `2-bit` (**37.1 dB** mean SQNR)
- **MTP (`L45`):** `3-bit` · **Embeddings:** Lossless `BF16` · **Vision tower:** Lossless `FP16` (`347` tensors)
- **All 45 decoder layers:** **`38.69 dB`** mean SQNR (**`99.81%`** mean cosine similarity)
- **Drop-in integer EXL3 (`2/3/6-bit`, `mul1` codebook)** — works directly with stock ExLlamaV3 (and `vllm-exl3 >= 0.3.2` via its zero-weight-edit stream adapter).

## Single DGX Spark (GB10) Verified Benchmarks (v2 — GB10 Bit-Exact Kernel Suite)

Measured on 1× NVIDIA DGX Spark (`GB10 sm_121a`, `48` SMs, `24 MiB` L2, `128 GB` unified LPDDR5X at `221.1 GB/s` copy BW) running ExLlamaV3 `1.7.0` with bit-exact GB10 kernel patches (`scan_body_128` `v_split=1` + `bt==0` race fix, fused `gdn_ba_gemv_3x`, fused `gdn_lowrank_gemv_f_2x`, `hc_apply_partials_mr` for `R>=8`, unified-memory `RecurrentCache` device pool `EXL3_RECURRENT_DEVICE_POOL=1`, `max_chunk_size=4096`), lossless FP16 MLA KV cache, 3-bit MTP (`k=3`), `BC_SAM` hybrid suffix drafting (`hybrid_draft_tokens=4`), confidence-gated dynamic drafting (`draft_confidence=0.40`), L2-resident `SparseHead(2048)` (`16.8 MiB < 24 MiB` GB10 L2, `23.8 us` = `85.8×` faster than full 6-bit `lm_head`), and Cortex-X925 P-core pinning (`taskset -c 5-9`):

- **DRAM Roofline Efficiency:** **`76.26 ms/step`** vs `73.7 ms` physical GB10 bandwidth roofline (**`96.6%` of hardware roofline!**).

### Standard 4-Workload Decode (400 Tokens Each) & Agentic Refactoring

| Workload | Greedy (`T=0`) | Official Sampled (`T=1.0, top_p=0.95`) | Notes |
|---|---:|---:|---|
| **4-Workload Mean** | **`37.58 tok/s`** | **`34.34 tok/s`** | `+18.1%` over stock ExLlamaV3, `+35.8%` over GGUF |
| Structured Sequence | **`48.24 tok/s`** | **`44.75 tok/s`** | Peak single-stream decode |
| Agentic Code Refactoring (`cache_mgr.py`, 384t) | **`45.44 tok/s`** | — | `BC_SAM` hybrid suffix-automaton drafting |
| Math Derivation | **`35.85 tok/s`** | **`33.69 tok/s`** | Exact math verified (`17^3 + 29*14 = 5319`) |
| Production Python Code (SSE parser + tests) | **`34.43 tok/s`** | **`32.74 tok/s`** | Executable Python verified (`code_exec=True`) |
| Technical Prose | **`31.78 tok/s`** | **`26.17 tok/s`** | Confidence-gated dynamic MTP (`draft_confidence=0.40`) |
| Vision (Lossless FP16, 347 tensors) | **`29.09 tok/s`** | — | Accurate multimodal understanding (`vision=True`) |

### True Cold Context Scaling & Needle Recall (1K → 32K, Unique Prefixes `cached=0`)

| Context | True Cold Prefill (`cached=0`) | Decode (`k=3` MTP) | Needle Recall |
|---:|---:|---:|---:|
| 1K | `467.4 tok/s` | `30.22 tok/s` | PASS |
| 4K | `704.5 tok/s` | `26.48 tok/s` | PASS |
| 8K | `742.5 tok/s` (`774.6` peak) | `26.82 tok/s` | PASS |
| 16K | `783.0 tok/s` | `29.73 tok/s` | PASS |
| 16K Turn-2 Cached (`99.91%` hit) | **`669.6 ms` TTFT** | `30.05 tok/s` | Unified-memory checkpoint restore |
| 32K | **`807.8 tok/s`** | **`36.05 tok/s`** | PASS (**5/5**) |

- **Load time:** `36.5 s` (text + 3-bit MTP + lossless FP16 vision)
- **384K Context Memory Footprint (`MAX_NUM_TOKENS=393216`):** `98.73 GiB` CUDA alloc (`104.98 GiB` total budget <= `MemoryHigh=108G`, **`0 B` swap**)
- **Multi-agent batched throughput (`draft_max_rows=16`):** **`40.18 agg tok/s`** (`bsz=2`, `20.09/req`), **`53.39 agg tok/s`** (`bsz=4`, `13.35/req`)

### Comparison vs Prior Single-Spark Baselines

| Engine / Quant | Size | Context | Decode (4-Workload Mean / Peak) |
|---|---:|---:|---:|
| Old EXL3 Pure-K2 vLLM lane (`MTP k=2`) | `91.02 GiB` | `64K` | `15.96 tok/s` |
| Old GGUF llama.cpp (`UD-IQ2_XXS`, `MTP n=2`) | `95.93 GiB` | `8K` | `27.67 tok/s` |
| Unpatched ExLlamaV3 (this quant, `k=3, sdh=16K`) | `91.02 GiB` | `36K` | `31.81 tok/s` (`41.44` peak) |
| **Patched ExLlamaV3 GB10 v2 (this quant)** | **`91.02 GiB`** | **`384K`** | **`37.58 tok/s` mean · `45.44` agentic edit · `48.24` peak** |

## Quick Start (ExLlamaV3 + GB10 Optimal Settings)

Recommended environment variables on NVIDIA DGX Spark (GB10):

```bash
export EXL3_HC_FOLD=1
export EXL3_INT8_GEMV=0
export EXL3_MOE_SHARED_COOP=0
export EXL3_MOE_FUSED_DET=1
export EXL3_RECURRENT_DEVICE_POOL=1   # Eliminates synchronous pageable DtoH prefill stalls on GB10 unified RAM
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
    max_chunk_size=4096,              # Halves MoE expert weight reloads during prefill
    num_draft_tokens=3,               # GB10 MoE coupon-collector Pareto optimum
    hybrid_draft_tokens=4,            # C++ suffix automaton (BC_SAM) for code edits / repetition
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
HOST=0.0.0.0 PORT=8000 MAX_NUM_TOKENS=393216 MAX_CHUNK_SIZE=4096   DRAFT_TOKENS=3 HYBRID_DRAFT_TOKENS=4 DYNAMIC_DRAFT=1 DRAFT_CONFIDENCE=0.40   SPARSE_DRAFT_HEAD=2048 RECURRENT_CACHE_MB=1024 IMAGE_CACHE_MB=256 ENABLE_VISION=1   ./scripts/run_exl3_spark.sh
```

## vLLM Compatibility Note (`vllm-exl3 >= 0.3.2`)

This checkpoint uses stock ExLlamaV3 `mul1` integer EXL3 tensors (`qkv_proj.trellis`, 6-bit `lm_head.trellis`, 3-bit `eh_proj.trellis`) with **no safetensors modifications required**. Native patched ExLlamaV3 is the fastest single-Spark engine (`37.58 mean / 45.44 edit / 48.24 peak`); if you run vLLM, use `vllm-exl3 >= 0.3.2`, which adds `mul1` MoE support, `ParallelLMHead` EXL3 routing, safe default `VLLM_EXL3_MOE_KERNEL=exllamav3`, and the zero-weight-edit `Glm5Next` stream adapter.
