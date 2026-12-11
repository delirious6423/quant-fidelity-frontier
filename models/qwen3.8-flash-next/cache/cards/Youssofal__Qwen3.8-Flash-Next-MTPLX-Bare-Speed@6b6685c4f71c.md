---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
library_name: mtplx
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- mlx
- apple-silicon
- macos
- speculative-decoding
- multi-token-prediction
- vision
- image-text-to-text
- qwen
- qwen3.8-flash-next
- moe
- mtp
- mtplx
- local-ai
- chat
- coding
- qwen3.8
- qwen3-8
- qwen-3.8
- local-llm
- llm
- 4-bit
- bf16
- m5
- m5-max
- m5-ultra
- m4
- m3
- macbook-pro
- mac-studio
- claude-code
- codex
- opencode
- pi
- hermes
- flash-next
- qwen3-8-flash-next
- qwen4
- 125b
---

**[MTPLX](https://mtplx.com) is the fastest way to run Qwen 3.8 Flash-Next locally on a Mac.**

# Qwen 3.8 Flash-Next Bare Speed

**Flat 4-bit body, full BF16 vision intact, and native multi-token prediction in compiled Metal. Our fastest Flash-Next build for 96 GB to 512 GB Macs.**

Qwen 3.8 Flash-Next (125B-A6B) is Qwen's 125B hybrid Mixture-of-Experts preview of the Qwen 4 architecture: 6 billion active parameters per token, Gated DeltaNet linear attention, Qwen Sparse Attention, a 51B-parameter n-gram memory table, a built-in multi-token prediction (MTP) draft head, a 262,144-token context window, and a full BF16 vision tower. Running on [MTPLX 3.0](https://mtplx.com), speculative draft, verify, and commit rounds execute natively in Metal with up to 30.1% lower full-chip energy use and exact probability-ratio acceptance at any temperature.

**Bare Speed** is the lightest, quickest Flash-Next build: 106.3 GB total download, with about 74.3 GB of weights plus the 32.0 GB n-gram table. On 96 GB and 128 GB Macs, the n-gram table streams automatically from SSD with a small hot cache, keeping peak serving memory around 80.0 GiB with zero out-of-memory errors. On 192 GB to 512 GB Macs (such as Mac Studio), MTPLX automatically pins the n-gram table into GPU memory.

- Want higher precision with 8-bit attention on 128 GB+ Macs? Pick [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed).
- Want full 8-bit weights on 256 GB or 512 GB Macs? Pick [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality).

## Speed on MTPLX 3.0

All runs use Qwen 3.8 Flash-Next's official sampling contract (temperature 1.0, top-p 0.95, top-k 20, plus greedy `T=0.0` where noted), exact Mac app defaults, cold prompts (`cached=0`), full-chip energy telemetry, and uncapped coding prompts (zero `max_tokens` limits). Existing MTPLX 2.13.x packs gain every V3 speedup automatically without re-downloading.

### Apple M5 Ultra (80-core GPU, 512 GB, thermal pressure Nominal)

| Pack (Qwen 3.8 Flash-Next 125B BF16) | Mode | Uncapped Coding Decode (vs 2.13.3) | 4K Multi-Turn Code | Warm 4K / 16K Prefill (TTFT) | Full-Chip Energy |
|---|---|---:|---:|---|---:|
| **Bare Speed 4-bit (this pack)** | Default Lossless MTP (`T=1.0`) | **149.3 tok/s** (1.34x, 74.8K tok) | 128.8 tok/s (1.42x) | 5,346 (0.90 s) / 5,545 tok/s (3.00 s) | 0.440 J/tok |
| **Bare Speed 4-bit (this pack)** | Default Lossless MTP (`T=0.0`) | **155.6 tok/s** (62.9K tok) | - | 737 tok/s short (0.24 s) | 0.421 J/tok |
| **Bare Speed 4-bit (this pack)** | S-Mode (opt-in, `T=1.0`) | **155.5 tok/s** (1.40x, 53.3K tok) | 137.3 tok/s (1.52x) | 5,323 tok/s (0.92 s) | 0.415 J/tok |

On M5 Ultra, MTPLX 3.0 also cuts verify launches by 41% (936 vs 1,579) and runs single-chunk 16K dual-die prefill.

### Apple M5 Max (40-core GPU, 128 GB, Auto SSD N-Gram)

| Workload (Bare Speed 4-bit BF16, Lossless MTP, `T=1.0`) | MTPLX 2.13.3 | MTPLX 3.0.0 | Improvement |
|---|---:|---:|---|

## What we did to the model

- **Flat 4-bit body (group size 64):** Every routed MoE expert and dense projection is quantized to 4-bit affine with 64-weight groups for peak throughput and the lowest memory footprint in the Flash-Next lineup.
- **16-bit structural weights and native MTP head:** Linear-attention recurrence and convolution parameters, norms, the Qwen Sparse Attention indexer, and the native MTP speculative draft head (1.67 GB) remain in 16-bit precision.
- **Full vision preserved:** The full vision tower (0.90 GB) stays untouched in BF16 so screenshots, diagrams, and photos work without stripped vision layers.
- **Adaptive 32 GB n-gram sidecar:** The 51B n-gram table ships separately in `ngram-table.safetensors` (32.0 GB). MTPLX streams it from SSD on 96 GB and 128 GB Macs (`256 MB` default hot cache on 128 GB, 80.0 GiB measured peak footprint) and automatically pins it in GPU memory on 192 GB to 512 GB Macs.

| Spec | Value |
|---|---|
| Total download | 106.3 GB (includes 32.0 GB n-gram table) |
| Weights in memory (n-gram streamed from SSD) | ~74.3 GB (71.74 GB body + 0.90 GB vision + 1.67 GB MTP) |
| Measured peak footprint on 128 GB Mac | 80.0 GiB (zero OOM errors) |
| Recommended Macs | 128 GB to 512 GB (fits tightly on 96 GB; 192 GB+ pins n-gram in GPU RAM) |
| Vision tower | Full BF16 |
| Context window | 262,144 tokens |
| Speculative decoding | Native MTP (adaptive depth, ceiling 3, exact probability-ratio acceptance) |
| Official sampling | temperature 1.0, top-p 0.95, top-k 20 |

## Quick start

**Mac app:** Download MTPLX 3.0 at [mtplx.com](https://mtplx.com), open it on any 96 GB to 512 GB Apple Silicon Mac, and pick **Qwen 3.8 Flash-Next Bare Speed**. Launch directly into Chat, Claude Code, Codex, OpenCode, Pi, Hermes, or DeepSeek Harness in one click.

**Command line:**

```bash
brew install youssofal/mtplx/mtplx      # or: pip install mtplx
mtplx pull Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed
mtplx start claude-code --model Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed
```

`mtplx start` also works with `codex`, `opencode`, `pi`, `hermes`, and `deepseek`. For any OpenAI or Anthropic API client on `http://127.0.0.1:8000`:

```bash
mtplx serve --model Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed
```

**Siblings:** [Optimized Speed](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed) (8-bit attention, recommended for 128 GB+ Macs), [Optimized Quality](https://huggingface.co/Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality) (full 8-bit body and MTP head, 170 GB download, for 256 GB and 512 GB Macs).

Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License; upstream model card preserved in this repo as `README-upstream-qwen.md`).
