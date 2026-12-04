---
license: mit
base_model:
  - ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - qwen3_5_moe
  - strix-halo
  - rocm
  - speculative-decoding
  - mtp
---

<p align="center">
  <img src="docs/lockup.svg" alt="Peregrine" width="640">
</p>

# Peregrine v2 (`Ornith-1.5-35B-A3B` Hybrid GGUF)

`Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf` (`23.75 GiB`) is a precision-split hybrid export of `ornith-ai/Ornith-1.5-35B-A3B` (`Qwen3.5-35B-A3B` hybrid Gated DeltaNet + MoE) built for AMD Strix Halo (`Ryzen AI Max+ 395`, `Radeon 8060S`, `gfx1151`) with zero model training.

**Engine & Setup Repository**: [github.com/obselate/Peregrine-Engine](https://github.com/obselate/Peregrine-Engine)

## What Is Inside This GGUF

| Tensor Group | Format | Share of Size | Notes |
|---|---|---:|---|
| Embeddings, `lm_head`, Attention, Gated DeltaNet, routers, shared experts, norms | `Q8_0` / `F32` | `~2.2 GiB` | Preserves exact top-8 routing and attention fidelity |
| Routed MoE experts (`41 layers x 3` tensors, 256 experts/layer) | `Q5_0` (from BF16) | `~21.5 GiB` | Quantized directly from vendor BF16 safetensors (no double quantization) |
| Resident MTP draft head (`blk.40.nextn.draft_head`, `65,536` empirical rows) | `Q4_0` | `~0.08 GiB` | Draft-only proposal head verified against full `Q8_0` `output.weight` |

- **Fidelity**: `0.0093` mean KLD vs GPU `Q8_0` (`99.08%` token probability retention on a 260-position forward-KL gate).
- **Footprint**: `23.75 GiB` (`37%` smaller than vendor `Q8_0` `35.28 GiB`), leaving room for `262,144` context (`~5.0 GiB` KV cache across the 10 full-attention layers) on 32 GB to 128 GB Strix Halo systems.

## Engine Requirement

This GGUF requires the **Peregrine v2 ROCm/HIP engine** ([obselate/Peregrine-Engine](https://github.com/obselate/Peregrine-Engine), patched `strix-llama.cpp`), not stock `llama.cpp`, for:

1. `GGML_OP_MOE_FFN_EXACT` fused `Q5_0` routed-expert kernels and fused RDNA 3.5 GDN/Attention decode ops.
2. Resident `blk.40.nextn.draft_head` + `nextn.draft_ids` speculative MTP3 drafting (`--spec-draft-mtp-vocab -1 --spec-draft-sampling probabilistic`).
3. Zero-distortion C++ 8-gram repeat guard (`common_reasoning_repeat`).

```bash
git clone https://github.com/obselate/Peregrine-Engine.git
cd Peregrine-Engine
engine/build.sh && models/make.sh
serve/install.sh && systemctl --user start peregrine
```

## Strix Halo Benchmarks (`gfx1151`, 128 GB LPDDR5X)

<p align="center">
  <img src="docs/assets/peregrine-v2-radar@2x.png" alt="Peregrine v2 Strix Halo Radar Chart" width="760">
</p>

| Model | Size | Coding Mean | 1k Cold Decode | 64k Cold Decode | 1k TTFT | SWE-bench Verified (13-task) |
|---|---:|---:|---:|---:|---:|---:|
| **Peregrine v2 (`Q5_0-exps` MTP3)** | **`23.75 GiB`** | **`109.3 tok/s` (`121.1` peak)** | **`98.6 tok/s`** | **`54.7 tok/s`** | **`468 ms`** | **`8 / 13` (`61.5%`, `3.65h` solve)** |
| Stock `Ornith-1.5-35B-A3B` (`Q8_0` AR) | `35.28 GiB` | `50.2 tok/s` | `48.0 tok/s` | `39.0 tok/s` | `464 ms` | `9 / 13` (`69.2%`, `10.2h`) |
| `Qwen3.5-35B-A3B` (`UD-Q4_K_XL` AR) | `20.71 GiB` | `59.2 tok/s` | `58.7 tok/s` | `44.4 tok/s` | `413 ms` | - |
| `Qwen3.8-27B` Dense (`Q4_K_XL` MTP) | `16.45 GiB` | `29.3 tok/s` | `25.0 tok/s` | `18.0 tok/s` | `2.45 s` | - |

<p align="center">
  <img src="docs/assets/peregrine-breakdown-infographic@2x.png" alt="Peregrine v2 Breakdown Infographic" width="760">
</p>

## Recommended `llama-server` Flags

```bash
llama-server \
  -m Ornith-1.5-35B-peregrine-v2-Q5_0-exps.gguf \
  -a peregrine \
  -ngl 99 -fa on -c 262144 -np 1 -b 2048 -ub 2048 -t 8 \
  --cache-ram 8192 \
  --host 127.0.0.1 --port 8087 \
  --jinja \
  --temp 0.6 --top-p 0.95 --top-k 20 \
  --reasoning-budget-enable \
  --reasoning-budget 2048 \
  --reasoning-budget-soft-ratio 0.65 \
  --reasoning-budget-soft-message "\n[Thinking budget nearly used. Wrap up analysis and emit tool calls now.]\n" \
  --reasoning-budget-grace-tokens 64 \
  --reasoning-budget-intro-message "" \
  --reasoning-budget-message "\nThinking budget reached. Acting now.</think>\n\n" \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-mtp-vocab -1 \
  --spec-draft-sampling probabilistic --spec-n-rs-seq 3
```

Do not enable `--dry-*` flags when serving code or agent workloads. `llama.cpp` DRY penalizes exact identifier sequences copied from the prompt and corrupts TypeScript/Python signatures. The built-in 8-gram C++ repeat guard stops degenerate loops with zero distortion.

## License

MIT, matching `ornith-ai/Ornith-1.5-35B-A3B`.
