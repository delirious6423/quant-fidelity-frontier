---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: atlas-ingine
tags:
- atlas-ingine
- qwen3.8
- qwen3_5
- quantization
- elastic-quantization
- nvfp4
- atlas3
- fp8
- cuda
- verified-ledger
---

# Qwen3.8-27B — `atlas-17g` (v2, for `atlas-ingine`)

## What We Cannot Say

- `certifies_zero_unknowns: false` — published digests, configs, and single-GPU numbers do not certify absence of quantization drift, loader failures, or deployment regressions.
- **No BF16 parity or downstream benchmarks:** The only parity figure is one 139-prompt-token / 32-position teacher-forced check against `nvidia/Qwen3.8-27B-NVFP4` (`24/32` top-1 agreement; `8/32` diverge), with no raw eval log or `atlas-ingine` commit SHA stored here. Drift vs BF16 `Qwen/Qwen3.8-27B`, free-running generation, reasoning/coding/long-context tasks (up to `max_position_embeddings: 262144`), and safety behavior are unmeasured in this repo.
- **No 24 GB GPU, 8K-context, or non-V100 measurements:** Every `atlas-17g` measurement was taken on one 32 GB V100 (`sm_70`, FP16 path) at 4K context (`15.97 GiB` peak VRAM). Fit, speed, and parity on 24 GB GPUs, `sm_86`/`sm_89`/`sm_120a` kernels, or `--max-ctx 8192` are unverified here.
- **Non-comparable pack-table baselines:** `atlas-17g` and `atlas-11g` were measured on V100 (`sm_70`, `19.42 GiB` peak baseline); `atlas-14g` was measured on RTX PRO 6000 (`sm_120a`, whose `6.02 GiB` savings imply a different baseline denominator).
- **Loader, metadata, and Omni-key limits:** Shards exclude `visual` and `mtp` tensors, yet `config.json` retains upstream `vision_config`, `language_model_only: false`, `mtp_num_hidden_layers: 1`, and a `modelopt` 4-bit/8-bit `quantization_config` that omits `ATLAS3` (`hf_quant_config.json` carries `ATLAS3`). Generic `transformers`/`vLLM`/`llama.cpp` loaders are unverified; Quick Start tracks moving `atlas-ingine` `main`; and Plato's Keys retention (`98.90%` Confirm-160 on `MiniMax-H3`, `YuE2-3B`, `Qwen3-TTS`) is unmeasured on `atlas-17g` in this repo.

## What We Can Falsify

| Claim | Binary Kill Condition | Status |
|---|---|---|
| The 4 `.safetensors` shards total `16,451,453,828` bytes and match sizes/SHA-256 digests in `atlas_elastic_manifest.json`, `SHA256SUMS` (19 listed files, excluding `SHA256SUMS` and `.gitattributes`), and `Atlas3DSS/atlas-ingine` `qwen38_manifest.cpp` (`qwen38_27b_atlas_17g_pin_spec`). | Any byte-size or SHA-256 mismatch across the 4 shards, `config.json`, `tokenizer.json`, `chat_template.jinja`, or `SHA256SUMS` (`SHA256SUMS` also hashes `README.md`, which must be refreshed after `README.md` edits). | *not yet falsified* |
| Weight shards are text-only (`1,848` tensors in `model.safetensors.index.json`; `0` `visual`/`vision`/`mtp` tensors) and `hf_quant_config.json` defines `402` quantized modules: `26` `NVFP4` (`group_size=16`: layers `0..3`, `60..63` MLPs + `embed_tokens` + `lm_head`), `168` `ATLAS3` (`group_size=16`: layers `4..59` MLPs), `208` `FP8` (all 64 layers' attention). | Any `visual`/`vision`/`mtp` tensor exists in `model.safetensors.index.json`, or `hf_quant_config.json` deviates from those counts, layer ranges, or algorithms. | *not yet falsified* |
| On V100-PCIE-32GB (`sm_70`) at 4K context under `atlas-ingine`, `atlas-17g` uses `15.33 GiB` weights / `15.97 GiB` peak VRAM (`5.48 s` load; `10.71` prefill / `8.42` decode tok/s) and finite NVFP4 teacher-forced parity (`KLD mean 0.1640`, `p99 1.1045`, `max 1.1378`, `cos 0.9731`, `top-1 24/32`). | Re-running the V100 harness yields non-finite logits, OOM/pin failure, or material VRAM/parity regression (self-reported in card; raw log and engine SHA absent from repo). | *untested* |
| `atlas-ingine` (`main`) builds for `sm_86`/`sm_89`/`sm_120a` and serves this checkpoint at `--max-ctx 8192` on a 24 GB GPU. | Build failure, `PinnedVerified` rejection, OOM on 24 GB at `--max-ctx 8192`, or non-finite output. | *untested* |
| Pairing `atlas-17g` with `Atlas3D/Qwen3.8-27B-Omni-Platos-Keys` retains `98.90%` Confirm-160 on `MiniMax-H3` and drives `YuE2-3B` / `Qwen3-TTS` with zero extra `.safetensors` in this directory. | Paired Confirm-160 retention on `atlas-17g` falls below `98.90%` (outside run variance) or paired loading/steering fails. | *untested* |

## What We Cannot Falsify

- **Precision-allocation choice (`atlas-17g`):** Choosing `FP8` attention across all 64 layers, `NVFP4` boundary MLPs + embeddings/head, and `ATLAS3` core MLPs for 24 GB GPUs is a design preference, not a uniquely forced optimum.
- **Text-only scope:** Dropping `visual` and `mtp` tensors to save VRAM is a packaging decision.
- **Runtime and modular-key conventions:** Requiring `atlas-ingine` `PinnedVerified` checks and hosting Plato's Keys separately are engineering conventions.
- **Licensing and credits:** Releasing under Apache-2.0 while crediting `Qwen/Qwen3.8-27B` (Apache-2.0), `nvidia/Qwen3.8-27B-NVFP4` (Apache-2.0), and `Atlas3DSS/atlas-ingine` (Apache-2.0) — leaving separately licensed targets like `m-a-p/YuE2-3B` (CC-BY-NC-4.0) as optional external downloads — are normative/legal commitments with zero weight in formal or empirical verdicts.

## Overview

A **16.45 GB** (`15.33 GiB` measured loaded weights; `15.32 GiB` raw disk bytes across 4 shards) mixed-precision Elastic checkpoint of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (text-only, derived from [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) for [**`Atlas3DSS/atlas-ingine`**](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch). Targets **24 GB GPUs** where the highest attention precision in this Elastic pack family (`FP8` across all layers) is preferred while saving **`3.45 GiB`** peak VRAM at 4K context on V100 vs the `19.42 GiB` NVFP4 baseline.

- **Precision allocation (`atlas-17g`):** Boundary (4) MLP = `NVFP4`, Core MLP = `ATLAS3` (3.5 b/w), All Attention = `FP8`, `embed_tokens` / `lm_head` = `NVFP4` (group-16).
- **Weight shard bytes:** `16,451,453,828` bytes (`16.45 GB` decimal / `15.32 GiB` binary on disk; SHA-256 pinned in `atlas-ingine` `native/src/backends/qwen38/qwen38_manifest.cpp` as `PinnedVerified`).
- **Scope:** Text-only checkpoint (`visual` and `mtp` tensors excluded from weight shards; inherited `config.json` retains upstream vision/MTP fields).

## Measured Verification (`atlas-17g`)

Self-reported from a single V100 (`sm_70`) run against `nvidia/Qwen3.8-27B-NVFP4` (not BF16 `Qwen/Qwen3.8-27B`); no raw verification log or exact `atlas-ingine` commit SHA is stored in this repository.

- **Hardware:** NVIDIA Tesla V100-PCIE-32GB (`sm_70`, FP16 compute path)
- **Weights / Peak VRAM @ 4K:** `15.33 GiB` weights / `15.97 GiB` peak VRAM (`3.45 GiB` saved vs `19.42 GiB` NVFP4 baseline)
- **Teacher-forced parity vs `Qwen3.8-27B-NVFP4` (139 prompt tokens, 32 captured positions):** KLD mean `0.1640`, p99 `1.1045`, max `1.1378`, cosine mean `0.9731`, top-1 agreement `0.750` (`24/32`), all finite
- **Throughput (V100 SM70):** `10.71` prefill tok/s, `8.42` decode tok/s (`5.48 s` load)

## Qwen3.8-27B Elastic Pack Family

Baseline reference (V100 `sm_70`): `nvidia/Qwen3.8-27B-NVFP4` (`18.77 GiB` weights, `19.42 GiB` peak VRAM @ 4K). Note: `atlas-14g` was evaluated on RTX PRO 6000 (`sm_120a`), where its reported `6.02 GiB` savings reflect that GPU's baseline rather than `19.42 GiB`; cross-GPU rows are not hardware-matched comparisons.

| Pack | Precision Spec | Disk / Weights | Peak VRAM @ 4K | Saved vs Base | Teacher-Forced KLD Mean / P99 / Cos / Top-1 | Eval Hardware |
|---|---|---:|---:|---:|---|---|
| [**`Atlas3D/Qwen3.8-27B-atlas-17g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-17g-ingine) (v2) | Boundary(4) MLP=`nvfp4`, Core MLP=`atlas3`, All Attn=`fp8`, embed/lm_head=`nvfp4` | `16.45 GB` / `15.33 GiB` (4 sh) | `15.97 GiB` | `3.45 GiB` | `0.1640` / `1.1045` / `0.9731` / `0.750` | V100 (`sm_70`) |
| [**`Atlas3D/Qwen3.8-27B-atlas-14g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-14g-ingine) | Boundary(4) MLP=`nvfp4`, Core MLP=`atlas3`, Boundary Attn=`fp8`, Core Attn=`nvfp4`, embed/lm_head=`nvfp4` | `13.69 GB` / `12.75 GiB` (4 sh) | `12.64 GiB` | `6.02 GiB` | `0.1323` / `1.4008` / `0.9724` / `0.8125` | RTX PRO 6000 (`sm_120a`) |
| [**`Atlas3D/Qwen3.8-27B-atlas-11g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-11g-ingine) (v3) | Pure `atlas3+nvfp4` (zero `atlas2`): All MLP=`atlas3`, Boundary(2) Attn=`nvfp4`, Core Attn=`atlas3`, embed/lm_head=`nvfp4` | `12.18 GB` / `11.35 GiB` (3 sh) | `12.00 GiB` | `7.42 GiB` | `0.1415` / `0.8929` / `0.9553` / `0.781` | V100 (`sm_70`) |

## Quick Start (`atlas-ingine`)

### 1. Download and verify checksums
```bash
hf download Atlas3D/Qwen3.8-27B-atlas-17g-ingine --local-dir ./Qwen3.8-27B-atlas-17g-ingine
(cd ./Qwen3.8-27B-atlas-17g-ingine && sha256sum -c SHA256SUMS)
```

### 2. Build `atlas-ingine` (`main` branch)
```bash
git clone https://github.com/Atlas3DSS/atlas-ingine.git
cd atlas-ingine

# Ampere / Ada / Hopper / Blackwell (RTX 30/40/50, A100, H100, PRO 6000):
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" -DINGINE_BUILD_APPS=ON
cmake --build native/build --target ingine-serve ingine-bench -j

# Volta V100 (sm_70, CUDA 12.9):
# cmake --preset legacy-fp16 -S native && cmake --build native/build-legacy-fp16 --target ingine-serve ingine-bench -j
```

### 3. Serve via OpenAI-compatible HTTP API
```bash
./native/build/apps/serve/ingine-serve \
  --engine \
  --model-dir ./Qwen3.8-27B-atlas-17g-ingine \
  --host 127.0.0.1 --port 8003 \
  --max-ctx 8192
```

*Runtime note: `ATLAS3` tensors require `atlas-ingine` (`hf_quant_config.json`) rather than generic `transformers`/`modelopt` loaders. `--max-ctx 8192` and `sm_86`/`sm_89`/`sm_120a` builds are usage examples not yet backed by VRAM or throughput measurements in this repository (reported figures above are `@ 4K` on V100 `sm_70`).*

## Provenance & Integrity

- Per-shard byte sizes and SHA-256 digests are listed in `atlas_elastic_manifest.json` and compiled into `native/src/backends/qwen38/qwen38_manifest.cpp`.
- 19 repository files (4 weight shards, manifests, configs, tokenizer files, `LICENSE`, and `README.md`; excluding `SHA256SUMS` itself and `.gitattributes`) are listed in `SHA256SUMS`. Because `SHA256SUMS` hashes `README.md`, independent `README.md` edits require refreshing `SHA256SUMS` for `sha256sum -c SHA256SUMS` to pass on `README.md`; `atlas-ingine` `PinnedVerified` checks `config.json`, `tokenizer.json`, `chat_template.jinja`, and the 4 weight shards.
- Quantized with `tools/quantize_elastic_qwen38.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).

## Pair With Omni by Atlas (Video & Music Plato's Keys)

Upstream Plato's Keys documentation pairs a **Qwen3.8-27B** Brain with `MiniMax-H3` (`50 MiB` half-depth `layer_31` key, `98.90%` Confirm-160 retention reported in the key repository), `YuE2-3B` music (`80 MiB`; upstream `m-a-p/YuE2-3B` is CC-BY-NC-4.0), or `Qwen3-TTS` voice style (style/prosody only) with zero extra `.safetensors` placed inside this Brain directory. End-to-end key retention specifically with this `atlas-17g` quantized checkpoint is not measured inside this repository.

- **Omni by Atlas Quick Start:** [Omni by Atlas HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)
- **All Qwen3.8-27B Packs & Keys:** [Alibaba Qwen Qwen3.8-27B Collection](https://huggingface.co/collections/Atlas3D/alibaba-qwen-qwen38-27b-brains-omni-keys-6b08ed57e702a2206df7dac7)
- **Matching Key Repo:** [`Atlas3D/Qwen3.8-27B-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Qwen3.8-27B-Omni-Platos-Keys)

```bash
# Pair this Brain + ONLY your chosen target key (example: MiniMax-H3; swap for yue2_music/* as needed)
hf download Atlas3D/Qwen3.8-27B-atlas-17g-ingine --local-dir ./Qwen3.8-27B-atlas-17g-ingine
hf download Atlas3D/Qwen3.8-27B-Omni-Platos-Keys --include "minimax_h3/*" --local-dir ./platos_keys
```

## Credits & License

- **Base model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **Source quantized checkpoint:** [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (Apache-2.0)
- **Inference engine:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0)

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
