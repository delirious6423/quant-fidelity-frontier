---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: text-generation
library_name: atlas-ingine
tags:
- atlas-ingine
- qwen3.8
- qwen3.8-flash-next
- qwen4exp
- moe
- quantization
- elastic-quantization
- nvfp4
- atlas3
- fp8
- cuda
- verified-ledger
---

# Qwen3.8-Flash-Next (177B) — `atlas-56g` (for `atlas-ingine`)

## At a Glance (Plain-English Summary)

- **Who:** Quantized and packaged by **Atlas 3D** from [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`UD-Q6_K_XL`), derived from Alibaba Qwen's [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), for [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).
- **What:** A text-only 177B Mixture-of-Experts (`qwen4exp`, 48 layers, 512 experts / top-10, 4-way Hyper-Connections) mixed-precision Elastic safetensors checkpoint (`atlas-56g`). Total repository footprint is **`81.99 GiB` (`88.04 GB`, 144 files)**: **49 GPU weight shards (`55.15 GiB` / `59.22 GB`)** plus **81 host-only NVFP4 Per-Layer Embedding (PLE) shards (`26.82 GiB` / `28.80 GB`, `0 GB VRAM`)**.
- **Where:** Runs on single-GPU [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (`qwen4exp-cuda` backend, `INGINE_TP_SIZE=1`, OpenAI-compatible `ingine-serve`): `TieredExpertCache` on 24–32 GB GPUs (measured on V100-PCIE-32GB `sm_70`) or `AllResident` on 80–96 GB GPUs (weight-sized target, unmeasured on real 177B), with PLE shards memory-mapped from host RAM.
- **When:** Published `2026-11-27`; epistemic audit applied `2026-12-10`; quantized from pinned `UD-Q6_K_XL` revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`.
- **Why:** Compresses the `158 GB` `UD-Q6_K_XL` 177B checkpoint to `59.22 GB` GPU weights (`+ 28.80 GB` host-only PLE) while maintaining 48-layer forward-pass top-1 parity (`cosine = 0.97220816`, top-1 `11751 = ' Paris'`) against FP32 dequantized `UD-Q6_K_XL` on a single 32 GB V100.
- **What-Not:** Not compatible with `transformers`, `vLLM`, `llama.cpp`, or `sglang`. Not multimodal (vision `mmproj` is excluded). Does not support multi-GPU tensor parallelism (`INGINE_TP_SIZE > 1`). General benchmark accuracy, perplexity, tool-calling, safety/refusal behavior, long-context retention (`8192`–`262,144`), distance from unquantized `Qwen/Qwen3.8-Flash-Next`, and real-177B execution on 80–96 GB / SM120a / 24 GB hardware are **unmeasured**.

---

## Engineering Specification

### Target System & Hardware Requirements

- **OS & Build Toolchain:** Linux with NVIDIA CUDA GPU, CMake, Ninja, and CUDA Toolkit (`sm_70` Volta builds via `cmake --preset legacy-fp16` on CUDA 12.9; Ampere/Ada/Blackwell targets via `-DCMAKE_CUDA_ARCHITECTURES="86;89;120a"`).
- **GPU VRAM:**
  - **Measured (`TieredExpertCache`):** Single **NVIDIA Tesla V100-PCIE-32GB (`sm_70`)** using `4.43 GiB` dense weights + `25.28 GiB` expert cache (`9,819` slots).
  - **Sized targets (unmeasured on real 177B):** `24 GB` GPU (`TieredExpertCache`) or `80–96 GB` GPU (`AllResident`: `55.15 GiB` / `59.22 GB` GPU weights plus KV cache and runtime buffers).
- **Host RAM & Storage:** `>= 28.80 GB` (`26.82 GiB`) host RAM/mmap capacity for the 81 host-only NVFP4 PLE shards (`320,001,536 x 160`, `0 GB VRAM`) plus OS/runtime headroom; `~88.04 GB` (`81.99 GiB`) disk space.
- **Quantization Format (`atlas-56g`):** Boundary MoE (L0–1, L46–47) = `NVFP4`, Core MoE (L2–45) = `ATLAS3` (3.5 b/w), Dense projections = `FP8`, `token_embd`/`output` = `NVFP4`, Host-only PLE = `NVFP4`.
- **Runtime:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch, `ingine-serve` / `ingine-bench`, `INGINE_TP_SIZE=1`).

### Data Provenance & Known Limitations

- **Derivation:** Quantized with `tools/quantize_elastic_qwen4exp.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) from `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q6_K_XL` (revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`, `158 GB`), derived from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Manifest digest (`atlas_elastic_manifest.json`): `6be6f0b4ea6a5d031a22ed6c0fdbeedbf6bf6a7643f9e993964f34519d27ee0f`.
- **Measured Scope (`certifies_zero_unknowns: false`):** Real-177B measurements cover V100-PCIE-32GB `TieredExpertCache` only: 48-layer parity vs FP32 dequantized `UD-Q6_K_XL` (`cosine = 0.97220816`, top-1 `' Paris'`, `max_abs = 2.9486`, `rmse = 0.5951`), 8-token warm-cache greedy decode (`6.12 tok/s`, re-verified `6.06 tok/s`), and single-prompt HTTP smoke (`"The capital of France is Paris."`).
- **Known Limits:** Real-177B `AllResident` speed on SM120a Blackwell / 80–96 GB GPUs, 24 GB `TieredExpertCache`, SM86/SM89/SM90 real-177B runs, cold-cache throughput, long-prompt prefill, downstream benchmarks, and distance to unquantized upstream weights are unmeasured. Experimental `atlas-42g` (unweighted 2.5-bit `ATLAS2`) shifted top-1 on factual probes and is withheld. Quick Start clones unpinned `atlas-ingine` `main`.

### Step-by-Step: Download, Use & Verify

#### 1. Download
```bash
hf download Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine --local-dir ./Qwen3.8-Flash-Next-atlas-56g-ingine
```

#### 2. Verify checksums (all 130 shards + 11 config/tokenizer/license files)
```bash
# Verify all weight shards and non-README companion files
(cd ./Qwen3.8-Flash-Next-atlas-56g-ingine && grep -v '  README.md$' SHA256SUMS | sha256sum -c)
```
*(Note: `SHA256SUMS` covers 142 files from the weight-release commit, including an earlier `README.md` digest; README-only card updates leave all 130 weight shards and 11 companion config/tokenizer/license files unchanged.)*

#### 3. Build `atlas-ingine` (`main` branch)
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

#### 4. Serve via OpenAI-compatible HTTP API
```bash
./native/build/apps/serve/ingine-serve \
  --engine \
  --model-dir ./Qwen3.8-Flash-Next-atlas-56g-ingine \
  --host 127.0.0.1 --port 8003 \
  --max-ctx 8192
```

---

## Deep Technical Reference & Epistemic Audit (Below the Fold)

<details>
<summary><strong>Epistemic Audit — What We Cannot Say / What We Can Falsify / What We Cannot Falsify</strong></summary>

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **General quality, perplexity, and long-context behavior are unmeasured:** Reported parity (`cosine = 0.97220816`, top-1 token match on `11751 = ' Paris'`, `max_abs = 2.9486`, `rmse = 0.5951`), 8-token warm-cache greedy decode (`6.12 tok/s` / `6.06 tok/s`), and single-prompt HTTP smoke (`"The capital of France is Paris."`) do not establish benchmark accuracy, perplexity, multi-turn or tool-calling quality, safety/refusal behavior, or retention across long contexts up to `262,144` tokens (or `--max-ctx 8192`).
- **Distance from unquantized `Qwen/Qwen3.8-Flash-Next` is unmeasured:** This checkpoint was quantized from `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q6_K_XL` (revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`), and the parity oracle is an FP32 dequantization of `UD-Q6_K_XL` rather than unquantized upstream weights.
- **Unmeasured or unsupported hardware and serving regimes:** All real-177B GPU runs reported here executed on a single NVIDIA Tesla V100-PCIE-32GB (`sm_70`, `TieredExpertCache` using `4.43 GiB` dense + `25.28 GiB` expert cache). Real-177B `AllResident` speed on SM120a Blackwell or any 80–96 GB GPU (including peak VRAM with KV cache and runtime buffers on top of the `55.15 GiB` / `59.22 GB` GPU weights), 24 GB `TieredExpertCache` runs, SM86/SM89/SM90 real-177B execution, cold-cache throughput, long-prompt prefill latency, and `INGINE_TP_SIZE > 1` are unmeasured or unsupported.
- **Runtime coupling, missing vision support, and missing external baselines:** Vision (`mmproj`) is excluded; loading via `transformers`, `vLLM`, `llama.cpp`, or `sglang` is unsupported; Quick Start clones unpinned `Atlas3DSS/atlas-ingine` `main`, where future changes can break loading or alter outputs; raw evaluation traces are not bundled in this repository, and the pack table compares only internal Atlas Elastic packs (`atlas-70g` vs `atlas-56g`).

## What We Can Falsify

| Claim | Binary Kill Condition | Status |
|---|---|---|
| **Manifest & quantization metadata consistency:** `atlas_elastic_manifest.json` (`sha256: 6be6f0b4ea6a5d031a22ed6c0fdbeedbf6bf6a7643f9e993964f34519d27ee0f`), `hf_quant_config.json`, `model.safetensors.index.json`, and `SHA256SUMS` agree on 49 GPU shards (`59,217,895,088` B), 81 host-only NVFP4 PLE shards (`28,800,161,228` B, `320,001,536 x 160`), total `88,018,056,316` B, all 130 shard digests, and `atlas-56g` layer formats (L0–1 & L46–47 MoE `NVFP4`, L2–45 MoE `ATLAS3`, Dense `FP8`, `token_embd`/`output` `NVFP4`). | Any shard count, byte sum, manifest digest, shard digest, or layer format diverges across those four files. | not yet falsified |
| **Single-probe V100 parity vs FP32 `UD-Q6_K_XL` oracle:** On V100-PCIE-32GB (`sm_70`, `TieredExpertCache`, `4.43 GiB` dense + `25.28 GiB` expert cache, `9,819` slots), a 48-layer forward pass reproduces `cosine = 0.97220816`, top-1 token `11751 = ' Paris'`, `max_abs = 2.9486`, and `rmse = 0.5951` against FP32 dequantized `UD-Q6_K_XL` (`766911a6b7369840a91dbcd95f9f997acaab6cd6`). | Re-running the same V100 parity check against that pinned `UD-Q6_K_XL` oracle changes top-1 or diverges from the reported logit metrics. | not yet falsified |
| **V100 warm-cache decode & HTTP smoke:** On V100-PCIE-32GB (`sm_70`, `TieredExpertCache`), 8-token warm-cache greedy decode runs at `6.06`–`6.12 tok/s` (`3.10 s` load, `1.31 s` 5-token prefill) and `ingine-serve` returns `"The capital of France is Paris."` with `model_family="qwen4exp"` and `finish_reason="stop"`. | `ingine-serve` fails to load `atlas-56g`, fails to return that completion with `finish_reason="stop"`, or fails to reproduce warm-cache greedy decode on the same V100 setup. | not yet falsified |
| **Experimental `atlas-42g` unweighted 2.5-bit `ATLAS2` factual top-1 preservation:** Unweighted 2.5-bit `ATLAS2` preserves top-1 on factual completion probes without calibration. | Top-1 shifts on factual completion probes relative to the oracle. | falsified |
| **Real-177B execution on 80–96 GB `AllResident` (including SM120a), SM86/SM89/SM90, or 24 GB `TieredExpertCache`:** The `55.15 GiB` (`59.22 GB`) GPU weights load and serve valid 177B logits on those untested hardware modes. | Real-177B load or inference OOMs, crashes, or fails logit parity on those targets. | untested |
| **Downstream benchmark quality & long-context retention vs unquantized `Qwen/Qwen3.8-Flash-Next`:** `atlas-56g` preserves task accuracy and long-context quality (up to `8192`–`262,144` tokens) relative to unquantized upstream weights. | Multi-domain benchmark or long-context evaluation shows degradation relative to unquantized `Qwen/Qwen3.8-Flash-Next`. | untested |

## What We Cannot Falsify

These are chosen design, scope, and licensing commitments with zero weight inside formal or empirical verdicts:

- **Mixed-precision profile selection (`atlas-56g`):** Assigning `NVFP4` to boundary MoE layers (L0–1, L46–47), embeddings, output head, and host-only PLE, `ATLAS3` to core MoE layers (L2–45), and `FP8` to dense projections to target ~`55.15 GiB` (`59.22 GB`) GPU weights plus `26.82 GiB` (`28.80 GB`) host RAM/mmap PLE.
- **Scope exclusions:** Publishing a text-only checkpoint (`mmproj` excluded), holding back `atlas-42g`, and targeting single-GPU `Atlas3DSS/atlas-ingine` (`INGINE_TP_SIZE=1`) rather than multi-GPU serving or `transformers`/`vLLM`/`llama.cpp` formats.
- **Licensing and attribution:** Distributing this checkpoint under `Qwen Community License 1.0` (`LICENSE`) with upstream attribution to `Qwen/Qwen3.8-Flash-Next`, `unsloth/Qwen3.8-Flash-Next-GGUF`, and `Atlas3DSS/atlas-ingine` (Apache-2.0).

</details>

<details>
<summary><strong>Full Technical Details, Measured Verification, Pack Comparison & Provenance</strong></summary>

## Overview

An Elastic safetensors checkpoint of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen4exp`, 177B total MoE, 48 layers, 512 experts / top-10, 4-way Hyper-Connections, host-only Per-Layer Embeddings) for [**`Atlas3DSS/atlas-ingine`**](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch). GPU weights occupy **`59.22 GB`** (49 shards) plus **`28.80 GB`** host-only NVFP4 PLE shards (81 shards, `0 GB VRAM`), sized to fit `AllResident` in VRAM on 80–96 GB GPUs or run via `TieredExpertCache` on 24–32 GB GPUs.

- **Precision allocation (`atlas-56g`):** Boundary (L0–1, L46–47) MoE = `NVFP4`, Core MoE = `ATLAS3` (3.5 b/w), Dense = `FP8`, embed/output = `NVFP4`, Host-only PLE (`320,001,536 x 160`) = `NVFP4`.
- **Footprint:** 88,018,056,316 bytes total (`59,217,895,088` B GPU weights / 49 shards + `28,800,161,228` B host-only PLE / 81 shards).
- **Manifest SHA-256 (`atlas_elastic_manifest.json`):** `6be6f0b4ea6a5d031a22ed6c0fdbeedbf6bf6a7643f9e993964f34519d27ee0f`.
- **Scope:** Text-only checkpoint (vision `mmproj` excluded). Host-only Per-Layer Embeddings (`per_layer_token_embd.weight`, `320,001,536 x 160`) stay in host RAM/mmap (`0 GB VRAM`).

## Measured Verification (`atlas-56g`)

- **Hardware:** NVIDIA Tesla V100-PCIE-32GB (`sm_70`, `TieredExpertCache`: `4.43 GiB` dense + `25.28 GiB` expert cache, `9,819` slots)
- **Parity vs exact FP32 `UD-Q6_K_XL` oracle (48-layer forward pass):** `cosine = 0.97220816`, `top1 = true` (`11751 = ' Paris'`), `max_abs = 2.9486`, `rmse = 0.5951`
- **Warm-cache greedy decode (8 tokens, V100 `TieredExpertCache`):** `6.12 tok/s` (`3.10 s` load, `1.31 s` 5-token prefill; re-verified `6.06 tok/s` after ingress/PLE hardening)
- **Live `ingine-serve` HTTP smoke (V100 `sm_70`):** PASS (`model_family="qwen4exp"`, `"The capital of France is Paris."`, `finish_reason="stop"`)

## Known Limitations & Disclosures

1. **Real 177B SM120a `AllResident` speed is unmeasured:** All real-177B GPU evaluations for this release were executed on SM70 V100-PCIE-32GB (`TieredExpertCache`, `25.28 GiB` expert cache). Current SM120a Blackwell verification for the `qwen4exp` backend covers synthetic `qwen4exp_cuda_ops` and `qwen4exp_gpu_e2e` (`AllResident` and `TieredExpertCache`), not a real 177B SM120a `AllResident` throughput benchmark.
2. **`atlas-42g` is held back:** An experimental `atlas-42g` profile using unweighted 2.5-bit `ATLAS2` shifted top-1 on factual completion probes and is intentionally excluded from publication pending `ffn_down_exps=atlas3` or Hessian/DFly-SFT calibration.
3. **Single-GPU backend (`INGINE_TP_SIZE=1`):** The native `qwen4exp-cuda` backend currently runs single-GPU (`AllResident` when GPU weights fit in VRAM, or `TieredExpertCache` on 24–32 GB GPUs) and does not yet support `INGINE_TP_SIZE > 1`.

## Qwen3.8-Flash-Next (177B) Released Elastic Packs

Source checkpoint: `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q6_K_XL` (revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`, `158 GB`).  
Evaluated on SM70 V100 (`TieredExpertCache`, `25.28 GiB` expert cache, `9,819` slots) against exact FP32 `UD-Q6_K_XL` oracle logits.

| Pack | Precision Spec | GPU Weights / Host PLE | vs FP32 Q6_K_XL Oracle (`cos` / `top1`) | Warm-Cache V100 8-tok Greedy |
|---|---|---|---|---|
| [**`Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine) | All MoE=`nvfp4`, Dense=`fp8`, embed/output=`nvfp4` | `73.06 GB` (49 sh) / `28.80 GB` (81 sh) | `0.97572218` / `true` | `6.29 tok/s` |
| [**`Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine) | Boundary(L0–1,L46–47) MoE=`nvfp4`, Core MoE=`atlas3`, Dense=`fp8`, embed/output=`nvfp4` | `59.22 GB` (49 sh) / `28.80 GB` (81 sh) | `0.97220816` / `true` | `6.12 tok/s` |

## Provenance & Integrity

- All 130 shards (49 GPU weight shards + 81 host-only PLE shards) are listed with byte sizes and SHA-256 digests in `atlas_elastic_manifest.json`.
- 142 of the 144 files in this repository (all 130 shards plus `LICENSE`, `README.md`, `atlas_elastic_manifest.json`, `chat_template.jinja`, `config.json`, `generation_config.json`, `hf_quant_config.json`, `merges.txt`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, and `vocab.json`) are covered by `SHA256SUMS` (excluding `SHA256SUMS` itself and `.gitattributes`).
- Quantized with `tools/quantize_elastic_qwen4exp.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).

</details>

---

## Credits & License

- **Base model:** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — licensed under **Qwen Community License 1.0** (full text in [`LICENSE`](LICENSE)).
- **Source GGUF checkpoint:** [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`UD-Q6_K_XL`, revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`).
- **Inference engine:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
