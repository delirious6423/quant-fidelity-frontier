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

# Qwen3.8-Flash-Next (177B) — `atlas-70g` (for `atlas-ingine`)

- **Who** — Engineers evaluating the 177B Qwen3.8-Flash-Next text model on one GPU.
- **What** — A compressed text model that splits its weights between GPU and host memory.
- **Where** — In [`atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) with one NVIDIA GPU and host memory for the embedding tables.
- **When** — Choose `atlas-70g` if you want 4-bit weights for every expert, including the middle layers.
- **Why** — The engine can cache a subset of experts on the GPU. The author used this mode on a 32 GB V100.
- **What not to expect** — The download exceeds 100 GB. This pack excludes vision, and direct HTTP serving remains untested.

## Engineering spec

### Target system & hardware requirements

- **GPU and VRAM** — The reported Tesla V100-PCIE-32GB (`sm_70`) run used `TieredExpertCache` with 4.43 GiB of dense weights and 25.28 GiB of expert cache (9,819 slots). Caching on a 24 GB GPU and `AllResident` on a 96 GB GPU remain untested with this model.
- **Host and disk** — Download all 130 shards (101.86 GB of weights). The 49 model shards account for 73.06 GB. The 81 `ple-*` shards hold 28.80 GB of per-layer embeddings in host memory or memory-mapped files. The repository gives no minimum system RAM.
- **Runtime** — Use `atlas-ingine` `main` with the single-GPU `qwen4exp-cuda` backend (`INGINE_TP_SIZE=1`). The engine revision used for the measurements is unspecified. `hf_quant_config.json` records NVFP4 experts, embeddings and output, FP8 dense layers and no ATLAS3 layers.
- **Operating system** — The repository specifies no OS or version. The commands assume Bash, `hf`, GNU `sha256sum`, `grep`, Git, CMake, Ninja and an NVIDIA CUDA toolchain.

### Data provenance & known limitations

Atlas used `tools/quantize_elastic_qwen4exp.py` to convert [Unsloth’s GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`UD-Q6_K_XL`, revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`), itself a quantization of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). The weights carry the [Qwen Community License 1.0](LICENSE).

The comparison used one forward pass against the same GGUF expanded to FP32. The 6.29 tok/s result covers eight tokens with a warm cache after a five-token prompt. Accuracy against the original weights, sustained speed and long-context behavior remain unknown. The HTTP test used `atlas-56g` only.

### How to download, verify and use the model

#### 1. Download the full checkpoint

Run the steps in the same Bash session so `MODEL_DIR` keeps pointing to the download after you change directories.

```bash
MODEL_DIR="$PWD/Qwen3.8-Flash-Next-atlas-70g-ingine"
hf download Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine --local-dir "$MODEL_DIR"
```

#### 2. Verify the files

`SHA256SUMS` records an older `README.md`. The command skips only that entry. Expect **141 files** to report `OK`. Stop on any missing file, mismatch or nonzero exit.

```bash
(cd "$MODEL_DIR" && grep -v '  README[.]md$' SHA256SUMS | sha256sum -c -)
```

#### 3. Build `atlas-ingine`

```bash
git clone https://github.com/Atlas3DSS/atlas-ingine.git
cd atlas-ingine
```

Choose **one** build for your GPU. For Ampere, Ada, Hopper or Blackwell (RTX 30/40/50, A100, H100, PRO 6000), check the CUDA architecture list against your card and adjust it before building.

```bash
BUILD=native/build
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89;120a" -DINGINE_BUILD_APPS=ON
cmake --build native/build --target ingine-serve ingine-bench -j
```

For a Volta V100 (sm_70, CUDA 12.9), use the legacy build.

```bash
BUILD=native/build-legacy-fp16
cmake --preset legacy-fp16 -S native
cmake --build "$BUILD" --target ingine-serve ingine-bench -j
```

#### 4. Start the server and check a reply

Treat this 8K command as an unverified serving example. The reported test on `atlas-70g` used a five-token prompt and eight generated tokens. Direct HTTP serving was tested only on `atlas-56g`.

```bash
"$BUILD/apps/serve/ingine-serve" \
  --engine \
  --model-dir "$MODEL_DIR" \
  --host 127.0.0.1 --port 8003 \
  --max-ctx 8192
```

Check that the server loads the full checkpoint and binds to `127.0.0.1:8003`. Use an OpenAI-compatible client to send a short prompt. An empty or malformed response counts as a failed check.

## Technical details

<details>
<summary>Weight layout, V100 measurements and execution limits</summary>

## Overview

An Elastic safetensors checkpoint of [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen4exp`, 177B total MoE, 48 layers, 512 experts / top-10, 4-way Hyper-Connections, host-only Per-Layer Embeddings) for [**`Atlas3DSS/atlas-ingine`**](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch). GPU weights occupy **`73.06 GB`** (49 shards) plus **`28.80 GB`** host-only NVFP4 PLE shards (81 shards, `0 GB VRAM`), sized to fit `AllResident` in VRAM on 96 GB GPUs or run via `TieredExpertCache` on 24–32 GB GPUs.

- **Precision allocation (`atlas-70g`):** All MoE = `NVFP4`, Dense = `FP8`, embed/output = `NVFP4`, Host-only PLE (`320,001,536 x 160`) = `NVFP4`.
- **Footprint:** 101,859,259,580 bytes total (`73,059,098,352` B GPU weights / 49 shards + `28,800,161,228` B host-only PLE / 81 shards).
- **Manifest SHA-256 (`atlas_elastic_manifest.json`):** `b8b0f6f7424251ada165cb4ed0a2da1ae4f2d1942195f0d413024a0fc6c3fca9`.
- **Scope:** Text-only checkpoint (vision `mmproj` excluded). Host-only Per-Layer Embeddings (`per_layer_token_embd.weight`, `320,001,536 x 160`) stay in host RAM/mmap (`0 GB VRAM`).

## Measured Verification (`atlas-70g`)

- **Hardware:** NVIDIA Tesla V100-PCIE-32GB (`sm_70`, `TieredExpertCache`: `4.43 GiB` dense + `25.28 GiB` expert cache, `9,819` slots)
- **Parity vs exact FP32 `UD-Q6_K_XL` oracle (48-layer forward pass):** `cosine = 0.97572218`, `top1 = true` (`11751 = ' Paris'`), `max_abs = 2.9197`, `rmse = 0.5587`
- **Warm-cache greedy decode (8 tokens, V100 `TieredExpertCache`):** `6.29 tok/s` (`3.03 s` load, `1.44 s` 5-token prefill)
- **HTTP serving:** Shared `qwen4exp-cuda` serving path (live `ingine-serve` HTTP smoke verified on `atlas-56g`; direct `atlas-70g` HTTP smoke untested)

## Known Limitations & Disclosures

1. **Real 177B SM120a `AllResident` speed is unmeasured:** All real-177B GPU evaluations for this release were executed on SM70 V100-PCIE-32GB (`TieredExpertCache`, `25.28 GiB` expert cache). Current SM120a Blackwell verification for the `qwen4exp` backend covers synthetic `qwen4exp_cuda_ops` and `qwen4exp_gpu_e2e` (`AllResident` and `TieredExpertCache`), not a real 177B SM120a `AllResident` throughput benchmark.
2. **`atlas-42g` is held back:** An experimental `atlas-42g` profile using unweighted 2.5-bit `ATLAS2` shifted top-1 on factual completion probes and is intentionally excluded from publication pending `ffn_down_exps=atlas3` or Hessian/DFly-SFT calibration.
3. **Single-GPU backend (`INGINE_TP_SIZE=1`):** The native `qwen4exp-cuda` backend currently runs single-GPU (`AllResident` when GPU weights fit in VRAM, or `TieredExpertCache` on 24–32 GB GPUs) and does not yet support `INGINE_TP_SIZE > 1`.

</details>

<details>
<summary>Flash-Next 70g and 56g comparison</summary>

## Qwen3.8-Flash-Next (177B) Released Elastic Packs

Source checkpoint: `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q6_K_XL` (revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`, `158 GB`).  
Evaluated on SM70 V100 (`TieredExpertCache`, `25.28 GiB` expert cache, `9,819` slots) against exact FP32 `UD-Q6_K_XL` oracle logits.

| Pack | Precision Spec | GPU Weights / Host PLE | vs FP32 Q6_K_XL Oracle (`cos` / `top1`) | Warm-Cache V100 8-tok Greedy |
|---|---|---|---|---|
| [**`Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-70g-ingine) | All MoE=`nvfp4`, Dense=`fp8`, embed/output=`nvfp4` | `73.06 GB` (49 sh) / `28.80 GB` (81 sh) | `0.97572218` / `true` | `6.29 tok/s` |
| [**`Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-Flash-Next-atlas-56g-ingine) | Boundary(L0–1,L46–47) MoE=`nvfp4`, Core MoE=`atlas3`, Dense=`fp8`, embed/output=`nvfp4` | `59.22 GB` (49 sh) / `28.80 GB` (81 sh) | `0.97220816` / `true` | `6.12 tok/s` |

</details>

<details>
<summary>Evidence gaps and known limitations</summary>

## What We Cannot Say

- `certifies_zero_unknowns: false` — passing manifest/checksum checks and a single-probe forward-pass parity check does not establish absence of quantization regressions, kernel defects, runtime failures, or unmeasured failure modes.
- **No parity against unquantized upstream weights:** This checkpoint was quantized from `unsloth/Qwen3.8-Flash-Next-GGUF` (`UD-Q6_K_XL`, revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`). Reported parity (`cosine = 0.97572218`, `max_abs = 2.9197`, `rmse = 0.5587`) compares against an FP32 dequantization of `UD-Q6_K_XL`, not against upstream BF16/FP16 `Qwen/Qwen3.8-Flash-Next` weights; cumulative drift from the upstream base checkpoint is unmeasured.
- **No general capability, long-context, or safety evaluation:** Reported verification covers one 48-layer forward pass (`11751 = ' Paris'`) and an 8-token warm-cache greedy decode after a 5-token prefill. Downstream benchmark accuracy, corpus perplexity, thinking/reasoning quality, tool calling, multi-turn stability, long-context behavior (up to `--max-ctx 8192` or `config.json` `context_length = 262144`), and safety behavior are unmeasured.
- **Untested GPUs, execution modes, and direct `atlas-70g` HTTP serving:** Real 177B execution is reported only on single-GPU NVIDIA Tesla V100-PCIE-32GB (`sm_70`) under `TieredExpertCache` (`25.28 GiB` expert cache, `9,819` slots). Real 177B execution on `sm_86`/`sm_89`/`sm_90`/`sm_120a`, `AllResident` on 96 GB GPUs, `TieredExpertCache` on 24 GB GPUs, cold-cache or batched throughput, multi-GPU tensor parallelism (`INGINE_TP_SIZE > 1`), and direct `ingine-serve` HTTP serving on `atlas-70g` weights (smoke-tested only on `atlas-56g`) remain unmeasured.
- **No raw verification logs or pinned engine SHA in this repository:** This repository stores weights, manifests, tokenizer/config files, and checksums, not raw parity transcripts, probe prompt text, or a pinned `Atlas3DSS/atlas-ingine` commit SHA (Quick Start tracks `main`).
- **Excluded modalities and metadata tag scope:** Vision (`mmproj`) is excluded even though `chat_template.jinja` retains upstream image/video tags. YAML tags such as `verified-ledger` and `atlas3` are ecosystem/family metadata; `atlas-70g` contains only `NVFP4`/`FP8` quantized layers (no `ATLAS3` tensors) and ships no Verified Ledger runtime or evaluation.

</details>

<details>
<summary>Claims, tests and original results</summary>

The table preserves the original test statuses. The current `README.md` differs from its recorded digest, so a full `sha256sum -c SHA256SUMS` check fails on that entry. Step 2 checks every other listed file.

## What We Can Falsify

| Claim | Binary Kill Condition | Status |
|---|---|---|
| `atlas_elastic_manifest.json` (SHA-256 `b8b0f6f7424251ada165cb4ed0a2da1ae4f2d1942195f0d413024a0fc6c3fca9`) lists 130 shards summing to `101,859,259,580` B (`73,059,098,352` B across 49 GPU shards + `28,800,161,228` B across 81 host-only PLE shards), matching `model.safetensors.index.json` `total_size` and all 130 shard digests in `SHA256SUMS`. | Re-hashing `atlas_elastic_manifest.json`, summing shard `byte_size` entries, or comparing against `model.safetensors.index.json` and `SHA256SUMS` produces any mismatch. | not yet falsified |
| `SHA256SUMS` lists all 142 payload, config, tokenizer, license, and documentation files (every repository file except `.gitattributes` and `SHA256SUMS` itself) with matching SHA-256 digests. | Diffing repository files against `SHA256SUMS` finds any unlisted file other than `.gitattributes` and `SHA256SUMS`, or `sha256sum -c SHA256SUMS` fails on a full local clone. | not yet falsified |
| `hf_quant_config.json` assigns `NVFP4` to all 144 MoE expert layers (`blk.{0..47}.ffn_{gate,up,down}_exps`) plus `token_embd` and `output` (146 layers), `FP8` to 326 dense/attention/SSM/shared-expert/PLE-projection layers, and zero `ATLAS3` layers. | Inspecting `hf_quant_config.json` or shard tensor headers finds any `ffn_*_exps`, `token_embd`, or `output` layer not assigned `NVFP4`, or any `ATLAS3` layer in `atlas-70g`. | not yet falsified |
| Reported V100-PCIE-32GB (`sm_70`, `TieredExpertCache`, `4.43 GiB` dense + `25.28 GiB` expert cache, `9,819` slots) 48-layer forward pass against FP32-dequantized `UD-Q6_K_XL` yields `cosine = 0.97572218`, top-1 token `11751 = ' Paris'`, `max_abs = 2.9197`, and `rmse = 0.5587`. | Re-running the same 5-token probe in `atlas-ingine` on V100 `TieredExpertCache` against FP32-dequantized `unsloth/Qwen3.8-Flash-Next-GGUF` (`UD-Q6_K_XL`, rev `766911a6b7369840a91dbcd95f9f997acaab6cd6`) produces a different top-1 token or diverges outside floating-point reduction tolerance. | not yet falsified |
| Reported warm-cache 8-token greedy decode after a 5-token prefill on V100-PCIE-32GB (`TieredExpertCache`, `9,819` slots) runs at `6.29 tok/s` (`3.03 s` load, `1.44 s` prefill). | Re-running the same warm-cache 8-token greedy decode on V100-PCIE-32GB fails to complete, OOMs, or diverges materially in warm-cache throughput under identical slot configuration. | not yet falsified |
| Experimental unweighted 2.5-bit `ATLAS2` profile (`atlas-42g`) preserves top-1 predictions on factual completion probes. | Running factual completion probes on unweighted 2.5-bit `ATLAS2` shifts top-1 predictions relative to the oracle (observed; profile held back). | falsified |
| Real 177B `atlas-70g` loads and executes in `AllResident` mode on a 96 GB GPU (including `sm_120a`) or via `TieredExpertCache` on a 24 GB GPU without OOM or oracle top-1 regression. | Loading and running `atlas-70g` on a 96 GB (`AllResident`) or 24 GB (`TieredExpertCache`) CUDA GPU OOMs, crashes, or changes top-1 relative to the FP32 `UD-Q6_K_XL` oracle. | untested |
| `ingine-serve --engine --model-dir ./Qwen3.8-Flash-Next-atlas-70g-ingine --max-ctx 8192` serves valid OpenAI-compatible HTTP completions directly on `atlas-70g` weights. | Starting `ingine-serve` against `atlas-70g` fails to bind, crashes during prefill/decode, or returns malformed/empty HTTP responses. | untested |

</details>

<details>
<summary>Design choices and licensing commitments</summary>

## What We Cannot Falsify

- **Release profile and precision split (`atlas-70g`):** Selecting `NVFP4` for MoE/embed/output/PLE and `FP8` for dense layers to target `AllResident` fit on 96 GB GPUs, while holding back the experimental `atlas-42g` (`ATLAS2`) profile, is a human release-scoping decision rather than an empirical claim of optimality.
- **Modality and engine packaging boundary:** Publishing a text-only checkpoint (excluding vision `mmproj`) formatted for single-GPU `Atlas3DSS/atlas-ingine` (`INGINE_TP_SIZE=1`) rather than generic `transformers` or GGUF runtimes is a chosen engineering scope.
- **Licensing and attribution commitments:** Distributing weights under **Qwen Community License 1.0** (`LICENSE`), crediting `Qwen/Qwen3.8-Flash-Next` and `unsloth/Qwen3.8-Flash-Next-GGUF`, and pairing with Apache-2.0 `Atlas3DSS/atlas-ingine` are legal and provenance commitments.
- **Open-questions footer:** Soliciting prior-art pointers and counterexamples via NULSPEC (`nulspec.com/questions`) is a community-process choice.
- *Quarantine rule:* These normative commitments carry zero weight inside formal or empirical pass/fail verdicts.

</details>

<details>
<summary>Provenance, integrity checks and runtime notes</summary>

## Provenance & Integrity

- All 130 shards (49 GPU weight shards + 81 host-only PLE shards) are listed with byte sizes and SHA-256 digests in `atlas_elastic_manifest.json`.
- All 142 payload, config, tokenizer, license, and documentation files (every repository file except `.gitattributes` and `SHA256SUMS` itself) are listed in `SHA256SUMS`.
- Quantized with `tools/quantize_elastic_qwen4exp.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).

</details>

## Credits & License

- **Base model:** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) — licensed under **Qwen Community License 1.0** (full text in [`LICENSE`](LICENSE)).
- **Source GGUF checkpoint:** [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`UD-Q6_K_XL`, revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`).
- **Inference engine:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0).

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
