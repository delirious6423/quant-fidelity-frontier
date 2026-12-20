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

# Qwen3.8-27B — `atlas-14g` (for `atlas-ingine`)

- **Who** — Developers choosing a Qwen3.8-27B text model for a 16–24 GB GPU.
- **What** — A text-only checkpoint with 13.69 GB of weights in four files.
- **Where** — On one NVIDIA GPU with [`atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).
- **When** — Choose `atlas-14g` if you want 8-bit attention in the first and last four layers and can use 4-bit attention in between.
- **Why** — This split reduces the weight footprint by a reported 6.02 GiB from the NVIDIA source.
- **What not to expect** — Fit on a 16–24 GB card remains unverified. The only reported run used an RTX PRO 6000 at 4K context.

## Engineering spec

### Target system & hardware requirements

- **GPU and VRAM** — The target is a 16–24 GB NVIDIA GPU. The author reports 12.64 GiB peak at 4K context on an RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, BF16). The four files occupy 12.75 GiB on disk. The repository does not explain why reported peak memory is lower.
- **Precision** — Layers 0–3 and 60–63 use FP8 attention and NVFP4 feed-forward weights. Layers 4–59 use NVFP4 attention and ATLAS3 feed-forward weights. The embedding and output head use NVFP4.
- **Runtime** — Use `atlas-ingine` `main` with ATLAS3 support and `PinnedVerified` checks. The measurements lack a pinned engine revision. The V100 build uses the `legacy-fp16` preset with CUDA 12.9.
- **Operating system** — The repository specifies no OS or version. The commands assume Bash, `hf`, GNU `sha256sum`, `grep`, Git, CMake, Ninja and an NVIDIA CUDA toolchain.

### Data provenance & known limitations

Atlas used `tools/quantize_elastic_qwen38.py` to compress [NVIDIA’s NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Read `hf_quant_config.json` for precision and `model.safetensors.index.json` for the tensor list. Despite inherited ModelOpt and vision settings in `config.json`, the shards omit vision and multi-token prediction weights.

With one 139-token prompt and the same preceding tokens at each step, the pack and NVIDIA source chose the same next token at **26 of 32 positions**. The repository supplies no raw logs, comparison with the original BF16 weights or long-context task results. The configured 262,144-token limit does not establish usable context on a given GPU.

### How to download, verify and use the model

#### 1. Download the full checkpoint

Run the steps in the same Bash session so `MODEL_DIR` keeps pointing to the download after you change directories.

```bash
MODEL_DIR="$PWD/Qwen3.8-27B-atlas-14g-ingine"
hf download Atlas3D/Qwen3.8-27B-atlas-14g-ingine --local-dir "$MODEL_DIR"
```

#### 2. Verify the files

`SHA256SUMS` records an older `README.md`. The command skips only that entry. Expect **18 files** to report `OK`. Stop on any missing file, mismatch or nonzero exit.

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

Start at 4K to match the reported context size. The `--max-ctx 8192` setting is an unmeasured example.

```bash
"$BUILD/apps/serve/ingine-serve" \
  --engine \
  --model-dir "$MODEL_DIR" \
  --host 127.0.0.1 --port 8003 \
  --max-ctx 4096
```

Check that `PinnedVerified` accepts the config, tokenizer, chat template and weight shards. Send a short prompt twice through an OpenAI-compatible client at `127.0.0.1:8003`. Check for nonempty replies and record peak VRAM before increasing context.

## Technical details

<details>
<summary>Weight layout, RTX PRO 6000 memory use and token agreement</summary>

## Overview

A **13.69 GB** (`12.75 GiB`, 4 shards) mixed-precision Elastic checkpoint of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (text-only, derived from [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) for [**`Atlas3DSS/atlas-ingine`**](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch). Targets **16 GB–24 GB GPUs**, reducing weights by **`6.02 GiB`** vs the `18.77 GiB` NVFP4 baseline.

- **Precision allocation (`atlas-14g`):** Boundary (4) MLP = `NVFP4`, Core MLP = `ATLAS3` (3.5 b/w), Boundary Attention = `FP8`, Core Attention = `NVFP4`, `embed_tokens` / `lm_head` = `NVFP4`.
- **Weight shard bytes:** `13,689,792,172` bytes (SHA-256 pinned in `atlas-ingine` `native/src/backends/qwen38/qwen38_manifest.cpp` as `PinnedVerified`).
- **Scope:** Text-only checkpoint (`visual` and `mtp` tensors excluded from weight shards; upstream `config.json` retains `vision_config` and `modelopt` metadata).

## Measured Verification (`atlas-14g`)

*Author-reported single-GPU (`sm_120a`, 4K) summary checks; raw logs and harness artifacts are external to this repository.*

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, BF16 compute path)
- **Weights / Peak VRAM @ 4K:** `12.75 GiB` weights / `12.64 GiB` peak VRAM (`6.02 GiB` weight reduction vs `18.77 GiB` NVFP4 baseline)
- **Teacher-forced parity vs `Qwen3.8-27B-NVFP4` (139 prompt tokens, 32 captured positions):** KLD mean `0.1323`, p99 `1.4008`, max `1.6069`, cosine mean `0.9724`, top-1 agreement `0.8125` (`26/32`), all finite
- **Throughput (RTX PRO 6000 SM120a):** `43.09` prefill tok/s, `30.01` decode tok/s; live `ingine-serve` HTTP smoke PASS (`28.2–28.7 tok/s`, `cached_tokens=34`, deterministic repeat)

</details>

<details>
<summary>Qwen3.8-27B pack comparison across GPUs</summary>

## Qwen3.8-27B Elastic Pack Family

Baseline reference: `nvidia/Qwen3.8-27B-NVFP4` (`18.77 GiB` weights, `19.42 GiB` peak VRAM @ 4K).

| Pack | Precision Spec | Disk / Weights | Peak VRAM @ 4K | Saved vs Base | Teacher-Forced KLD Mean / P99 / Cos / Top-1 | Eval Hardware |
|---|---|---:|---:|---:|---|---|
| [**`Atlas3D/Qwen3.8-27B-atlas-17g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-17g-ingine) (v2) | Boundary(4) MLP=`nvfp4`, Core MLP=`atlas3`, All Attn=`fp8`, embed/lm_head=`nvfp4` | `16.45 GB` / `15.33 GiB` (4 sh) | `15.97 GiB` | `3.45 GiB` | `0.1640` / `1.1045` / `0.9731` / `0.750` | V100 (`sm_70`) |
| [**`Atlas3D/Qwen3.8-27B-atlas-14g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-14g-ingine) | Boundary(4) MLP=`nvfp4`, Core MLP=`atlas3`, Boundary Attn=`fp8`, Core Attn=`nvfp4`, embed/lm_head=`nvfp4` | `13.69 GB` / `12.75 GiB` (4 sh) | `12.64 GiB` | `6.02 GiB` | `0.1323` / `1.4008` / `0.9724` / `0.8125` | RTX PRO 6000 (`sm_120a`) |
| [**`Atlas3D/Qwen3.8-27B-atlas-11g-ingine`**](https://huggingface.co/Atlas3D/Qwen3.8-27B-atlas-11g-ingine) (v3) | Pure `atlas3+nvfp4` (zero `atlas2`): All MLP=`atlas3`, Boundary(2) Attn=`nvfp4`, Core Attn=`atlas3`, embed/lm_head=`nvfp4` | `12.18 GB` / `11.35 GiB` (3 sh) | `12.00 GiB` | `7.42 GiB` | `0.1415` / `0.8929` / `0.9553` / `0.781` | V100 (`sm_70`) |

*Note: `atlas-14g` was evaluated on RTX PRO 6000 (`sm_120a`), while `atlas-17g` and `atlas-11g` were evaluated on V100 (`sm_70`); cross-row parity and VRAM entries are not hardware-matched.*

</details>

<details>
<summary>Evidence gaps and known limitations</summary>

## What We Cannot Say

- `certifies_zero_unknowns: false`. This repository publishes quantized weight shards, config/tokenizer metadata, and summary README measurements; it does not establish general task quality equivalence, safety, or runtime correctness across untested workloads or hardware.
- **Target 16 GB–24 GB GPUs and 8K+ contexts are unmeasured here:** Although `atlas-14g` targets 16 GB–24 GB GPUs and the Quick Start passes `--max-ctx 8192`, the only reported measurement for `atlas-14g` is on an NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, BF16 compute path) at `4K` context. Peak VRAM, throughput, and numerical stability on 16 GB–24 GB GPUs, Volta V100 (`sm_70`), 8K–262K contexts, or concurrent serving are not evidenced in this repository.
- **Parity scope is narrow and not against BF16:** Reported teacher-forced parity covers 139 prompt tokens and 32 captured positions (`26/32` top-1 agreement, max KLD `1.6069`) against `nvidia/Qwen3.8-27B-NVFP4` (an already-quantized checkpoint), not BF16 `Qwen/Qwen3.8-27B`. No downstream benchmarks, long-context evaluations, raw measurement logs, pinned `atlas-ingine` commit SHAs, or external-engine baselines (e.g., vLLM, llama.cpp) are included in this repository.
- **Cross-pack hardware confound and disk-vs-VRAM delta:** The Elastic Pack Family table compares `atlas-14g` (`sm_120a`) alongside `atlas-17g` and `atlas-11g` (`sm_70`), mixing GPU architectures and compute paths. The reported `12.64 GiB` peak VRAM @ 4K is below the `12.75 GiB` disk shard total without an in-repo memory-accounting breakdown.
- **Loader and config metadata mismatch:** Weight shards are text-only (zero `visual`/`vision` or `mtp` keys in `model.safetensors.index.json`), whereas `config.json` still carries upstream `nvidia/Qwen3.8-27B-NVFP4` `modelopt` `quantization_config` (with no `ATLAS3` entries), `vision_config`, `language_model_only: false`, and `mtp_num_hidden_layers: 1` (alongside vision/video preprocessor JSONs). Stock `transformers` / `modelopt` loaders cannot consume `ATLAS3` tensors; `atlas-ingine` reads `hf_quant_config.json` and `atlas_elastic_manifest.json`.
- **Omni key retention on `atlas-14g` is unmeasured here:** The `98.90%` Confirm-160 retention figure for `MiniMax-H3` (and pairing notes for `YuE2-3B` / `Qwen3-TTS`) are cited from the separate Omni key ecosystem and are not evidenced specifically on this `atlas-14g` checkpoint in this repository.

</details>

<details>
<summary>Claims, tests and original results</summary>

The table preserves the original test statuses. The current `README.md` differs from its recorded digest, so a full `sha256sum -c SHA256SUMS` check fails on that entry. Step 2 checks every other listed file.

## What We Can Falsify

| Claim | Binary Kill Condition | Status |
|---|---|---|
| The 4 `.safetensors` shards sum to `13,689,792,172` bytes (`12.75 GiB` / `13.69 GB`), and all 4 shard SHA-256 digests match across `atlas_elastic_manifest.json`, `SHA256SUMS`, `model.safetensors.index.json` (`total_size`), and `Atlas3DSS/atlas-ingine` `qwen38_manifest.cpp` (`qwen38_27b_atlas_14g_pin_spec`). | Any downloaded shard size or SHA-256 differs from `atlas_elastic_manifest.json`, `SHA256SUMS`, or `qwen38_manifest.cpp`, or `sha256sum -c SHA256SUMS` exits non-zero on a fresh checkout. | `not yet falsified` |
| `hf_quant_config.json` (`atlas-ingine-elastic` v1.0) assigns `NVFP4` to `embed_tokens`, `lm_head`, boundary MLPs (layers `0..3`, `60..63`), and core attention (`4..59`); `FP8` to boundary attention (`0..3`, `60..63`); and `ATLAS3` to core MLPs (`4..59`). | Inspecting `hf_quant_config.json` or shard tensor metadata shows any layer deviating from this allocation. | `not yet falsified` |
| `model.safetensors.index.json` (2,030 weight keys) excludes all `visual`/`vision` and `mtp` tensors. | Any key in `model.safetensors.index.json` or shard headers contains a `visual`, `vision`, or `mtp` tensor. | `not yet falsified` |
| `config.json` alone describes `atlas-14g`'s `ATLAS3` quantization and text-only weight layout for stock `transformers` / `modelopt` loaders. | `config.json` omits `ATLAS3` (retaining upstream `modelopt` `quantization_config`) or sets `language_model_only: false` with `vision_config` despite zero vision tensors in `model.safetensors.index.json`. | `falsified` |
| Author-reported RTX PRO 6000 (`sm_120a`, BF16 path, 4K context) summary: `12.64 GiB` peak VRAM, teacher-forced parity vs `Qwen3.8-27B-NVFP4` (139 prompt tokens, 32 positions) of KLD mean `0.1323` / p99 `1.4008` / max `1.6069` / cosine `0.9724` / top-1 `26/32` with all finite outputs, `43.09` prefill and `30.01` decode tok/s, and deterministic `ingine-serve` repeat (`28.2–28.7 tok/s`, `cached_tokens=34`). | Re-running the matching `atlas-ingine` harness on `sm_120a` yields non-finite logits, non-deterministic repeat, or metrics diverging beyond measurement variance from reported values. | `not yet falsified` |
| `atlas-14g` loads and serves within 16 GB–24 GB VRAM at `--max-ctx 8192` across listed CUDA architectures (`86;89;120a`, `sm_70`). | Running `ingine-serve --max-ctx 8192` on a 16 GB or 24 GB GPU OOMs or fails deterministic smoke generation. | `untested` |
| Pairing `atlas-14g` with `Atlas3D/Qwen3.8-27B-Omni-Platos-Keys` retains `98.90%` Confirm-160 quality (`MiniMax-H3`) or target quality on `YuE2-3B` / `Qwen3-TTS`. | Evaluating Confirm-160 or audio/speech targets on `atlas-14g` hidden states falls below the cited retention threshold. | `untested` |

</details>

<details>
<summary>Design choices and licensing commitments</summary>

## What We Cannot Falsify

The following are chosen human design, scope, and licensing commitments; they carry zero weight inside formal or empirical verdicts:

- Targeting `atlas-ingine` as the runtime format for `atlas-14g` and stripping `visual` and `mtp` weight tensors to reduce text-only checkpoint footprint toward 16 GB–24 GB GPUs.
- Choosing the 4-layer boundary / 56-layer core precision split (`NVFP4` / `FP8` / `ATLAS3`) over alternative bit-budget allocations.
- Publishing this quantized derivative under Apache-2.0 with attribution to `Qwen/Qwen3.8-27B`, `nvidia/Qwen3.8-27B-NVFP4`, and `Atlas3DSS/atlas-ingine`, and linking sibling Elastic packs, Omni by Atlas collections, and the `nulspec.com/questions/` prior-art call.

</details>

<details>
<summary>Provenance, integrity checks and runtime notes</summary>

## Provenance & Integrity

- Per-shard byte sizes and SHA-256 digests are listed in `atlas_elastic_manifest.json` and compiled into `native/src/backends/qwen38/qwen38_manifest.cpp`.
- All 19 payload, configuration, tokenizer, license, and documentation files in this repository are covered by `SHA256SUMS` (excluding `SHA256SUMS` itself and `.gitattributes`).
- Quantized with `tools/quantize_elastic_qwen38.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).

*(Peak VRAM was measured at 4K context on `sm_120a`; `--max-ctx 8192` VRAM headroom on 16 GB–24 GB GPUs is untested here.)*

</details>

<details>
<summary>Optional pairing with Omni by Atlas and Plato’s Keys</summary>

## Pair With Omni by Atlas (Video & Music Plato's Keys)

Use this **Qwen3.8-27B** Brain to drive `MiniMax-H3` (`50 MiB` half-depth `layer_31` key; `98.90%` Confirm-160 retention cited from the parent Omni key repo — `atlas-14g`-specific retention is untested here), `YuE2-3B` music (`80 MiB`), or `Qwen3-TTS` voice style with zero extra `.safetensors` placed inside this Brain directory.

- **Omni by Atlas Quick Start:** [Omni by Atlas HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)
- **All Qwen3.8-27B Packs & Keys:** [Alibaba Qwen Qwen3.8-27B Collection](https://huggingface.co/collections/Atlas3D/alibaba-qwen-qwen38-27b-brains-omni-keys-6b08ed57e702a2206df7dac7)
- **Matching Key Repo:** [`Atlas3D/Qwen3.8-27B-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Qwen3.8-27B-Omni-Platos-Keys)

```bash
# Pair this Brain + ONLY your chosen target key (example: MiniMax-H3; swap for yue2_music/* as needed)
hf download Atlas3D/Qwen3.8-27B-atlas-14g-ingine --local-dir ./Qwen3.8-27B-atlas-14g-ingine
hf download Atlas3D/Qwen3.8-27B-Omni-Platos-Keys --include "minimax_h3/*" --local-dir ./platos_keys
```

</details>

## Credits & License

- **Base model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **Source quantized checkpoint:** [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (Apache-2.0)
- **Inference engine:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0)

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
