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

# Qwen3.8-27B — `atlas-11g` (v3 pure-`atlas3+nvfp4`, for `atlas-ingine`)

- **Who** — People comparing the three Qwen3.8-27B text packs for a single GPU.
- **What** — The smallest of the three by weight size, with 12.18 GB across three files.
- **Where** — On an NVIDIA GPU with [`atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).
- **When** — Choose `atlas-11g` when you need to reduce memory use and can test the effect of compression on your own prompts.
- **Why** — Compressing all feed-forward layers and most attention layers saved a reported 7.42 GiB of peak memory on a V100 at 4K context.
- **What not to expect** — The name gives no VRAM guarantee. Peak use reached 12.00 GiB on a 32 GB card.

## Engineering spec

### Target system & hardware requirements

- **GPU and VRAM** — The 12–16 GB target remains untested. The author reports 12.00 GiB peak at 4K context on a Tesla V100-PCIE-32GB (`sm_70`, FP16). The files occupy 11.35 GiB on disk. Check free VRAM after driver and display use.
- **Precision** — ATLAS3 covers all feed-forward layers and attention in layers 2–61. NVFP4 covers attention in layers 0, 1, 62 and 63, the embedding and the output head. The pack has no ATLAS2 or FP8 layers.
- **Runtime** — Use `atlas-ingine` `main` with ATLAS3 support and `PinnedVerified` checks. The measurements lack a pinned engine revision. The V100 build uses the `legacy-fp16` preset with CUDA 12.9.
- **Operating system** — The repository specifies no OS or version. The commands assume Bash, `hf`, GNU `sha256sum`, `grep`, Git, CMake, Ninja and an NVIDIA CUDA toolchain.

### Data provenance & known limitations

Atlas used `tools/quantize_elastic_qwen38.py` to compress [NVIDIA’s NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Read `hf_quant_config.json` for precision and `model.safetensors.index.json` for the tensor list. Despite inherited ModelOpt and vision settings in `config.json`, the shards omit vision and multi-token prediction weights.

With one 139-token prompt and the same preceding tokens at each step, the pack and NVIDIA source chose the same next token at **25 of 32 positions**. The repository supplies no raw logs, comparison with the original BF16 weights or long-context task results. The configured 262,144-token limit does not establish usable context on a given GPU.

### How to download, verify and use the model

#### 1. Download the full checkpoint

Run the steps in the same Bash session so `MODEL_DIR` keeps pointing to the download after you change directories.

```bash
MODEL_DIR="$PWD/Qwen3.8-27B-atlas-11g-ingine"
hf download Atlas3D/Qwen3.8-27B-atlas-11g-ingine --local-dir "$MODEL_DIR"
```

#### 2. Verify the files

`SHA256SUMS` records an older `README.md`. The command skips only that entry. Expect **17 files** to report `OK`. Stop on any missing file, mismatch or nonzero exit.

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
<summary>Weight layout, V100 memory use and token agreement</summary>

## Overview

A **12.18 GB** (`11.35 GiB`, 3 shards) pure `ATLAS3` + `NVFP4` (zero 2.5-bit `ATLAS2`) Elastic checkpoint of [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (text-only, derived from [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)) for [**`Atlas3DSS/atlas-ingine`**](https://github.com/Atlas3DSS/atlas-ingine) (`main` branch). Targets **12 GB–16 GB GPUs**, saving **`7.42 GiB`** reported peak VRAM @ 4K vs the `19.42 GiB` V100 NVFP4 baseline while omitting 2.5-bit `ATLAS2` layers (no paired `ATLAS2` comparison trace is bundled in this repository).

- **Precision allocation (`atlas-11g`):** Pure `ATLAS3` + `NVFP4` (zero `ATLAS2`): All MLP = `ATLAS3` (3.5 b/w), Boundary (2) Attention = `NVFP4`, Core Attention = `ATLAS3`, `embed_tokens` / `lm_head` = `NVFP4`.
- **Weight shard bytes:** `12,182,467,884` bytes (SHA-256 pinned in `atlas-ingine` `native/src/backends/qwen38/qwen38_manifest.cpp` as `PinnedVerified`).
- **Scope:** Text-only checkpoint (`visual` and `mtp` tensors excluded).

## Measured Verification (`atlas-11g`)

Author-reported measurements on one V100 (`sm_70`) at 4K context; raw prompts and logs are not stored in this repository.

- **Hardware:** NVIDIA Tesla V100-PCIE-32GB (`sm_70`, FP16 compute path)
- **Weights / Peak VRAM @ 4K:** `11.35 GiB` weights / `12.00 GiB` peak VRAM (`7.42 GiB` saved vs `19.42 GiB` NVFP4 baseline)
- **Teacher-forced parity vs `Qwen3.8-27B-NVFP4` (139 prompt tokens, 32 captured positions):** KLD mean `0.1415`, p99 `0.8929`, max `0.9670`, cosine mean `0.9553`, top-1 agreement `0.781` (`25/32`), all finite
- **Throughput (V100 SM70):** `8.71` prefill tok/s, `7.92` decode tok/s (`4.67 s` load); live `ingine-serve` HTTP smoke PASS (`7.7 tok/s`, deterministic repeat)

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

Note: Rows span different evaluation GPUs (`V100 sm_70` vs `RTX PRO 6000 sm_120a`) and baseline VRAM references (`19.42 GiB` on V100 vs `18.66 GiB` implied by `12.64 + 6.02 GiB` for `atlas-14g`); treat them as per-hardware reports rather than controlled cross-pack benchmarks.

</details>

<details>
<summary>Evidence gaps and known limitations</summary>

## What We Cannot Say

- `certifies_zero_unknowns: false`
- **No raw evaluation artifacts in this repository:** The V100 VRAM, teacher-forced parity, and throughput numbers below are author-reported summaries; no prompt text, logit dumps, benchmark scripts, or HTTP smoke logs are stored in this repository.
- **Narrow parity check against an already-quantized source:** Reported teacher-forced parity covers 32 positions of one 139-token prompt against `nvidia/Qwen3.8-27B-NVFP4` (`25/32` top-1 agreement), not against BF16/FP16 `Qwen/Qwen3.8-27B`. No downstream task benchmarks, held-out perplexity, long-context evaluations, multi-turn stability tests, or refusal/safety evaluations are reported here.
- **Unverified hardware, context-length, and headroom limits:** All `atlas-11g` measurements below come from one `NVIDIA Tesla V100-PCIE-32GB` (`sm_70`, FP16 compute path) at 4K context (`12.00 GiB` peak VRAM). This repository does not establish fit on a physical 12 GB (`11.18 GiB` decimal, or `12.00 GiB` binary minus driver/display overhead) or 16 GB GPU, peak VRAM at the `--max-ctx 8192` Quick Start setting, parity or throughput on Ampere/Ada/Hopper/Blackwell (`sm_86`, `sm_89`, `sm_120a`), comparative token quality against a 2.5-bit `ATLAS2` pack, or speed/quality relative to external engines (`vLLM`, `llama.cpp`).
- **Non-comparable pack-family table rows:** The Elastic Pack Family table combines runs across different GPUs (`V100 sm_70` for `atlas-17g` and `atlas-11g` vs `RTX PRO 6000 sm_120a` for `atlas-14g`) and different baseline VRAM references (`19.42 GiB` on V100 vs `18.66 GiB` implied by `12.64 + 6.02 GiB` for `atlas-14g`); rows are per-hardware reports rather than controlled comparisons.
- **Loader and metadata incompatibilities:** `hf_quant_config.json` defines `387` `ATLAS3` + `15` `NVFP4` layers (zero `FP8`, zero `ATLAS2`) and `model.safetensors.index.json` contains zero `visual` and zero `mtp` tensors, whereas `config.json` retains inherited `nvidia/Qwen3.8-27B-NVFP4` fields (`quant_method: "modelopt"`, 208 `FP8` + 193 `NVFP4`, `language_model_only: false`, `vision_config`, `mtp_num_hidden_layers: 1`) alongside vision preprocessor JSON files and an `fp8` Hub tag. Stock `transformers`, `vLLM`, and `llama.cpp` loaders and multimodal/MTP execution are not tested or supported.
- **Unverified Omni key retention on `atlas-11g`:** The `MiniMax-H3` (`98.90%` Confirm-160 retention), `YuE2-3B`, and `Qwen3-TTS` pairing references point to external repositories; files here do not establish that those retention numbers were measured on `atlas-11g` quantized weights rather than unquantized or `NVFP4` `Qwen3.8-27B`.

</details>

<details>
<summary>Claims, tests and original results</summary>

The table preserves the original test statuses. The current `README.md` differs from its recorded digest, so a full `sha256sum -c SHA256SUMS` check fails on that entry. Step 2 checks every other listed file.

## What We Can Falsify

| Statement | Binary Kill Condition | Status |
|---|---|---|
| The 3 weight shards total `12,182,467,884` bytes (`11.35 GiB`) and match `atlas_elastic_manifest.json`, `model.safetensors.index.json` (`metadata.total_size`), `SHA256SUMS`, and `qwen38_27b_atlas_11g_pin_spec()` in `Atlas3DSS/atlas-ingine@main` (`native/src/backends/qwen38/qwen38_manifest.cpp`). | Any shard byte size differs from `4,494,186,160` / `4,487,928,192` / `3,200,353,532`, or any shard SHA-256 fails to match `atlas_elastic_manifest.json`, `SHA256SUMS`, or `qwen38_manifest.cpp`. | `not yet falsified` |
| `hf_quant_config.json` assigns `387` `ATLAS3` layers (all 64 MLP blocks + layers `2..61` attention) and `15` `NVFP4` layers (`embed_tokens`, `lm_head`, layers `0, 1, 62, 63` attention) with `0` `ATLAS2` and `0` `FP8` layers, and `model.safetensors.index.json` has `0` `visual`/`vision` and `0` `mtp` tensors. | Parsing `hf_quant_config.json` yields any `ATLAS2`/`FP8` layer or counts other than `387` `ATLAS3` / `15` `NVFP4`, or `model.safetensors.index.json` contains any `visual`, `vision`, or `mtp` tensor key. | `not yet falsified` |
| All 17 non-README release files listed in `SHA256SUMS` match their recorded SHA-256 digests (`LICENSE`, shards, configs, tokenizer, and `atlas_elastic_manifest.json`). | `grep -v ' README.md$' SHA256SUMS \| sha256sum -c -` exits non-zero on a clean download. | `not yet falsified` |
| `config.json` reflects the text-only `ATLAS3` + `NVFP4` checkpoint layout without inherited `FP8` or vision configuration. | Inspecting `config.json` shows `quant_method: "modelopt"` with `208` `FP8` targets or `language_model_only: false` with `vision_config` present. | `falsified` |
| On `V100-PCIE-32GB` (`sm_70`, FP16 path) with `atlas-ingine` at 4K context, `atlas-11g` uses `12.00 GiB` peak VRAM, achieves KLD mean `0.1415` / p99 `0.8929` / max `0.9670` / cosine `0.9553` / top-1 `25/32` (`0.781`, all finite) vs `Qwen3.8-27B-NVFP4`, and runs `8.71` prefill / `7.92` decode tok/s (`4.67 s` load; `7.7 tok/s` deterministic HTTP smoke). | Re-running `ingine-bench` / `ingine-serve` on V100 (`sm_70`) at 4K yields non-finite logits, non-deterministic repeat HTTP output, peak VRAM above `12.00 GiB`, or parity/throughput outside reported values. | `untested` |
| `atlas-11g` loads and serves cleanly on physical 12 GB or 16 GB CUDA GPUs (`sm_86`/`sm_89`/`sm_120a`) at `--max-ctx 8192`. | `ingine-serve --engine --model-dir ./Qwen3.8-27B-atlas-11g-ingine --max-ctx 8192` OOMs, fails pin verification, or produces non-finite/corrupt output on a 12 GB or 16 GB GPU. | `untested` |
| `atlas-11g` retains downstream task quality vs `Qwen/Qwen3.8-27B` and reaches `98.90%` Confirm-160 retention when paired with the `MiniMax-H3` `layer_31` Plato's Key. | Running a paired downstream suite vs `Qwen/Qwen3.8-27B` or Confirm-160 with `Atlas3D/Qwen3.8-27B-Omni-Platos-Keys` shows task degradation or Confirm-160 retention below `98.90%`. | `untested` |

</details>

<details>
<summary>Design choices and licensing commitments</summary>

## What We Cannot Falsify

These are chosen human design, scope, and licensing commitments; they carry zero weight inside formal or empirical verdicts:

- **License commitment:** Publishing this quantized checkpoint under `Apache-2.0`, matching upstream `Qwen/Qwen3.8-27B`, `nvidia/Qwen3.8-27B-NVFP4`, and `Atlas3DSS/atlas-ingine`.
- **Precision and scope commitment:** Targeting a 12 GB–16 GB VRAM budget with pure `ATLAS3` + `NVFP4` (omitting 2.5-bit `ATLAS2` layers) and stripping `visual` and `mtp` tensors for text-only inference.
- **Engine targeting commitment:** Pinning shard hashes for `Atlas3DSS/atlas-ingine` (`PinnedVerified`) rather than engineering drop-in compatibility with third-party inference runtimes.
- **Disclosure norm:** Publishing explicit non-claims alongside reported measurements and soliciting prior-art pointers or counterexamples at `nulspec.com/questions`.

</details>

<details>
<summary>Provenance, integrity checks and runtime notes</summary>

## Provenance & Integrity

- Per-shard byte sizes and SHA-256 digests are listed in `atlas_elastic_manifest.json` and compiled into `native/src/backends/qwen38/qwen38_manifest.cpp`.
- 18 of 20 repository files (all weight shards, configs, tokenizer files, manifest, `LICENSE`, and `README.md`) are listed in `SHA256SUMS`; `.gitattributes` and `SHA256SUMS` itself are excluded.
- Quantization profile metadata for `atlas-ingine` is defined in `hf_quant_config.json` (`atlas_elastic`, `387` `ATLAS3` + `15` `NVFP4` layers); `config.json` retains inherited `nvidia/Qwen3.8-27B-NVFP4` ModelOpt (`FP8`/`NVFP4`) and vision fields.
- Quantized with `tools/quantize_elastic_qwen38.py` in [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine).

Note: `SHA256SUMS` covers 18 release files (including `README.md`, excluding `.gitattributes` and `SHA256SUMS` itself). If `README.md` is updated separately from `SHA256SUMS`, verify the 17 checkpoint, config, and tokenizer files with `grep -v ' README.md$' SHA256SUMS | sha256sum -c -`.

Note: Peak VRAM at `--max-ctx 8192` is untested here; the reported `12.00 GiB` peak VRAM was measured at 4K context on V100 (`sm_70`).

</details>

<details>
<summary>Optional pairing with Omni by Atlas and Plato’s Keys</summary>

## Pair With Omni by Atlas (Video & Music Plato's Keys)

Use this **Qwen3.8-27B** Brain to drive `MiniMax-H3` (`50 MiB` half-depth `layer_31` key, `98.90%` Confirm-160 retention), `YuE2-3B` music (`80 MiB`), or `Qwen3-TTS` voice style with zero extra `.safetensors` placed inside this Brain directory. Retention numbers and key-pairing evaluations are reported in the external Omni key repository and have not been verified on `atlas-11g` inside this repository.

- **Omni by Atlas Quick Start:** [Omni by Atlas HF Collection](https://huggingface.co/collections/Atlas3D/omni-by-atlas-6b09daccd0f65e23233163b3)
- **All Qwen3.8-27B Packs & Keys:** [Alibaba Qwen Qwen3.8-27B Collection](https://huggingface.co/collections/Atlas3D/alibaba-qwen-qwen38-27b-brains-omni-keys-6b08ed57e702a2206df7dac7)
- **Matching Key Repo:** [`Atlas3D/Qwen3.8-27B-Omni-Platos-Keys`](https://huggingface.co/Atlas3D/Qwen3.8-27B-Omni-Platos-Keys)

```bash
# Pair this Brain + ONLY your chosen target key (example: MiniMax-H3; swap for yue2_music/* as needed)
hf download Atlas3D/Qwen3.8-27B-atlas-11g-ingine --local-dir ./Qwen3.8-27B-atlas-11g-ingine
hf download Atlas3D/Qwen3.8-27B-Omni-Platos-Keys --include "minimax_h3/*" --local-dir ./platos_keys
```

</details>

## Credits & License

- **Base model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (Apache-2.0)
- **Source quantized checkpoint:** [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) (Apache-2.0)
- **Inference engine:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0)

---

*Open frontier questions & prior-art calls: [nulspec.com/questions](https://nulspec.com/questions/) · Minimal Viable Corpus v1.1 (`btih:6bb952396faccd6d30d9b3e5b76d51b30582cc0b`) — pointers to earlier work or concrete counterexamples are welcome.*
