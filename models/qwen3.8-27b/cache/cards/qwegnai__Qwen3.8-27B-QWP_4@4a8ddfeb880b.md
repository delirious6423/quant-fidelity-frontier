---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: qwegn
pipeline_tag: text-generation
tags:
  - qwegn
  - qwp1
  - apple-silicon
  - metal-4
  - quantized
  - qwp_4
  - w4a8
  - w8a8
  - tile16
  - rtn
  - 4-bit
  - dense
  - latent-sparse-attention
  - long-context
---

# `Qwen3.8-27B-QWP_4` — Qwegn Native Metal 4 Pack (`Tile16_W4A8_G64` RTN)

> **Run on Apple Silicon in 30s (`macOS 26.2+`, M1–M5):** `brew install --cask qwegnai/tap/qwegn` · `qwg pull qwegnai/Qwen3.8-27B-QWP_4` · [qwegn.app](https://qwegn.app)
> Testing on an M1–M5 Mac? Drop your chip, RAM, and `tok/s` in the **Community** tab above (issues & diagnostics: `Settings → General → Copy Redacted Diagnostics`).

Native [`QWP1`](https://github.com/qwegnai/qwegn) **`Tile16_W4A8_G64` RTN + `Tile16_W8A8_G64` head** pack of **[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)** (`37561816e66b5b9153b1b64c10968c18c1e6f4a0`) for **[Qwegn](https://github.com/qwegnai/qwegn)** (`v0.56.0+` / current `master`), a Swift + Metal 4 runtime for Apple Silicon with zero Python or C runtime dependencies.

> This pack uses Qwegn's `QWP1` container (`model.qwp` + `model.qlsa` + `manifest.json`) and loads natively in Qwegn across Apple Silicon `M1`–`M6` Macs. It is not a `safetensors`, `GGUF`, or `MLX` archive.

<p align="center"><img src="media/qwegn_model_qwen38_27b.png" alt="Qwen3.8-27B-QWP_4 Native Metal 4 Overview" width="960"></p>

<p align="center"><img src="media/qwegn_lsa_scaling.png" alt="Qwen3.8-27B on Qwegn with LSA, 64K to 1M tokens" width="960"></p>

Pair it with the matching `Tile16_W4A8_G64` RTN drafters [`qwegnai/Qwen3.8-27B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-DFlash2-QWP_4) (**`67.28 tok/s`** paired `2K` A/B, **`+22.7%`** vs prior drafter) or [`qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4) (**`58.39 tok/s`** paired `2K` A/B, **`+141.3%` / `2.41×`**, peak `161.8 tok/s`) for **bit-exact** block speculative decoding.

## At a glance

| Property | Value |
| :--- | :--- |
| Upstream model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| Parameters | `27.78 B` |
| Architecture (`qwen3_5`) | `64`-layer dense hybrid: `48` Gated-DeltaNet + `16` full-attention layers, `5120` hidden, `24` Q / `4` KV GQA, MTP head, vision tower |
| Quantization | Pure standard-basis `Tile16_W4A8_G64` RTN (`clip_search = false`, affine INT4, group size `64`) for all `504` dense projections + `Tile16_W8A8_G64` for `lm_head` (`1` tensor) + `BF16` for embeddings, norms, and vision tower (`694` tensors) |
| Pack size & checksum | **17.47 GiB** `model.qwp` (`18,759,405,584` bytes, `1,199` tensors, SHA-256 `03bbe3a1a5363f98267eef0592f20e33144d2b0a18f77fdb82ca5ded0d480404`) |
| Weights footprint | **`14.24 GiB`** (`4.50 bpw`, **`-0.93 GiB`** vs prior `HQ4_G32` `15.17 GiB`) · `17.21 GiB` RSS (`q4` KV @ `8K`) · `1.80 s` cold load |
| Native context | `262,144` tokens; long-context extension supported with YaRN + LSA |
| LSA sidecar | ✅ `model.qlsa` included (`3,077.5 KiB`, `3,151,312` B, SVD projections over `16` full-attention layers) |

## Paired Performance & Quality vs Prior `HQ4_G32` Pack

Measured on an idle **Apple M5 Max** (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB unified memory, `585 GB/s` DRAM, `950 GB/s` SLC, macOS 26.2+), paired interleaved A/B (`ctx2k`, `T=0`, `q4` KV, `--no-load-vision`, `allocs=0`) on a quiet GPU:

| Metric | Prior `HQ4_G32` | **`Tile16_W4A8_G64` RTN (this pack)** | Gain / Status |
| :--- | :---: | :---: | :---: |
| Weight footprint | `15.17 GiB` | **`14.24 GiB`** (`4.50 bpw`) | **`-0.93 GiB`** |
| Prefill (`2K` context) | `666–1,030 tok/s` | **`1,000–1,263 tok/s`** | **`+13–22%`** |
| Decode `d=0` (serial) | `29.30 tok/s` | `28.21 tok/s` | `-3.7%` (noise) |
| Decode `MTP d=3` | `69.79 tok/s` (`2K`) | `58.88–62.50 tok/s` (`2K`) · **`79–85.5 tok/s`** (Code-100, `τ=3.65–3.88`) | Verified |
| Decode `DFlash2` (`Qwen3.8-27B-DFlash2-QWP_4`) | `54.82 tok/s` | **`67.28 tok/s`** | **`+22.7%`** |
| Decode `DSpine-b16` (`Qwen3.8-27B-DSpine-b16-QWP_4`) | `24.20 tok/s` | **`58.39 tok/s`** (`62.2%` accept, `56 ms/step`, peak `161.8 tok/s`) | **`+141.3%` (`2.41×`)** |
| `llmprobe` Code-100 (`HumanEval 50` + `MBPP 50`, `--reasoning off`, `T=0`) | `74 / 100` | **`76 / 100`** (`45/50` HE, `31/50` MBPP, `0` stopped, `0` error) | **`+2`** |
| `16K` 3-needle passkey | — | **`3 / 3`** (`stop`, `36` tok, `18.48 s`) | **100% recall** |
| Multi-turn / multi-knob coherence (`5`-scenario check) | — | **`5 / 5` PASS** | **PASS** |
| Speculative greedy parity (`d=0`, `d=3`, `DFlash2`, `DSpine-b16`) | — | **`4 / 4` bit-exact** (`sha=f02cfbdbfe153899`, `0` steady allocs, `0` post-freeze PSO misses) | **Bit-exact** |

## Why `Tile16_W4A8_G64` RTN + `Tile16_W8A8_G64` Head

- **Pure standard-basis INT4 NAX:** Removing Hadamard activation rotation lets dense prefill run directly on Apple10 Metal 4 INT8 NAX matrix units (`1,000–1,263 tok/s` at `2K`, `+13–22%` vs prior `HQ4_G32`) while dropping weight size by `0.93 GiB`.
- **No `clip_search` degradation:** Pure RTN (`clip_search = false`) preserves tail weight fidelity and lifts `Code-100` from `74/100` to **`76/100`** (`45/50` HumanEval, `31/50` MBPP).
- **Precision kept where it counts:** `lm_head` uses symmetric **`Tile16_W8A8_G64`** while embeddings, norms, and the vision tower stay in **`BF16`** (`694` tensors).
- **Matching `model.qlsa` sidecar:** Rebuilt directly from the `Tile16_W4A8_G64` weights using offline SVD (`3,077.5 KiB`, `full_attn_layers = 16`, `index_dim = 64`, `lsa_input_dim = 768`).

*Note: The `qwegn_lsa_scaling.png` chart above shows historical `Qwen3.8-27B` `64K–1M` LSA scaling measurements captured on Qwegn's prior `HQ4_G32` pack as architectural context for Latent Sparse Attention.*

## Quick start

```bash
qwg pull qwegnai/Qwen3.8-27B-QWP_4

# OpenAI-compatible server with LSA (--no-load-vision saves idle ViT RAM)
qwg serve ~/.qwg/models/Qwen3.8-27B-QWP_4 \
  --context-tokens 262144 --kv-mode q4 --lsa-mode auto --no-load-vision

# Pair with DFlash2 drafter
qwg pull qwegnai/Qwen3.8-27B-DFlash2-QWP_4
qwg serve ~/.qwg/models/Qwen3.8-27B-QWP_4 \
  --kv-mode q4 --lsa-mode auto --no-load-vision \
  --dflash-draft-pack ~/.qwg/models/Qwen3.8-27B-DFlash2-QWP_4 --dflash-window 4

# Pair with DSpine-b16 drafter
qwg pull qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4
qwg serve ~/.qwg/models/Qwen3.8-27B-QWP_4 \
  --kv-mode q4 --lsa-mode auto --no-load-vision \
  --mtp-backend dspine --dflash-draft-pack ~/.qwg/models/Qwen3.8-27B-DSpine-b16-QWP_4 --mtp-drafts 5
```

Or download with the Hugging Face CLI: `hf download qwegnai/Qwen3.8-27B-QWP_4 --local-dir ~/.qwg/models/Qwen3.8-27B-QWP_4`.

## Requirements

- macOS 26.2+ recommended on Apple Silicon (`M1`–`M6`; `Apple10` M5+ runs Metal 4 INT8 NAX cooperative-tensor prefill)
- Unified memory for the `17.47 GiB` mapped pack (`14.24 GiB` weights, `17.21 GiB` RSS with `q4` KV @ `8K`), runtime buffers, and KV cache
- **Qwegn `v0.56.0+`** (current `master` build with `Tile16_W4A8_G64` / `Tile16_W8A8_G64` kernels)

## Files

| File | Contents |
| :--- | :--- |
| `model.qwp` | `Tile16_W4A8_G64` RTN + `Tile16_W8A8_G64` head + `BF16` pack (`17.47 GiB`, `18,759,405,584` B, `1,199` tensors) |
| `model.qwp.sha256` | SHA-256 checksum of `model.qwp` |
| `model.qlsa` | `QLSA0001` SVD Latent Sparse Attention sidecar (`3,077.5 KiB`, `16` full-attention layers, `index_dim = 64`) |
| `config.json`, `generation_config.json`, `manifest.json` | Upstream `Qwen3.8-27B` geometry and SHA-256 asset manifest |
| `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `chat_template.jinja` | Tokenizer assets and chat framing template |
| `preprocessor_config.json`, `video_preprocessor_config.json` | Vision/video preprocessor configs |
| `LICENSE`, `README.md`, `media/` | Apache-2.0 license, this model card, and Retina infographics (`SVG` + `PNG`) |

## License and attribution

Apache-2.0, inherited from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B). Quantized by QwegnAI into Qwegn's `QWP1` format; all credit for the base model belongs to its original authors. Measurements were taken on Apple M5 Max (`128 GB`) and will vary with chip, memory, and thermals.
