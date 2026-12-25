---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: qwegn
pipeline_tag: text-generation
tags:
  - qwegn
  - apple-silicon
  - metal
  - quantized
  - tile16
  - hq4a8
  - hq8a8
  - vq2
  - moe
  - long-context
---

# Qwen3.8-Flash-Next · `Tile16 HQ4A8 + HQ8A8` + `VQ2_G32` PLE · Qwegn native pack

A native weight pack for the **[Qwegn inference engine](https://github.com/qwegnai/qwegn)** (**Qwegn `v0.57.0+` required**), a Swift + Metal 4 runtime for Apple Silicon. Combines **zero-legacy `Tile16` mixed Hadamard quantization (`HQ4A8_G64` MoE + `HQ8A8_G64` sensitive GDN/HC/shared trunk, `69.92 GiB`)** with **`QNGRAM v3 VQ2_G32` 2-bit `e-means` Per-Layer Embedding (PLE) tables (`27.13 GiB`)** — fitting **100% resident in Metal GPU RAM on a 128 GB Mac** (**`193.7 tok/s` `llmprobe` `DFlash 2` predictable / `114.2 tok/s` sustained decode / `2,304 tok/s` prefill / `291/291 (100%)` conformance / `77/88 (87.5%)` agentic**) while cutting 48-layer BF16 forward KL by **`2.80×`** (`0.01539` vs `0.04309`, `95.81%` top-1 agreement).

<p align="center"><img src="media/qwegn_model_flash_next.png" alt="Qwen3.8-Flash-Next Tile16 Mixed + VQ2 PLE on Qwegn" width="960"></p>

> This pack uses Qwegn's `QWP1` + `QNGRAM v3` containers and requires **Qwegn `v0.57.0+`** (native `Tile16` HyperConnection and `T=1` MoE `gateup_r1` kernels). It is not a safetensors, GGUF, or MLX checkpoint.

## At a glance

| Property | Value |
| :--- | :--- |
| Upstream model | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) @ `7ecef55a2e549814c62143fcf8b5be457695e3b9` |
| Minimum engine version | **Qwegn `v0.57.0+`** |
| Parameters | `128.80 B` `.qwp` backbone (`1,527` tensors) + `320,001,536 × 160` N-gram PLE rows |
| Architecture | 48-layer flagship hybrid MoE: 12 Query-Aware Sparse Attention (QSA) + 36 Gated-DeltaNet (GDN) layers, 512 experts (10 routed + 1 shared active), 4-branch Hyper-Connections (HC), 4-gram PLE, MTP-3 head, vision tower |
| Total size on disk | **97.05 GiB** (`69.92 GiB` `model.qwp` + `27.13 GiB` `ngram.bin`) |
| Quantization | Mixed `Tile16`: `HQ4A8_G64` (`95.66%`) + `HQ8A8_G64` (`1.42%`) + `HQ_G64`/`HQ_G32` (`2.02%`) + `BF16` (`0.90%`) |
| PLE N-gram table | `QNGRAM v3 VQ2_G32` (`90 B/row`, 2-bit spherical `e-means` codebook, `320M` rows) |
| Native context | 262,144 tokens; verified to **1,048,576 (1M) tokens** with native QSA / LSA (`model.qlsa` included) |

## Quantization overview

All trunk and MoE linear layers use Qwegn's `Tile16_IntNAX` (`16 × G64` swizzled layout) with 32-point Walsh-Hadamard activation rotation, eliminating legacy `q4g` trunk tensors:

- **`HQ4A8_G64` (`95.66%`, `542` tensors, `123.21 B` params):** All routed MoE `gate_up` and `down` 3D expert stacks plus standard dense projections (`4.50 bpw`).
- **`HQ8A8_G64` (`1.42%`, `135` tensors, `1.83 B` params):** Precision-critical layers selected by 48-layer Hessian/KL sensitivity — top-20 GDN layers (`in_proj_qkvz` + `out_proj`), all Hyper-Connection (`hc.down` / `hc.up`), shared expert projections, and sensitive attention/projection planes (`8.50 bpw`).
- **`HQ_G64` / `HQ_G32` (`2.02%`, `18` tensors, `2.61 B` params):** Output `lm_head` (`HQ_G64`) and QSA/GDN small control projections (`HQ_G32`).
- **`BF16` (`0.90%`, `832` tensors, `1.16 B` params):** Embeddings, vision tower, norms, and MoE/HC routers.
- **`QNGRAM v3 VQ2_G32` (`27.13 GiB`):** External 4-gram PLE table quantized to 2-bit `e-means` (`90 B/row`); runs 100% resident in Metal GPU RAM or streams from NVMe via `--stream-ngrams`.

## 48-layer BF16 fidelity & `llmprobe --full` (Qwegn `v0.57.0+`)

Measured on Apple M5 Max (`Mac17,6`, 128 GB unified memory, 40-core Apple10 NAX GPU, macOS 26.2+), `--kv-mode q4 --no-stream-ngrams --mtp-backend dflash2 --mtp-drafts 7` with [`Qwen3.8-Flash-Next-DFlash2-QWP_8`](https://huggingface.co/qwegnai/Qwen3.8-Flash-Next-DFlash2-QWP_8):

| Metric | `Qwen3.8-Flash-Next-QWP-Mixed` (`Tile16`) | Legacy `QAT-QWP_4` (`HQ4_G64` + `DFlash2-QWP_4`) |
| :--- | :---: | :---: |
| 48L BF16 Forward KL (`13,743` tok) | **`0.01539`** (**`2.80×` lower**) | `0.04309` |
| 48L Top-1 / Top-5 vs BF16 | **`95.81%` / `99.97%`** | `92.37%` / `99.90%` |
| `llmprobe --full` Conformance | **`291 / 291 (100%)`** | `291 / 291 (100%)` |
| `llmprobe --full` Capability & Fidelity | **`100% strong` · `100%` (`36/36`)** | `100% strong` · `100%` (`36/36`) |
| `llmprobe --full` Agentic | **`77 / 88 (87.5%)`** | `75 / 88 (85.2%)` |
| `llmprobe` Sustained Decode | **`114.2 tok/s`** (`114.2 → 117.0`) | `105.3 tok/s` (`105.3 → 108.3`) |
| `llmprobe` Prefill (`10.4K` / unseen) | **`2,219.7 / 2,304.0 tok/s`** | `2,045.2 / 2,154.2 tok/s` |
| `llmprobe` Context Scaling (`8.2K` / `16.3K` / `32.9K` / `65.5K`) | **`136.7 / 138.2 / 132.2 / 148.2 tok/s`** | `113.3 / 106.4 / 107.3 / 132.1 tok/s` |
| `llmprobe` `DFlash 2` Predictable / Novel | **`193.7 / 89.8 tok/s`** (`2.16×`) | `161.2 / 87.1 tok/s` (`1.85×`) |
| Paired Server `DFlash 2` (`code` / `math` / `pred`) | **`178.2–184.4 / 177.1 / 239.4 tok/s`** | `146.3 / 154.6 / 201.9 tok/s` |
| `12K` 3-Needle Passkey Recall | **`3 / 3` verbatim (`100%`)** | `3 / 3` verbatim (`100%`) |

## Quick start

Requires **Qwegn `v0.57.0+`** ([https://github.com/qwegnai/qwegn](https://github.com/qwegnai/qwegn)):

```bash
qwg pull qwegnai/Qwen3.8-Flash-Next-QWP-Mixed
qwg pull qwegnai/Qwen3.8-Flash-Next-DFlash2-QWP_8

# Maximum speed (GPU-resident 27.1 GiB VQ2 PLE + DFlash 2 QWP_8 on 128 GB Mac)
qwg serve ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed \
  --kv-mode q4 --lsa-mode auto --no-stream-ngrams \
  --mtp-backend dflash2 --dflash-draft-pack ~/.qwg/models/Qwen3.8-Flash-Next-DFlash2-QWP_8

# Low-memory mode (-28.5 GiB RAM saved: streams VQ2 PLE from NVMe, vision off)
qwg serve ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed \
  --kv-mode q4 --lsa-mode auto --stream-ngrams --no-load-vision --evict-prefill-scratch always
```

## License and attribution

Apache-2.0, inherited from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next). Quantized by the Qwegn team.
