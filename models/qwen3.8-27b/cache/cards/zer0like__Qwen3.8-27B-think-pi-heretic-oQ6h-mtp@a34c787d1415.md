---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE
library_name: mlx
pipeline_tag: image-text-to-text
base_model:
  - zer0like/Qwen3.8-27B-think-pi-heretic-mtp
  - Qwen/Qwen3.8-27B
  - harness-hub/Qwen3.8-27B-think-pi-adapted
tags:
  - mlx
  - omlx
  - oq
  - oq6h
  - oqh
  - apple-silicon
  - qwen3_5
  - qwen3.8
  - heretic
  - ara
  - abliterated
  - decensored
  - uncensored
  - pi
  - harness-adapted
  - thinking
  - mtp
  - vision-language
---

# Qwen3.8-27B-think-pi-heretic-oQ6h-mtp

**`zer0like/Qwen3.8-27B-think-pi-heretic-oQ6h-mtp`** is an Apple Silicon **`oQ6h`** mixed-precision MLX quantization (with native **MTP** and **vision** preserved) of [`zer0like/Qwen3.8-27B-think-pi-heretic-mtp`](https://huggingface.co/zer0like/Qwen3.8-27B-think-pi-heretic-mtp).

> **Important Runtime Requirement (`oQh`):** Because this build uses Hadamard-rotated `oQh` weights (`omlx_oqh` v1), it **requires [`oMLX`](https://github.com/jundot/omlx) (v0.8.0+ with native custom `oQh` Metal kernels)** to load and run. Standalone `mlx-lm` / `mlx-vlm` cannot load `oQh` checkpoints directly.
>
> **Note on HF Parameter Counter (`9B`):** Hugging Face's safetensors parser displays `9B` (`8.66B`) because MLX packs quantized weights into `uint32` (`U32`) tensors without unpacking bit widths. This is still the full **27B-parameter** model (~22.2 GiB / 23.87 GB on disk).

---

## Lineage & Features

1. **Base model:** [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (`Qwen3_5ForConditionalGeneration`, multimodal VLM + 1-layer native MTP draft head)
2. **Pi coding-agent RL adapter (thinking enabled):** [`harness-hub/Qwen3.8-27B-think-pi-adapted`](https://huggingface.co/harness-hub/Qwen3.8-27B-think-pi-adapted) merged in BF16
3. **Decensoring:** [`Heretic`](https://github.com/p-e-w/heretic) v2.1.0 **ARA** (`Trial 32` / 318 trials — **28/100** refusals from 98/100 baseline, **KL divergence = 0.0733**)
4. **Quantization (`oQ6h` + `Preserve MTP weights`):** Quantized with `oMLX` v0.8.4 using fresh `oQe` imatrix calibration + Walsh-Hadamard rotated codes (`oQh`)

---

## Quantization Details (`oq_imatrix_report.json` & `config.json`)

| Property | Value |
| :--- | :--- |
| **Quantization Level** | `oQ6h` (`bits: 6`, `group_size: 64` affine base + `oQh` rotated basis) |
| **Total Safetensors Size** | **22.2 GiB** (`23,865,825,680` bytes across 5 shards) |
| **Non-quant Weight Dtype** | `bfloat16` |
| **oQh Rotated Tensors** | `496` (`0` skipped layers, `hessian_error_reduction: 0.4442`) |
| **Calibration Dataset** | `oqe_code_multilingual` (`128` samples, `seq_length: 512`, fresh imatrix) |
| **MTP Head** | Preserved (`mtp_num_hidden_layers: 1`, quantized to 8-bit alongside `lm_head`) |
| **Vision Encoder** | Preserved (`vision_config` intact) |

---

## Usage (Apple Silicon / `oMLX`)

1. Install/run [`oMLX`](https://github.com/jundot/omlx) (v0.8.0+ with custom `oQh` kernels — e.g., the signed `.app` release or source build via `make install` with Xcode + Metal Toolchain).
2. Download this model into your `oMLX` models directory (e.g. `~/.omlx/models/zer0like/Qwen3.8-27B-think-pi-heretic-oQ6h-mtp`) or pull it from the `oMLX` admin dashboard:
   ```bash
   hf download zer0like/Qwen3.8-27B-think-pi-heretic-oQ6h-mtp \
     --local-dir ~/.omlx/models/zer0like/Qwen3.8-27B-think-pi-heretic-oQ6h-mtp
   ```
3. Enable **Lightning MTP** (`mtp_enabled: true`) in the model's settings inside `oMLX` for native multi-token speculative decoding.