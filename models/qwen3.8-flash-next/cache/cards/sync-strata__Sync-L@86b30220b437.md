---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- qwen3.8-flash-next
- moe
- sync-strata
- experimental
---

# Qwen3.8-Flash-Next Sync-L (experimental)

A re-quantized expert pack of **Qwen3.8-Flash-Next** for one consumer GPU, the largest of the four Sync models
(Sync-XS, Sync-S, Sync-M, Sync-L). It runs only on **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata)** 0.2.0 or later
(a fork of [Strata](https://github.com/Niko1221/Strata)). **This is not a GGUF: it does not load in llama.cpp or upstream Strata.**

Recommended for: **PCs with 64 GB of RAM or more**.

## What was done

- The routed experts were re-quantized to the same trellis format as the other Sync models (Gyro / QTIP family), with
  more bits for the experts than Sync-M. The pack also carries the dense weights that the engine reads from it.
- The remaining weights (embeddings, the n-gram/PLE table and so on) are not in this repository: they are in the
  shared parts, [hiru2005/Sync-shared](https://huggingface.co/hiru2005/Sync-shared), which every Sync model uses.

## Files

Total: **47.59 GB (44.32 GiB)**, plus the shared parts (about 33.5 GB).

| File | Size | What |
|---|---:|---|
| `MANIFEST.json` | 3,599 B | Index of the pack (file names, sizes, checksums) |
| `r1q2_pack.json` | 257 B | Pack description read by the engine |
| `compat-bf16.json` | 36,116 B | Layout and conversion tables read by the engine |
| `conversions.json` | 151,849 B | Layout and conversion tables read by the engine |
| `dense_nq.txt` | 2,013 B | Layout and conversion tables read by the engine |
| `experts_k.txt` | 358,331 B | Layout and conversion tables read by the engine |
| `hadamard.txt` | 8,938 B | Layout and conversion tables read by the engine |
| `index.txt` | 93,669 B | Layout and conversion tables read by the engine |
| `native_experts.txt` | 3,552 B | Layout and conversion tables read by the engine |
| `r1q2.txt` | 3,829 B | Layout and conversion tables read by the engine |
| `dense_nq.bin` | 755,548,160 B | Dense weights read by the engine from the pack (second part) |
| `dense.bin` | 1,538,035,200 B | Dense weights read by the engine from the pack |
| `experts.v2.bin` | 45,297,862,656 B | Routed experts (re-quantized) |

## Requirements

- Windows 10/11 or 64-bit Linux, and a CPU with AVX2. Supported GPUs: NVIDIA RTX 30/40 series (driver R580 or newer). The RTX 50 series was confirmed to work on an RTX 5090 (Linux); it has not been checked on Windows. For the other GPUs, see [the GPU table](https://github.com/hiruhiru2005/sync-strata#supported-gpus).
- RAM: see "Recommended for" above. The app picks the model by the RAM installed in the PC; if the free RAM is short it warns you instead of choosing a smaller model. With less RAM, part of the model is read from the SSD and it runs much slower.
- Disk: this pack plus the shared parts (`native-gguf`, `mtp-rt`, `tokenizer`, `mmproj` (optional)). An NVMe SSD is recommended.

## Use with Sync-Strata

The Sync-Strata app downloads this model for you: open the app and pick **Sync-L** in the model list (or let
"auto" choose on a PC with 64 GB of RAM or more). To download by hand, put the files in a folder named `sync-l-sb` inside the app's models folder (`models_dir` in `settings.json`), together with the shared parts.

```
sync settings set model sync-l
sync up
```

## Quality

Measured with eval_v4 (8 domains, 1,400 windows; the teacher is the Q8_0 GGUF of the original model).

| | Sync-L |
|---|---:|
| KL to the original model (lower is better) | 0.1025 |

For comparisons with the other Sync models and with other quantizations, see the [Sync-Strata 0.2.0 release notes](https://github.com/hiruhiru2005/sync-strata/releases/tag/v0.2.0).

## Speed

Measured with Sync-Strata 0.2.0 at R10 (tail skip 0). jbench: decode is the geometric mean of 10 items (English text, Japanese text, code, JSON, copying a text, each at temperature 0 and 0.7); prefill is reading 4k and 32k tokens. Speeds in tok/s.

| PC | decode | prefill 4k | prefill 32k |
|---|---:|---:|---:|
| RTX 3080 12 GB, 32 GB of RAM, Linux (the median of 3 runs) | 37.4 | 974 | 1,955 |
| RTX 5090 32 GB, 123 GB of RAM, Linux (one rented machine; the median of 3 runs) | 256.1 | - | 8,498 |

The RTX 3080 PC has 32 GB of RAM, less than this model is for, so part of the model is read from the SSD. Speed depends strongly on the PC, especially the amount of RAM, the SSD and what else is running.

## Calibration

The quantization was calibrated on public text (code, documentation, encyclopedia articles, several languages, agent
traces) and on some text made from the author's own chat logs. The calibration text is not distributed.

## Credits

- Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team.
- [agentionai](https://huggingface.co/agentionai): the Gyro trellis format and kernels, and the
  [Gyro-S GGUF](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) that the shared parts are cut from.
- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT), which Sync-Strata forks.
- QTIP (Tseng et al., 2024); [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT).

## Support (optional)

Sync-Strata and the Sync models are free. A donation page is at [Ko-fi](https://ko-fi.com/hiruhiru2005): a thank-you only, with nothing in return (no perks, no priority support, no feature promises), and it does not change the license terms.

## License

These files are derived from Qwen3.8-Flash-Next and are under the **Qwen Community License 1.0** (`LICENSE`,
Copyright (c) 2026 Qwen). Keep `LICENSE` with every copy. Commercial products with more than 100 million monthly active
users or US$20 million monthly revenue must show the model name, and a Model-as-a-Service or AI work assistant business
needs a separate license from Qwen for commercial use. Read the full text.
