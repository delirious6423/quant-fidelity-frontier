---
license: apache-2.0
base_model:
  - google/gemma-4-26B-A4B-it
base_model_relation: quantized
library_name: fitq
pipeline_tag: image-text-to-text
tags:
  - fitq
  - quantized
  - trellis-quantization
  - portable
  - 8gb
  - sm_86
  - rtx-3070
  - tensorfold
---

# gemma-4-26B-A4B-it-FITQ-4.5bpw

**FITQ 1.0 (Fewest-Instruction Trellis Quantization)** public hardware-portable quantized checkpoint of **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)**, automatically converted and verified on EPYC2 FITQ Model Factory.

> **Upstream License Attribution**: This derivative quantized checkpoint inherits the original license of **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)** (`apache-2.0`). Full upstream license terms are preserved in [Upstream Model Card](https://huggingface.co/google/gemma-4-26B-A4B-it).

---

## Conversion Summary / 변환 요약

| Field | Value |
|---|---|
| **Base Model (원본 모델)** | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) |
| **Format (포맷)** | FITQ 1.0 (`.fitq`, hardware-portable across CUDA `sm_70+` / `sm_80+` / Metal) |
| **VRAM / Sizing Budget (목표 사양)** | **8 GiB VRAM**, KV `q8` (ref: NVIDIA GeForce RTX 3070 8GB / `sm_86`) |
| **Effective Bitrate / Size** | `4.50 bpw` / `15.95 GB` |
| **Target Context / Quality** | `64k` / `--quality max` |
| **Integrity Verification** | `fitq verify PASS` (`SHA-256`: `9803b9a8d24acedd2f6409fb...` — see [`SHA256SUMS.txt`](SHA256SUMS.txt)) |
| **License (라이선스)** | `apache-2.0` ([Upstream Model Card](https://huggingface.co/google/gemma-4-26B-A4B-it)) |
| **Published (UTC)** | `2026-12-13 23:26:27 UTC` |

### Hardware Portability Note
- FITQ 1.0 (.fitq)은 하드웨어 중립 포맷입니다. 동일 VRAM·장수·컨텍스트 변환본을 Ampere(RTX 30/A100)·Ada(RTX 40)·Hopper(H100)·Blackwell(RTX 50)·Volta(V100)·Apple Metal 등 모든 지원 런타임에서 그대로 사용할 수 있습니다.
- Per the [FITQ 1.0 specification](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md), `.fitq` checkpoints are deterministic and **hardware-neutral**: the exact same `.fitq` file runs across supported CUDA (`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_100` / `sm_120`) and Apple Metal runtimes without architecture-specific reconversion. Only the VRAM budget (`8 GiB VRAM`), context (`64k`), and KV dtype (`q8`) determine the quantization allocation.
- Converted on EPYC2 FITQ Factory using public Volta fork [wjsghk7664/fitq-Volta](https://github.com/wjsghk7664/fitq-Volta) (derived from [Morrowmake/fitq](https://github.com/Morrowmake/fitq), Apache-2.0; bit-exact FITQ 1.0 spec).

## License
All weights are quantized derivatives of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) and remain subject to the upstream model's license (`apache-2.0`). See [Upstream Model Card](https://huggingface.co/google/gemma-4-26B-A4B-it) for full terms.
