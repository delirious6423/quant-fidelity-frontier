---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: fitq
pipeline_tag: image-text-to-text
tags:
  - fitq
  - quantized
  - trellis-quantization
  - portable
  - 2x12gb
  - sm_86
  - rtx-3080-ti
  - tensorfold
---

# Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2

**FITQ 1.0 (Fewest-Instruction Trellis Quantization)** public hardware-portable quantized checkpoint of **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**, automatically converted and verified on EPYC2 FITQ Model Factory.

> **Upstream License Attribution**: This derivative quantized checkpoint inherits the original license of **[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (`qwen-community-1.0`). Full upstream license terms are preserved in [`LICENSE`](LICENSE).

---

## Conversion Summary / 변환 요약

| Field | Value |
|---|---|
| **Base Model (원본 모델)** | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| **Format (포맷)** | FITQ 1.0 (`.fitq`, hardware-portable across CUDA `sm_70+` / `sm_80+` / Metal) |
| **VRAM / Sizing Budget (목표 사양)** | **2× 12 GiB (24 GiB total)**, KV `q8` (ref: 2× NVIDIA GeForce RTX 3080 Ti 12GB / `sm_86`) |
| **Effective Bitrate / Size** | `3.25 bpw` / `106.78 GB` |
| **Target Context / Quality** | `256k` / `--quality fast` |
| **Integrity Verification** | `fitq verify PASS` (`SHA-256`: `3fcd387f3cea6906620da789...` — see [`SHA256SUMS.txt`](SHA256SUMS.txt)) |
| **License (라이선스)** | `qwen-community-1.0` ([`LICENSE`](LICENSE)) |
| **Published (UTC)** | `2026-12-13 03:24:58 UTC` |

### Hardware Portability Note
- FITQ 1.0 (.fitq)은 하드웨어 중립 포맷입니다. 동일 VRAM·장수·컨텍스트 변환본을 Ampere(RTX 30/A100)·Ada(RTX 40)·Hopper(H100)·Blackwell(RTX 50)·Volta(V100)·Apple Metal 등 모든 지원 런타임에서 그대로 사용할 수 있습니다.
- Per the [FITQ 1.0 specification](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md), `.fitq` checkpoints are deterministic and **hardware-neutral**: the exact same `.fitq` file runs across supported CUDA (`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_100` / `sm_120`) and Apple Metal runtimes without architecture-specific reconversion. Only the VRAM budget (`2× 12 GiB (24 GiB total)`), context (`256k`), and KV dtype (`q8`) determine the quantization allocation.
- Auto CPU/RAM offload mode (3.25 bpw): requested GPU VRAM budget cannot hold all weights + KV on GPU simultaneously (fitq plan: --vram 12 GiB x 2 cannot fit 180.00B model + 262144 ctx x 1 users (q8 KV = 2.00 GiB/card); even 2-bit needs >= 22.55 GiB/card); quantized for hybrid GPU+CPU/RAM offloading. Converted on EPYC2 (3× Tesla V100 sm_70) using public Volta fork [wjsghk7664/fitq-Volta](https://github.com/wjsghk7664/fitq-Volta) (derived from [Morrowmake/fitq](https://github.com/Morrowmake/fitq), Apache-2.0; bit-exact FITQ 1.0 spec).

## License
All weights are quantized derivatives of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and remain subject to the upstream model's license (`qwen-community-1.0`). See [`LICENSE`](LICENSE) for full terms.
