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

<!-- XCEED-HUB-BANNER-V1 -->
> ⚡ **Run at native Tensor-Core speed with [CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive GPU Setup & Simulator](https://wjsghk7664.github.io/CUDAXceed/) · [Discussions & Benchmarks](https://github.com/wjsghk7664/CUDAXceed/discussions) · [X (@CudaXceed)](https://x.com/CudaXceed) · [Sponsor](https://github.com/sponsors/wjsghk7664)

<!-- XCEED_CLOUD_DEPLOY_START -->
> **Cloud GPU 1-Click (5-Sec GPU Gate)** · 클라우드 GPU · 云端一键 · クラウド実行 — [1-Click on Vast.ai](https://cloud.vast.ai/create/?template_id=f6573c917af02626ce43018beaf2dbfd&ref_id=901170&hf_model_id=karwin7664%2Fgemma-4-26B-A4B-it-FITQ-4.5bpw) · [Deploy on RunPod](https://runpod.io?ref=f5b5tjov) · [Template & Hardware Gate](https://github.com/wjsghk7664/cudaxceed-cloud)
<!-- XCEED_CLOUD_DEPLOY_END -->

# gemma-4-26B-A4B-it-FITQ-4.5bpw

**FITQ 1.0 (Fewest-Instruction Trellis Quantization)** public hardware-portable quantized checkpoint of **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)**, automatically converted and verified on EPYC2 FITQ Model Factory.

> **Upstream License Attribution**: This derivative quantized checkpoint inherits the original license of **[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)** (`apache-2.0`). Full upstream license terms are preserved in [Upstream Model Card](https://huggingface.co/google/gemma-4-26B-A4B-it).

<!-- XCEED_ECOSYSTEM_LINKS_START -->
### Compatible Xceed Inference Engines · 호환 Xceed 추론 엔진 · 兼容 Xceed 推理引擎 · 対応 Xceed 推論エンジン

| Role / 역할 / 角色 / 役割 | Repository | Target GPU & Scope | Support Tier / 지원 등급 / 支持级别 / サポート区分 |
| :--- | :--- | :--- | :--- |
| **Unified Hub** *(통합 허브 · 统一主仓 · 統合ハブ)* | [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (`sm_61..sm_121a`, MoE + Dense) | ⭐ **Primary Hub** *(통합 허브 · 主仓库 · 統合ハブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`, MoE + Dense) | ✅ **Compatible (`sm_120a/121a` Native · `sm_100a/103a` Portable)** *(호환 `sm_120a/121a` 네이티브 · `sm_100a/103a` 포터블 · 兼容 `sm_120a/121a` 原生 / `sm_100a/103a` 通用 · 互換 `sm_120a/121a` ネイティブ / `sm_100a/103a` ポータブル)* |
| **Quantizer / Tool** *(양자화 도구 · 量化工具 · 量子化ツール)* | [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) | FITQ 1.0 / FITQ-128 trellis quantizer & verifier | 🔧 **Toolchain** *(변환 도구 · 转换工具 · 変換ツール)* |

- **English**: Run this model with the unified [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) hub or any compatible architecture fork above (`Primary` = primary target build; `Compatible` = supported via native or portable CUDA execution per `src/arch/execution_tier.h`).
- **한국어**: 이 모델은 통합 허브 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 또는 위 표의 호환 아키텍처 포크 저장소에서 실행할 수 있습니다 (`Primary` = 기본 타깃 빌드, `Compatible` = `src/arch/execution_tier.h` 기준 네이티브 또는 포터블 CUDA 실행 지원).
- **简体中文**: 本模型可通过统一主仓 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 或上表任意兼容架构分支仓库运行（`Primary` = 首选目标构建；`Compatible` = 依据 `src/arch/execution_tier.h` 支持原生或通用 CUDA 兼容执行）。
- **日本語**: 本モデルは統合ハブ [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) または上表の対応アーキテクチャフォークから実行できます（`Primary` = 主要ターゲットビルド、`Compatible` = `src/arch/execution_tier.h` に基づくネイティブまたはポータブル CUDA 実行に対応）。
<!-- XCEED_ECOSYSTEM_LINKS_END -->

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
