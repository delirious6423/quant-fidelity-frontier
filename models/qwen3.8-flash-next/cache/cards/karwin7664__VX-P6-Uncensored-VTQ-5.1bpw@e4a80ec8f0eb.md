---
license: other
license_name: qwen-community-license-1.0
license_link: LICENSE
language:
  - en
  - ko
  - zh
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - orcarouter/Qwen3.8-Flash-Next-Uncensored
  - mradermacher/Qwen3.8-Flash-Next-Uncensored-GGUF
pipeline_tag: text-generation
tags:
  - voltaxceed
  - gguf
  - vtq
  - vtq-128
  - quantized
  - uncensored
  - moe
  - qwen4exp
  - speculative-decoding
  - mtp
  - volta
  - v100
---

<!-- XCEED-HUB-BANNER-V1 -->
> ⚡ **Run at native Tensor-Core speed with [CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive GPU Setup & Simulator](https://wjsghk7664.github.io/CUDAXceed/) · [Discussions & Benchmarks](https://github.com/wjsghk7664/CUDAXceed/discussions) · [X (@CudaXceed)](https://x.com/CudaXceed) · [Sponsor](https://github.com/sponsors/wjsghk7664)

<!-- XCEED_CLOUD_DEPLOY_START -->
> **Cloud GPU 1-Click (5-Sec GPU Gate)** · 클라우드 GPU · 云端一键 · クラウド実行 — [1-Click on Vast.ai](https://cloud.vast.ai/create/?template_id=f6573c917af02626ce43018beaf2dbfd&ref_id=901170&hf_model_id=karwin7664%2FVX-P6-Uncensored-VTQ-5.1bpw) · [Deploy on RunPod](https://runpod.io?ref=f5b5tjov) · [Template & Hardware Gate](https://github.com/wjsghk7664/cudaxceed-cloud)
<!-- XCEED_CLOUD_DEPLOY_END -->

# VX-P6-Uncensored-VTQ-5.1bpw (Calibration-Free `VTQ 1.0`, `5.26 bpw`) — Native Volta `sm_70` Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

<!-- XCEED_ECOSYSTEM_LINKS_START -->
### Compatible Xceed Inference Engines · 호환 Xceed 추론 엔진 · 兼容 Xceed 推理引擎 · 対応 Xceed 推論エンジン

| Role / 역할 / 角色 / 役割 | Repository | Target GPU & Scope | Support Tier / 지원 등급 / 支持级别 / サポート区分 |
| :--- | :--- | :--- | :--- |
| **Unified Hub** *(통합 허브 · 统一主仓 · 統合ハブ)* | [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (`sm_61..sm_121a`, MoE + Dense) | ⭐ **Primary Hub** *(통합 허브 · 主仓库 · 統合ハブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`, MoE + Dense) | ✅ **Compatible (`sm_120a/121a` Native · `sm_100a/103a` Portable)** *(호환 `sm_120a/121a` 네이티브 · `sm_100a/103a` 포터블 · 兼容 `sm_120a/121a` 原生 / `sm_100a/103a` 通用 · 互換 `sm_120a/121a` ネイティブ / `sm_100a/103a` ポータブル)* |
| **Quantizer / Tool** *(양자화 도구 · 量化工具 · 量子化ツール)* | [**VTQ**](https://github.com/wjsghk7664/VTQ) | Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer | 🔧 **Toolchain** *(변환 도구 · 转换工具 · 変換ツール)* |

- **English**: Run this model with the unified [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) hub or any compatible architecture fork above (`Primary` = primary target build; `Compatible` = supported via native or portable CUDA execution per `src/arch/execution_tier.h`).
- **한국어**: 이 모델은 통합 허브 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 또는 위 표의 호환 아키텍처 포크 저장소에서 실행할 수 있습니다 (`Primary` = 기본 타깃 빌드, `Compatible` = `src/arch/execution_tier.h` 기준 네이티브 또는 포터블 CUDA 실행 지원).
- **简体中文**: 本模型可通过统一主仓 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 或上表任意兼容架构分支仓库运行（`Primary` = 首选目标构建；`Compatible` = 依据 `src/arch/execution_tier.h` 支持原生或通用 CUDA 兼容执行）。
- **日本語**: 本モデルは統合ハブ [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) または上表の対応アーキテクチャフォークから実行できます（`Primary` = 主要ターゲットビルド、`Compatible` = `src/arch/execution_tier.h` に基づくネイティブまたはポータブル CUDA 実行に対応）。
<!-- XCEED_ECOSYSTEM_LINKS_END -->

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-VTQ-5.1bpw`** is a **calibration-free (zero-imatrix) GGUF v3 VTQ 1.0 (Volta Tensor-Core Lattice Quantization)** build (`82.73 GB` GPU core shards at `5.26 bpw` + `28.80 GB` RAM-resident `IQ4_NL` PLE + universal `mtp.vxd`) of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`, 48 layers), engineered specifically for **NVIDIA Volta (`sm_70`: Tesla V100 & Titan V)** with **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)**.

- **VTQ 1.0 Recipe ([wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ))**: `VTQ_T5` (`gate`/`up`) + `VTQ_T5` (`down`) routed MoE experts (`SQNR 28.37 / 28.37 dB`) + lossless `Q8_0` dense projections + `BF16` router.
- **Volta `sm_70` Direct-HMMA Architecture**: Row-sliceable 128-element GGUF blocks (`Layer 1`) swizzle at load time via $O(1)$ `memcpy` into `[M=8 × K=128]` Volta `mma.sync.aligned.m8n8k4` Quadpair Super-Tiles (`Layer 2`), eliminating shared-memory staging (`0 B` SMEM), warp barriers, 32-bit `IMUL`, and `xsum` residual planes (`0x6000` Direct-HMMA exact `0.0f` centre residual).
- **Target Hardware**: **`96 GB` Near-Lossless Flagship (`6× V100-16GB` / `3× V100-32GB`)** (`+ 28.80 GB` host RAM PLE).
- **Bundled Drafter**: Universal `mtp.vxd` (`1.89 GB`) + `64K` draft vocabulary (`qwen38fn_vocab64k_ids.txt`, `qwen38fn_popularity.txt`) included; also directly compatible with auxiliary `4+1` drafters ([`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) and [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)) via VoltaXceed's `Q8_0` embedding/head path.

> [!IMPORTANT]
> **Engine Compatibility**: Uses GGUF-native `VTQ_T2..VTQ_T5` tensor types (`64..69`) decoded natively by **VoltaXceed**. Standard upstream `llama.cpp` does not support VTQ tensor types; for a standard `llama.cpp`-compatible tier, see [`karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL`](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL).

### Complete 7-Tier `VX-P6-Uncensored-VTQ` Ladder (`karwin7664`, Zero Imatrix)
| Tier (`karwin7664`) | Core Size (`bpw`) | MoE Recipe (`gate,up / down`) | Measured `SQNR` (`gu / dn`) | Recommended VRAM |
|---|---:| :---: |---:|---|
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | `37.43 GB` (`2.38`) | `VTQ_T2 / VTQ_T2` | `10.22 / 10.21 dB` | `48 GB` (`3× V100-16GB` / `2× V100-32GB`) |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | `47.49 GB` (`3.02`) | `VTQ_T2P5 / VTQ_T3` | `12.81 / 16.17 dB` | `64 GB` (`4× V100-16GB` / `2× V100-32GB`) |
| [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) | `55.05 GB` (`3.50`) | `VTQ_T3 / VTQ_T3P5` | `16.17 / 18.93 dB` | **`64 GB` Flagship (`4× V100-16GB` / `2× V100-32GB`, `128K f16 KV`)** |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | `60.08 GB` (`3.82`) | `VTQ_T3P5 / VTQ_T3P5` | `18.93 / 18.93 dB` | `64–80 GB` (`4–5× V100-16GB` / `3× V100-32GB`) |
| [VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) | `67.63 GB` (`4.30`) | `VTQ_T4 / VTQ_T4` | `22.31 / 22.31 dB` | `80 GB` (`5× V100-16GB` / `3× V100-32GB`) |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | `72.66 GB` (`4.62`) | `VTQ_T4 / VTQ_T5` | `22.31 / 28.37 dB` | `80–96 GB` (`5–6× V100-16GB` / `3× V100-32GB`) |
| **[VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw)** | `82.73 GB` (`5.26`) | `VTQ_T5 / VTQ_T5` | `28.37 / 28.37 dB` | **`96 GB` Near-Lossless Flagship (`6× V100-16GB` / `3× V100-32GB`)** |
| *Ref: [`VX-P6-Uncensored-Q8_0`](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0)* | `133.6 GB` (`8.50`) | `Q8_0 / Q8_0` | Reference | Multi-Node / RAM Offload |

### Quickstart with VoltaXceed
```bash
sha256sum -c SHA256SUMS.txt
# Strict lossless speculative decode (--no-relax)
./build-volta/vx chat ./VX-P6-Uncensored-VTQ-5.1bpw-00001-of-00006.gguf --stages auto --no-relax
# OpenAI / Ollama HTTP server
./build-volta/vx serve ./VX-P6-Uncensored-VTQ-5.1bpw-00001-of-00006.gguf --stages auto --host 127.0.0.1 --port 8080
```

- **Format Specification & Codec**: [wjsghk7664/VTQ](https://github.com/wjsghk7664/VTQ) · **Inference Engine**: [wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) · **Model License**: [Qwen Community License 1.0](LICENSE)

---

<a id="한국어"></a>

## 한국어

**`VX-P6-Uncensored-VTQ-5.1bpw`**는 캘리브레이션 데이터셋(imatrix) 없이 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`, 48레이어)의 MoE 가중치를 **NVIDIA Volta (`sm_70`: Tesla V100 및 Titan V)** 전용 **[VTQ 1.0](https://github.com/wjsghk7664/VTQ)** 격자 포맷으로 양자화하고 밀집 투영층을 무손실 `Q8_0`로 보존한 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 전용 모델입니다(`82.73 GB` GPU 코어 샤드, `5.26 bpw` + `28.80 GB` RAM 상주 `IQ4_NL` PLE + 공용 `mtp.vxd` 동봉).

- **레시피**: `VTQ_T5` (`gate`/`up`) + `VTQ_T5` (`down`) (`SQNR 28.37 / 28.37 dB`) + 무손실 `Q8_0` 밀집 투영층 + `BF16` 라우터
- **Volta `sm_70` 전용 `VTQ 1.0` 구조**: 128원소 표준 GGUF 블록(`Layer 1`)을 적재 시 $O(1)$ `memcpy`로 `[8×128]` Volta `mma.m8n8k4` Quadpair 슈퍼타일(`Layer 2`)로 재배열하여 공유 메모리 스테이징(`0 B`), 중심 잔차 보정(`0x6000` Direct-HMMA 무잔차 `0.0f`), 32비트 정수 곱셈(`0-IMUL`)을 모두 제거했습니다.
- **권장 하드웨어**: **96 GB VRAM 실질 무손실 주력** (`6× V100-16GB` / `3× V100-32GB`, 또는 `5× V100-16GB` 경량 RAM 오프로드) (`+ 28.80 GB` 호스트 RAM PLE)
- **호환성 안내**: GGUF 네이티브 `VTQ_T2..VTQ_T5` (`64..69`) 텐서 타입을 사용하므로 **VoltaXceed** 전용입니다. 보조 GPU `4+1` 드래프터([`vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), [`vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3))도 `Q8_0` 임베딩/헤드 경로로 바로 호환됩니다.
- **라이선스**: [Qwen Community License 1.0](LICENSE)
