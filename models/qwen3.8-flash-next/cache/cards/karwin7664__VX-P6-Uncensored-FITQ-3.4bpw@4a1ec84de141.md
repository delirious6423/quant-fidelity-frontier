---
license: other
license_name: qwen-community-1.0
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
  - fitq
  - fitq-128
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
> **Cloud GPU 1-Click (5-Sec GPU Gate)** · 클라우드 GPU · 云端一键 · クラウド実行 — [1-Click on Vast.ai](https://cloud.vast.ai/create/?template_id=f6573c917af02626ce43018beaf2dbfd&ref_id=901170&hf_model_id=karwin7664%2FVX-P6-Uncensored-FITQ-3.4bpw) · [Deploy on RunPod](https://runpod.io?ref=f5b5tjov) · [Template & Hardware Gate](https://github.com/wjsghk7664/cudaxceed-cloud)
<!-- XCEED_CLOUD_DEPLOY_END -->

# VX-P6-Uncensored-FITQ-3.4bpw (Calibration-Free FITQ-128, 3.50 bpw) — Native VoltaXceed Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

<!-- XCEED_ECOSYSTEM_LINKS_START -->
### Compatible Xceed Inference Engines · 호환 Xceed 추론 엔진 · 兼容 Xceed 推理引擎 · 対応 Xceed 推論エンジン

| Role / 역할 / 角色 / 役割 | Repository | Target GPU & Scope | Support Tier / 지원 등급 / 支持级别 / サポート区分 |
| :--- | :--- | :--- | :--- |
| **Unified Hub** *(통합 허브 · 统一主仓 · 統合ハブ)* | [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (`sm_61..sm_121a`, MoE + Dense) | ⭐ **Primary Hub** *(통합 허브 · 主仓库 · 統合ハブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`, MoE + Dense) | ✅ **Compatible (Native)** *(호환 네이티브 · 兼容原生 · 互換ネイティブ)* |
| **Compatible Fork** *(호환 포크 · 兼容分支 · 互換フォーク)* | [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`, MoE + Dense) | ✅ **Compatible (`sm_120a/121a` Native · `sm_100a/103a` Portable)** *(호환 `sm_120a/121a` 네이티브 · `sm_100a/103a` 포터블 · 兼容 `sm_120a/121a` 原生 / `sm_100a/103a` 通用 · 互換 `sm_120a/121a` ネイティブ / `sm_100a/103a` ポータブル)* |
| **Quantizer / Tool** *(양자화 도구 · 量化工具 · 量子化ツール)* | [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) | FITQ 1.0 / FITQ-128 trellis quantizer & verifier | 🔧 **Toolchain** *(변환 도구 · 转换工具 · 変換ツール)* |

- **English**: Run this model with the unified [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) hub or any compatible architecture fork above (`Primary` = primary target build; `Compatible` = supported via native or portable CUDA execution per `src/arch/execution_tier.h`).
- **한국어**: 이 모델은 통합 허브 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 또는 위 표의 호환 아키텍처 포크 저장소에서 실행할 수 있습니다 (`Primary` = 기본 타깃 빌드, `Compatible` = `src/arch/execution_tier.h` 기준 네이티브 또는 포터블 CUDA 실행 지원).
- **简体中文**: 本模型可通过统一主仓 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 或上表任意兼容架构分支仓库运行（`Primary` = 首选目标构建；`Compatible` = 依据 `src/arch/execution_tier.h` 支持原生或通用 CUDA 兼容执行）。
- **日本語**: 本モデルは統合ハブ [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) または上表の対応アーキテクチャフォークから実行できます（`Primary` = 主要ターゲットビルド、`Compatible` = `src/arch/execution_tier.h` に基づくネイティブまたはポータブル CUDA 実行に対応）。
<!-- XCEED_ECOSYSTEM_LINKS_END -->

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-FITQ-3.4bpw`** is a **calibration-free (zero-imatrix) GGUF-native FITQ-128 Hadamard-trellis quantization** (`55.04 GB` GPU core shards at `3.50 bpw` + `28.80 GB` RAM-resident `IQ4_NL` PLE) of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`), built for **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`feat/qfn-fitq-2p5-4p5` / `>= v0.1.8`).

- **Recipe**: `FITQ_T3` (`gate`/`up`) + `FITQ_T3P5` (`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 15.87 / 19.18 dB`).
- **Target Hardware**: **64 GB VRAM Flagship** (`4× V100-16GB`, `16+16+32 GB`, `2× V100-32GB` — supports `128K f16 KV` on `4× 16 GB`).
- **Bundled Drafter**: Universal `mtp.vxd` (`1.89 GB`) included; also directly compatible with auxiliary `4+1` drafters ([`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) and [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)) via VoltaXceed's `Q8_0` embedding/head support.

> [!IMPORTANT]
> **Engine Compatibility**: Uses GGUF-native `FITQ_T2..FITQ_T5` tensor types (`58..63`) decoded natively by **VoltaXceed**. Standard upstream `llama.cpp` does not support FITQ-128 tensor types; for a standard `llama.cpp`-compatible tier, see [`karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL`](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL).

### Verified Quality & V100 Benchmarks (`Q8_0` 307-Position Reference)
- **Teacher-Forced KL vs `Q8_0`**: `KL_mean = 0.01124` · `KL_med = 0.00029` · `argmax = 303/307 (98.7%)`
- **Quality Flagship (Zero Imatrix)**: **`KL_mean = 0.01124`** (**`2.48×` lower** than 300K-imatrix `NL3-CNY256` `0.02789`), **`KL_med = 0.00029`** (`3.93×` lower), and **`argmax = 303/307 (98.7%)`** — surpassing 70.6 GB `T4-IQ4XS` (`98.0%`) at `15.5 GB` less VRAM.
- **`4× V100-16GB NVLink` (`0` misses; GPU 2 `877 MHz`, GPUs 1/3/4/5 `1,053 MHz`)**:
  - **Decode (`512t`, 4-domain)**: No-MTP `103.5 tok/s` · Native MTP **Strict (`--no-relax`) `156.97 tok/s`** / Relax (`--relax 0.30`) `168.99 tok/s` · `4+1` Aux GPU 1 `vx-p6-ko-dmtp` **Strict `156.51 tok/s`** / Relax **`180.11 tok/s`** (`struct_en 215.4`, `code_en 196.6`).
  - **S4 Tensor-Core Prefill (`4K / 32K`, `H2D 0 B`)**: lossless `hilo` **`2,440 / 2,180 tok/s`** · opt-in `pf_hi` **`3,342 / 3,557 tok/s`**.
  - **Long Context**: Verified `128K f16 KV` (`131,072` ctx) directly on `4× V100-16GB` (`98.4%` experts in VRAM).

### Complete 7-Tier FITQ-128 Ladder (`karwin7664`, Zero Imatrix)
| Tier (`karwin7664`) | Core Size (`bpw`) | `KL_mean` vs `Q8_0` (↓) | `KL_med` (↓) | `argmax` (`307` pos) | Recommended VRAM |
|---|---:|---:|---:|---:|---|
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | `37.43 GB` (`2.38`) | `0.03682` | `0.00261` | `293/307` (`95.4%`) | `48 GB` (`3×16G`) |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | `47.50 GB` (`3.02`) | `0.03070` | `0.00053` | `296/307` (`96.4%`) | `64 GB` (`4×16G`) |
| **[VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw)** | `55.04 GB` (`3.50`) | **`0.01124`** | **`0.00029`** | **`303/307` (`98.7%`)** | **`64 GB` Flagship (`128K f16 KV`)** |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | `60.08 GB` (`3.82`) | `0.01176` | `0.00021` | `297/307` (`96.7%`) | `64–80 GB` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | `67.63 GB` (`4.30`) | `0.00731` | `0.00011` | `300/307` (`97.7%`) | `80 GB` (`5×16G`) |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | `72.66 GB` (`4.62`) | `0.00569` | `0.00008` | `301/307` (`98.0%`) | `80–96 GB` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | `82.73 GB` (`5.26`) | `0.00623` | `0.00006` | `302/307` (`98.4%`) | `96 GB` (`6×16G` / `3×32G`) |
| *Ref: `NL3-XXS` (`300K` imatrix)* | `46.5 GB` (`2.97`) | `0.05716` | `0.00166` | `292/307` (`95.1%`) | `48 GB` |
| *Ref: `NL3-CNY256` (`300K` imatrix)* | `55.5 GB` (`3.53`) | `0.02789` | `0.00114` | `298/307` (`97.1%`) | `64 GB` |
| *Ref: `T4-IQ4XS` (standard GGUF)* | `70.6 GB` (`4.36`) | `0.00743` | `0.00010` | `301/307` (`98.0%`) | `80 GB` |

### Quickstart with VoltaXceed
```bash
sha256sum -c SHA256SUMS.txt
# Strict lossless speculative decode (--no-relax)
./build-volta/vx chat ./VX-P6-Uncensored-FITQ-3.4bpw-00001-of-00004.gguf --stages auto --no-relax
# OpenAI / Ollama HTTP server
./build-volta/vx serve ./VX-P6-Uncensored-FITQ-3.4bpw-00001-of-00004.gguf --stages auto --host 127.0.0.1 --port 8080
```

- **Inference Engine**: [wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) · Model License: **[Qwen Community License 1.0](LICENSE)** (VoltaXceed engine: MIT)

---

<a id="한국어"></a>

## 한국어

**`VX-P6-Uncensored-FITQ-3.4bpw`**는 캘리브레이션 데이터셋(imatrix) 없이 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`)의 MoE 가중치를 아다마르-트렐리스 **FITQ-128**로 양자화하고 밀집 투영층을 무손실 `Q8_0`로 보존한 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 전용 모델입니다(`55.04 GB` GPU 코어 샤드, `3.50 bpw` + `28.80 GB` RAM 상주 `IQ4_NL` PLE + 공용 `mtp.vxd` 동봉).

- **레시피**: `FITQ_T3` (`gate`/`up`) + `FITQ_T3P5` (`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 15.87 / 19.18 dB`)
- **권장 하드웨어**: **64 GB VRAM Flagship** (`4× V100-16GB`, `16+16+32 GB`, `2× V100-32GB` — supports `128K f16 KV` on `4× 16 GB`)
- **`Q8_0` 307 포지션 대조 품질**: `KL_mean = 0.01124` · `KL_med = 0.00029` · `argmax = 303/307 (98.7%)`
- **64 GB 품질 플래그십 (imatrix 미사용)**: **`KL_mean = 0.01124`** (300K imatrix `NL3-CNY256` `0.02789` 대비 **`2.48×`↓**), **`KL_med = 0.00029`** (`3.93×`↓), **`argmax = 303/307 (98.7%)`**로 70.6 GB `T4-IQ4XS` (`98.0%`)의 argmax 일치율을 `15.5 GB` 적은 용량에서 상회.
- **`4× V100-16GB NVLink` (미스 `0`; GPU 2 `877 MHz`, GPU 1·3·4·5 `1,053 MHz`)**:
  - **디코드 (`512t`, 4도메인)**: No-MTP `103.5 tok/s` · Native MTP **Strict (`--no-relax`) `156.97 tok/s`** / Relax (`--relax 0.30`) `168.99 tok/s` · `4+1` 보조 GPU 1 `vx-p6-ko-dmtp` **Strict `156.51 tok/s`** / Relax **`180.11 tok/s`** (`struct_en 215.4`, `code_en 196.6`).
  - **S4 텐서 코어 프리필 (`4K / 32K`, `H2D 0 B`)**: 무손실 `hilo` **`2,440 / 2,180 tok/s`** · `pf_hi` **`3,342 / 3,557 tok/s`**.
  - **장기 컨텍스트**: `4× V100-16GB`에서 `128K f16 KV` (`131,072` ctx) 기동 검증 (`98.4%` 전문가 VRAM 상주).
- **호환성 안내**: GGUF 네이티브 `FITQ_T2..FITQ_T5` (`58..63`) 타입을 사용하므로 **VoltaXceed** 전용입니다. 보조 GPU `4+1` 드래프터([`vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), [`vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3))도 `Q8_0` 임베딩/헤드 경로로 바로 호환됩니다.
