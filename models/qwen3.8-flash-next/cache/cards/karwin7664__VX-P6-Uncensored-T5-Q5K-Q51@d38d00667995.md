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
  - q5_k
  - q5_1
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
> **Cloud GPU 1-Click (5-Sec GPU Gate)** · 클라우드 GPU · 云端一键 · クラウド実行 — [1-Click on Vast.ai](https://cloud.vast.ai/create/?template_id=f6573c917af02626ce43018beaf2dbfd&ref_id=901170&hf_model_id=karwin7664%2FVX-P6-Uncensored-T5-Q5K-Q51) · [Deploy on RunPod](https://runpod.io?ref=f5b5tjov) · [Template & Hardware Gate](https://github.com/wjsghk7664/cudaxceed-cloud)
<!-- XCEED_CLOUD_DEPLOY_END -->

# VX-P6-Uncensored-T5-Q5K-Q51 (Q5-Class, `5.72 bpw`, 96–128 GB VRAM Tier) — Standard GGUF + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

<!-- XCEED_ECOSYSTEM_LINKS_START -->
### Compatible Xceed Inference Engines · 호환 Xceed 추론 엔진 · 兼容 Xceed 推理引擎 · 対応 Xceed 推論エンジン

| Role / 역할 / 角色 / 役割 | Repository | Target GPU & Scope | Support Tier / 지원 등급 / 支持级别 / サポート区分 |
| :--- | :--- | :--- | :--- |
| **Unified Hub** *(통합 허브 · 统一主仓 · 統合ハブ)* | [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (`sm_61..sm_121a`, MoE + Dense) | ⭐ **Primary Hub** *(통합 허브 · 主仓库 · 統合ハブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`, MoE + Dense) | ⭐ **Primary (Native)** *(주력 네이티브 · 主力原生 · 主要ネイティブ)* |
| **Primary Fork** *(주력 포크 · 主力分支 · 主要フォーク)* | [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`, MoE + Dense) | ⭐ **Primary (`sm_120a/121a` Native · `sm_100a/103a` Portable)** *(주력 `sm_120a/121a` 네이티브 · `sm_100a/103a` 포터블 · 主力 `sm_120a/121a` 原生 / `sm_100a/103a` 兼容 · 主要 `sm_120a/121a` ネイティブ / `sm_100a/103a` 互換)* |

- **English**: Run this model with the unified [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) hub or any compatible architecture fork above (`Primary` = primary target build; `Compatible` = supported via native or portable CUDA execution per `src/arch/execution_tier.h`).
- **한국어**: 이 모델은 통합 허브 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 또는 위 표의 호환 아키텍처 포크 저장소에서 실행할 수 있습니다 (`Primary` = 기본 타깃 빌드, `Compatible` = `src/arch/execution_tier.h` 기준 네이티브 또는 포터블 CUDA 실행 지원).
- **简体中文**: 本模型可通过统一主仓 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 或上表任意兼容架构分支仓库运行（`Primary` = 首选目标构建；`Compatible` = 依据 `src/arch/execution_tier.h` 支持原生或通用 CUDA 兼容执行）。
- **日本語**: 本モデルは統合ハブ [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) または上表の対応アーキテクチャフォークから実行できます（`Primary` = 主要ターゲットビルド、`Compatible` = `src/arch/execution_tier.h` に基づくネイティブまたはポータブル CUDA 実行に対応）。
<!-- XCEED_ECOSYSTEM_LINKS_END -->

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-T5-Q5K-Q51`** is a **100% freshly quantized Q5-class (`5.72 bpw` non-PLE, `90.76 GB` GPU shards + `28.80 GB` RAM-resident `IQ4_NL` PLE = `119.56 GB` total)** quantization of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`) using 100% standard GGUF types (`gate/up = Q5_K`, `down = Q5_1`, all 2D `F32` upgraded to `BF16`) with 300K-token Uncensored imatrix calibration.

- **Fits `6× 16 GB = 96 GB` (`99.1%` VRAM Resident!) & `4× 32 GB = 128 GB`**: Jumps **`2.32×`** over `4× 16 GB` RAM offload, delivering **`151.89 tok/s`** at near-Q5 full quality with `0 mismatches`.
- **100% Standard GGUF Compatibility**: Runs natively on **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`>= v0.1.3` inline AVX2 `Q5_K` `5.48×` offload + Volta Tensor Core prefill) AND standard `llama.cpp`.
- **Universal `mtp.vxd` Included (`1.89 GB`)**: Drop-in 1-layer speculative drafter (`fingerprint 5a393b88a1ee86be`, `0 mismatches`).

### Verified Benchmarks (`V100-SXM2-16GB @ 1,053 MHz`, `#120` 12-Prompt `512t`, `KV f16`, `relax 0.30`)

| Hardware & Mode | VRAM Residency | Decode (`+ mtp.vxd`) | **S4 Prefill `4K / 16K / 32K` (`pf_hi`)** |
|---|---:|---:|---:|
| **`6× V100-16GB`** (`96 GB`, `2 PIX x8 + 4 NV2`, `PP-6`) | **`99.1%`** | **`151.89 tok/s`** (**`2.32×`**) | `481.4 / 986.3 /` **`1,185.5 tok/s`** (`27.7 s`) |
| `4× V100-16GB NVLink` (`64 GB`, `PP-4` RAM offload) | `~66%` | **`65.50 tok/s`** | `380.0 / 719.9 /` **`829.6 tok/s`** (`39.5 s`) |

### Quickstart with VoltaXceed
```bash
sha256sum -c SHA256SUMS.txt
./build-volta/vx chat ./VX-P6-Uncensored-T5-Q5K-Q51-00001-of-00006.gguf --stages auto
./build-volta/vx serve ./VX-P6-Uncensored-T5-Q5K-Q51-00001-of-00006.gguf --stages auto --host 0.0.0.0 --port 8080
```

### VoltaXceed Model Family (`karwin7664`)
- **48 GB VRAM Compact (`2.96 bpw`, `46.5 GB` GPU + `28.8 GB` PLE)**: [karwin7664/VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) (Base) · [karwin7664/VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) (Uncensored — **`187.24 tok/s`** `3×` / **`272.70 tok/s`** `4×`)
- **64 GB VRAM Flagship (`3.55 bpw`, `55.5 GB` GPU + `28.8 GB` PLE)**: [karwin7664/VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) (Base — **`295.50 / 318.64 tok/s`**) · [karwin7664/VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) (Uncensored — **`297.48 / 315.47 tok/s`**, 32K **`5,850 tok/s`**)
- **80 GB VRAM Q4-Class (`4.36 bpw`, `70.6–71.3 GB` GPU + `28.8 GB` PLE)**: [karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) (Standard GGUF — **`183.22 tok/s`** `5× Hyb 1+4`) · [karwin7664/VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) (`NL4_16` — **`173.58 tok/s`** `5× PP-5`)
- **96–128 GB VRAM High-Bit Standard GGUF (`5.72–7.21 bpw`)**: [karwin7664/VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) (`90.8 GB` — **`151.89 tok/s`** `6×`) · [karwin7664/VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) (`114.2 GB` — **`95.02 tok/s`** `4×` / **`87.28`** `6×`)
- **Full 8-Bit Sharded Standard GGUF (`8.50 bpw`)**: [karwin7664/VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) (`133.7 GB` in `<20 GB` shards + `28.8 GB` PLE — **`88.14 / 78.69 tok/s`** `4×`)
- **Custom Korean-Enhanced DFlash2 Drafter (`B=16`)**: [karwin7664/vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) (`1.20 GB`)
- **Inference Engine**: [wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) · Model License: **[Qwen Community License 1.0](LICENSE)** (VoltaXceed engine: MIT)
---

<a id="한국어"></a>

## 한국어

**`VX-P6-Uncensored-T5-Q5K-Q51`**은 Uncensored `Q8_0`에서 **100% 신규 양자화**한 **Q5급(`5.72 bpw`, `90.76 GB` GPU 샤드 + `28.80 GB` RAM 상주 `IQ4_NL` PLE = 총 `119.56 GB`)** 표준 GGUF(`gate/up = Q5_K`, `down = Q5_1`, 2D `F32→BF16`) 모델입니다.

- **`6× V100-16GB (96 GB, 99.1% VRAM 상주, 1,053 MHz)` 실측**: 디코드 **`151.89 tok/s`** (`4×` 오프로드 `65.50` 대비 **`2.32×`**) · S4 프리필 `4K/16K/32K` **`481.4 / 986.3 / 1,185.5 tok/s`** (`27.7 s`).
- **`4× V100-16GB (64 GB RAM 오프로드)` 실측**: 디코드 **`65.50 tok/s`** · 32K 프리필 **`829.6 tok/s`** (`v0.1.3` inline AVX2 `Q5_K` `5.48×` 오프로드 가속).
- **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 및 표준 `llama.cpp` 100% 호환 + 공용 `mtp.vxd` 동봉.
