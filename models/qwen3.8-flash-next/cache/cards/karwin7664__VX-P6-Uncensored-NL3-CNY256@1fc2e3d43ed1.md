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
  - nl3
  - quantized
  - uncensored
  - abliterated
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
> **Cloud GPU 1-Click (5-Sec GPU Gate)** · 클라우드 GPU · 云端一键 · クラウド実行 — [1-Click on Vast.ai](https://cloud.vast.ai/create/?template_id=f6573c917af02626ce43018beaf2dbfd&ref_id=901170&hf_model_id=karwin7664%2FVX-P6-Uncensored-NL3-CNY256) · [Deploy on RunPod](https://runpod.io?ref=f5b5tjov) · [Template & Hardware Gate](https://github.com/wjsghk7664/cudaxceed-cloud)
<!-- XCEED_CLOUD_DEPLOY_END -->

# VX-P6-Uncensored-NL3-CNY256 — 100% Fresh NL3 Quantization + Universal `mtp.vxd` for VoltaXceed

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

**`VX-P6-Uncensored-NL3-CNY256`** is a **100% freshly quantized** (`copied_from_base_models_bytes = 0`) custom non-linear 3-bit (`NL3_32` / `NL3_8`, column-Nyström rank-256 block-LDLQ) quantization of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`general.architecture == "qwen4exp"`, 48 layers, `512E-K10` MoE) built from the `Q8_0` source specifically for **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`>= v0.1.1`).

> [!IMPORTANT]
> **Engine Compatibility**: Uses custom `NL3_32` / `NL3_8` (L4-packed non-linear 3-bit) expert tensor types (`51` / `53`) decoded natively by **VoltaXceed** CUDA/Tensor Core kernels. Standard `llama.cpp` does not support `NL3_*` custom types.

### Key Highlights
- **100% Freshly Quantized from Uncensored `Q8_0`**: Every dense tensor, all 27 `NL3_32` / `NL3_8` routed MoE layers (300K-token calibrated imatrix + column-Nyström rank-256 Hessian + block-LDLQ), and the `28.8 GB` `IQ4_NL` PLE table (Shard 4) are freshly quantized from `Qwen3.8-Flash-Next-Uncensored-Q8_0` with zero byte borrowing from the Base model.
- **Fits 100% in 64 GB VRAM (0 Expert Misses)**: Shards 1–3 (`55.5 GB`) stay 100% VRAM-resident on 4× V100-16GB (or 64 GB setups), while Shard 4 (`28.8 GB`) PLE is auto-mapped from host RAM page cache.
- **Optimal Universal `mtp.vxd` Included (`1.89 GB`, `+5.01 tok/s` Faster Than Legacy Uncensored Head)**: Empirical testing on `4× V100 NVLink` proved that pairing the official Base-trained 1-layer MTP body with the aligned Base `Q4_K` compact head (`fingerprint 5a393b88a1ee86be`) outperforms the Uncensored-head `.vxd` by **`+5.01 tok/s`** in pure MTP (`297.48` vs `292.47 tok/s`) and **`+10.50 tok/s`** when combined with our custom Gen3 DFlash2 (`315.47` vs `304.97 tok/s`)—with **`0 mismatches`** guaranteed by exact target verification.

### Why `mtp.vxd` Is Included (and Optional DFlash2)
- **Purpose of `mtp.vxd` (1-Layer Speculative MTP)**: MoE single-token decode is strictly HBM-bandwidth bound (`115.22 tok/s` without MTP). `mtp.vxd` drafts 1–7 candidate tokens in `~1.7 ms` using ~0.48 GB/GPU (TP-4 sharded, no extra GPU needed), and the Uncensored target model verifies all candidates in a **single parallel pass**, accepting only target-exact tokens (`0 mismatches`) to deliver **`297.48 tok/s` (`2.58×`)** with zero quality loss.
- **Optional Custom Korean-Enhanced DFlash2 (`vx-p6-ko-dflash2-gen3`)**: Adding a dedicated auxiliary GPU (`4+1`) with our custom `vx-p6-ko-dflash2-gen3` (`block_size=16`) pushes Uncensored throughput to **`315.47 tok/s` (`2.74×`)**, outperforming public `incoai-dflash2` (`304.77 tok/s`) by **`+10.70 tok/s` overall** and **`+16.6 tok/s` on Korean (`288.0` vs `271.4 tok/s`)**.

### Verified Benchmarks (`4× Tesla V100-SXM2-16GB NVLink 2.0 @ 1,053 MHz`, `#120` 12-Prompt `512t`, `KV f16`, `relax 0.30`, `0 mismatches`)

| Drafter Configuration | Overall (`tok/s`) | Speedup | Accepted / Win (`τ`) | Korean Avg | English Avg | KO Prose | EN Prose | KO Code | EN Code | KO Struct | EN Struct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No-MTP (`chain0`) | `115.22` | `1.00×` | `1.000` | `114.9` | `115.6` | `114.9` | `115.5` | `114.7` | `115.8` | `115.0` | `115.4` |
| + Legacy Uncensored-head `mtp.vxd` *(ref)* | `292.47` | `2.54×` | `4.197` | `275.5` | `311.7` | `223.3` | `263.4` | `285.9` | `313.0` | `343.1` | `379.9` |
| + **Included Universal `mtp.vxd`** *(4 GPUs only)* | **`297.48`** | **`2.58×`** | `4.270` | `276.5` | `321.9` | `219.8` | `269.3` | **`293.9`** | `330.2` | `345.1` | `388.1` |
| + `mtp.vxd` + `incoai-dflash2` (`B=16`, 4+1) | `304.77` | `2.65×` | `4.529` | `271.4` | `347.5` | `220.3` | `276.5` | `268.3` | **`393.5`** | `359.0` | `403.9` |
| + `mtp.vxd` + **`vx-p6-ko-dflash2-gen3`** *(4+1, zero-flag)* | **`315.47`** | **`2.74×`** | **`4.621`** | **`288.0`** | **`348.7`** | **`234.9`** | **`277.2`** | `291.4` | `378.8` | **`366.8`** | **`424.3`** |

### Repository Files
| File | Size | Description |
|---|---:|---|
| `VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf` .. `00003-of-00004.gguf` | `55.5 GB` | Freshly quantized dense + attention + `NL3_32`/`NL3_8` routed MoE experts |
| `VX-P6-Uncensored-NL3-CNY256-00004-of-00004.gguf` | `28.8 GB` | Freshly quantized `IQ4_NL` RAM-resident PLE table |
| `mtp.vxd` | `1.89 GB` | Universal 1-layer speculative MTP drafter (`fingerprint 5a393b88a1ee86be`) |
| `qwen38fn_popularity.txt`, `qwen38fn_vocab64k_ids.txt` | `684 KB` | Expert routing popularity (144M routed rows) & 64K compact draft vocab |
| `VX-P6-Uncensored-NL3-CNY256.manifest.json`, `SHA256SUMS.txt` | `4.5 KB` | Complete quantization recipe and verified SHA-256 checksums |

### Quickstart with VoltaXceed
```bash
# Verify file integrity
sha256sum -c SHA256SUMS.txt

# Interactive chat (mtp.vxd is auto-detected)
./build-volta/vx chat ./VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf

# Multi-GPU OpenAI-compatible HTTP server
./build-volta/vx serve ./VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages auto --host 0.0.0.0 --port 8080

# Optional 4+1 hybrid with vx-p6-ko-dflash2-gen3 (zero extra tuning flags on VoltaXceed >= v0.1.2)
VX_DFLASH2_MODEL=/path/to/vx-p6-ko-dflash2-gen3 \
VX_DFLASH2_VOCAB=/path/to/vx-p6-ko-dflash2-gen3/vocab64k_ko_en.txt \
VX_DFLASH2_DEVICE=4 \
  ./build-volta/vx-spec bench ./VX-P6-Uncensored-NL3-CNY256-00001-of-00004.gguf --stages 0,1,2,3 --policies chain7c0.5 --engine-rows 16 --gen 512 --relax 0.30
```

### Credits & License
- Upstream Base Model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License 1.0)
- Upstream Abliterated Model: [orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)
- Source `Q8_0` GGUF: [mradermacher/Qwen3.8-Flash-Next-Uncensored-GGUF](https://huggingface.co/mradermacher/Qwen3.8-Flash-Next-Uncensored-GGUF)
- Inference Engine: [VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)
- License: **[Qwen Community License 1.0](LICENSE)**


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

**`VX-P6-Uncensored-NL3-CNY256`**은 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`Q8_0` 소스)에서 베이스 가중치 차용 없이 **100% 신규 양자화**(`copied_from_base_models_bytes = 0`)한 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 전용 비선형 3비트(`NL3_32`/`NL3_8`, Column-Nyström-256 Block-LDLQ) 모델입니다.

### 핵심 강점
- **100% 독립 신규 양자화**: 30만 토큰 캘리브레이션 imatrix + Column-Nyström-256 Hessian으로 27개 라우팅 MoE 레이어를 `NL3_32`/`NL3_8`로 양자화하고, 샤드 4(`28.8 GB` `IQ4_NL` PLE 테이블)까지 Uncensored `Q8_0`에서 전부 새로 생성했습니다.
- **실측 검증된 최고 성능 공용 `mtp.vxd` 동봉 (`1.89 GB`)**: 동일 환경 실측에서 공용 Base-정합 `mtp.vxd`가 기존 Uncensored 헤드 `mtp.vxd`보다 순수 MTP 기준 **`+5.01 tok/s` (`297.48` vs `292.47 tok/s`)**, 자체 Gen3 DFlash2 결합 시 **`+10.50 tok/s` (`315.47` vs `304.97 tok/s`)** 더 빠르면서 `0 mismatches`로 타겟 모델 출력을 100% 보존합니다.
- **자체 제작 `vx-p6-ko-dflash2-gen3` 결합 시 Uncensored 최고 속도 (`315.47 tok/s`)**: 공개 `incoai-dflash2`(`304.77 tok/s`) 대비 전체 **`+10.70 tok/s`**, 특히 한국어 평균 **`+16.6 tok/s` (`288.0` vs `271.4 tok/s`)** 우위를 달성했습니다.
