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

# VX-P6-Uncensored-VTQ-5.1bpw (Calibration-Free `VTQ 1.0`, `5.26 bpw`) — Native Volta `sm_70` Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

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
