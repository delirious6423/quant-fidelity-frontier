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

# VX-P6-Uncensored-FITQ-5.1bpw (Calibration-Free FITQ-128, 5.26 bpw) — Native VoltaXceed Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-FITQ-5.1bpw`** is a **calibration-free (zero-imatrix) GGUF-native FITQ-128 Hadamard-trellis quantization** (`82.73 GB` GPU core shards at `5.26 bpw` + `28.80 GB` RAM-resident `IQ4_NL` PLE) of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`), built for **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`feat/qfn-fitq-2p5-4p5` / `>= v0.1.8`).

- **Recipe**: `FITQ_T5` (`gate`/`up`/`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 27.95 dB`).
- **Target Hardware**: **96 GB VRAM** (`6× V100-16GB`, `3×/4× V100-32GB`, or `5× V100-16GB` light RAM offload).
- **Bundled Drafter**: Universal `mtp.vxd` (`1.89 GB`) included; also directly compatible with auxiliary `4+1` drafters ([`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) and [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)) via VoltaXceed's `Q8_0` embedding/head support.

> [!IMPORTANT]
> **Engine Compatibility**: Uses GGUF-native `FITQ_T2..FITQ_T5` tensor types (`58..63`) decoded natively by **VoltaXceed**. Standard upstream `llama.cpp` does not support FITQ-128 tensor types; for a standard `llama.cpp`-compatible tier, see [`karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL`](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL).

### Verified Quality & V100 Benchmarks (`Q8_0` 307-Position Reference)
- **Teacher-Forced KL vs `Q8_0`**: `KL_mean = 0.00623` · `KL_med = 0.00006` · `argmax = 302/307 (98.4%)`
- **Near-Q8 Fidelity (`27.95 dB` SQNR)**: **`KL_med = 0.00006`**, `argmax = 302/307 (98.4%)` (`prose_ko_c47`: `KL_mean = 0.000772`, `35/35` exact argmax!).
- **`5× V100-16GB` (`PP-5` + light RAM offload)**: `R=8` concurrent batch `81.09 tok/s` (`99.1%` expert VRAM hit rate); 100% VRAM resident on `6× V100-16GB` (`96 GB`) or `3× V100-32GB`.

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
./build-volta/vx chat ./VX-P6-Uncensored-FITQ-5.1bpw-00001-of-00006.gguf --stages auto --no-relax
# OpenAI / Ollama HTTP server
./build-volta/vx serve ./VX-P6-Uncensored-FITQ-5.1bpw-00001-of-00006.gguf --stages auto --host 127.0.0.1 --port 8080
```

- **Inference Engine**: [wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) · Model License: **[Qwen Community License 1.0](LICENSE)** (VoltaXceed engine: MIT)

---

<a id="한국어"></a>

## 한국어

**`VX-P6-Uncensored-FITQ-5.1bpw`**는 캘리브레이션 데이터셋(imatrix) 없이 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`)의 MoE 가중치를 아다마르-트렐리스 **FITQ-128**로 양자화하고 밀집 투영층을 무손실 `Q8_0`로 보존한 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 전용 모델입니다(`82.73 GB` GPU 코어 샤드, `5.26 bpw` + `28.80 GB` RAM 상주 `IQ4_NL` PLE + 공용 `mtp.vxd` 동봉).

- **레시피**: `FITQ_T5` (`gate`/`up`/`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 27.95 dB`)
- **권장 하드웨어**: **96 GB VRAM** (`6× V100-16GB`, `3×/4× V100-32GB`, or `5× V100-16GB` light RAM offload)
- **`Q8_0` 307 포지션 대조 품질**: `KL_mean = 0.00623` · `KL_med = 0.00006` · `argmax = 302/307 (98.4%)`
- **Q8 근접 고충실도 (`27.95 dB` SQNR)**: **`KL_med = 0.00006`**, `argmax = 302/307 (98.4%)` (`prose_ko_c47`: `KL_mean = 0.000772`, `35/35` 완전 일치).
- **`5× V100-16GB` (`PP-5` + 경량 RAM 오프로드)**: `R=8` 동시 배치 `81.09 tok/s` (`99.1%` VRAM 히트율); `6× V100-16GB` (`96 GB`) 또는 `3× V100-32GB`에서 100% VRAM 상주.
- **호환성 안내**: GGUF 네이티브 `FITQ_T2..FITQ_T5` (`58..63`) 타입을 사용하므로 **VoltaXceed** 전용입니다. 보조 GPU `4+1` 드래프터([`vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), [`vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3))도 `Q8_0` 임베딩/헤드 경로로 바로 호환됩니다.
