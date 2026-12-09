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

# VX-P6-Uncensored-FITQ-3.7bpw (Calibration-Free FITQ-128, 3.82 bpw) — Native VoltaXceed Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-FITQ-3.7bpw`** is a **calibration-free (zero-imatrix) GGUF-native FITQ-128 Hadamard-trellis quantization** (`60.08 GB` GPU core shards at `3.82 bpw` + `28.80 GB` RAM-resident `IQ4_NL` PLE) of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`), built for **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`feat/qfn-fitq-2p5-4p5` / `>= v0.1.8`).

- **Recipe**: `FITQ_T3P5` (`gate`/`up`/`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 19.18 dB`).
- **Target Hardware**: **64–80 GB VRAM** (`4× V100-16GB` full load, `2× V100-32GB`, or `5× V100-16GB`).
- **Bundled Drafter**: Universal `mtp.vxd` (`1.89 GB`) included; also directly compatible with auxiliary `4+1` drafters ([`karwin7664/vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) and [`karwin7664/vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3)) via VoltaXceed's `Q8_0` embedding/head support.

> [!IMPORTANT]
> **Engine Compatibility**: Uses GGUF-native `FITQ_T2..FITQ_T5` tensor types (`58..63`) decoded natively by **VoltaXceed**. Standard upstream `llama.cpp` does not support FITQ-128 tensor types; for a standard `llama.cpp`-compatible tier, see [`karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL`](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL).

### Verified Quality & V100 Benchmarks (`Q8_0` 307-Position Reference)
- **Teacher-Forced KL vs `Q8_0`**: `KL_mean = 0.01176` · `KL_med = 0.00021` · `argmax = 297/307 (96.7%)`
- **`4× V100-16GB NVLink` (GPU 2 `877 MHz`, GPUs 1/3/4/5 `1,053 MHz`)**: No-MTP `71.24 tok/s` · Native MTP **Strict (`--no-relax`) `116.92 tok/s`** / Relax (`--relax 0.30`) `127.02 tok/s` · `4+1` Aux GPU 1 `vx-p6-ko-dmtp` **Strict `123.46 tok/s`** / Relax `137.21 tok/s` · `R=8` `158.37 tok/s`.
- **Note**: For `4× V100-16GB` (64 GB), `FITQ-3.4bpw` (`55.04 GB`) leaves significantly more KV headroom and runs faster with comparable KL (`0.01124`); choose `3.7bpw` for higher uniform `19.18 dB` SQNR across both `gate`/`up` and `down`.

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
./build-volta/vx chat ./VX-P6-Uncensored-FITQ-3.7bpw-00001-of-00005.gguf --stages auto --no-relax
# OpenAI / Ollama HTTP server
./build-volta/vx serve ./VX-P6-Uncensored-FITQ-3.7bpw-00001-of-00005.gguf --stages auto --host 127.0.0.1 --port 8080
```

- **Inference Engine**: [wjsghk7664/VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) · Model License: **[Qwen Community License 1.0](LICENSE)** (VoltaXceed engine: MIT)

---

<a id="한국어"></a>

## 한국어

**`VX-P6-Uncensored-FITQ-3.7bpw`**는 캘리브레이션 데이터셋(imatrix) 없이 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`)의 MoE 가중치를 아다마르-트렐리스 **FITQ-128**로 양자화하고 밀집 투영층을 무손실 `Q8_0`로 보존한 **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 전용 모델입니다(`60.08 GB` GPU 코어 샤드, `3.82 bpw` + `28.80 GB` RAM 상주 `IQ4_NL` PLE + 공용 `mtp.vxd` 동봉).

- **레시피**: `FITQ_T3P5` (`gate`/`up`/`down`) + lossless `Q8_0` dense projections + `BF16` router (`SQNR 19.18 dB`)
- **권장 하드웨어**: **64–80 GB VRAM** (`4× V100-16GB` full load, `2× V100-32GB`, or `5× V100-16GB`)
- **`Q8_0` 307 포지션 대조 품질**: `KL_mean = 0.01176` · `KL_med = 0.00021` · `argmax = 297/307 (96.7%)`
- **`4× V100-16GB NVLink` (GPU 2 `877 MHz`, GPU 1·3·4·5 `1,053 MHz`)**: No-MTP `71.24 tok/s` · Native MTP **Strict (`--no-relax`) `116.92 tok/s`** / Relax (`--relax 0.30`) `127.02 tok/s` · `4+1` 보조 GPU 1 `vx-p6-ko-dmtp` **Strict `123.46 tok/s`** / Relax `137.21 tok/s` · `R=8` `158.37 tok/s`.
- **참고**: `4× V100-16GB` (64 GB)에서는 `FITQ-3.4bpw` (`55.04 GB`)가 KV 여유와 속도 면에서 유리하며, `3.7bpw`는 `gate`/`up`/`down` 전 구간 균일 `19.18 dB` SQNR이 필요할 때 적합합니다.
- **호환성 안내**: GGUF 네이티브 `FITQ_T2..FITQ_T5` (`58..63`) 타입을 사용하므로 **VoltaXceed** 전용입니다. 보조 GPU `4+1` 드래프터([`vx-p6-ko-dmtp`](https://huggingface.co/karwin7664/vx-p6-ko-dmtp), [`vx-p6-ko-dflash2-gen3`](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3))도 `Q8_0` 임베딩/헤드 경로로 바로 호환됩니다.
