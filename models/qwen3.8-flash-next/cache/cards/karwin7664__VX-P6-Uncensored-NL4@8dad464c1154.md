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
  - nl4
  - iq4_nl
  - quantized
  - uncensored
  - moe
  - qwen4exp
  - speculative-decoding
  - mtp
  - volta
  - v100
---

# VX-P6-Uncensored-NL4 (Non-Linear 4-Bit `NL4_16`, 80 GB VRAM Tier) — Custom L4 Quantization + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-NL4`** is a **100% freshly quantized non-linear 4-bit (`4.36 bpw` non-PLE, `71.26 GB` GPU shards + `28.80 GB` RAM-resident `IQ4_NL` PLE)** quantization of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`) combining custom `NL4_16` (`gate`/`up` non-linear 16-level codebook) with `IQ4_NL` (`down`), calibrated on 300K Uncensored tokens for **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`>= v0.1.3`).

> [!IMPORTANT]
> **Engine Compatibility**: Uses custom `NL4_16` L4-packed non-linear 4-bit weights decoded natively by **VoltaXceed** (including Volta `sm_70` `T64` shared-unpack MoE prefill). Standard `llama.cpp` does not support `NL4_*` custom types; for a standard `llama.cpp`-compatible 4-bit tier, see **`VX-P6-Uncensored-T4-IQ4XS-IQ4NL`**.

### Verified Benchmarks (`5× V100-SXM2-16GB @ 1,053 MHz`, `1 PIX x8 + 4 NVLink`, `80 GB`, `0` Misses, `0` Mismatches)

| Hardware & Mode | VRAM Misses | Decode (`#120` `512t`, `+ mtp.vxd`) | **S4 Prefill `4K / 16K / 32K` (`pf_hi`)** |
|---|---:|---:|---:|
| `5× V100-16GB` (`80 GB`, `--stages auto` **`PP-5`**) | **`0`** | **`173.58 tok/s`** (`+7.7` vs `T4 PP-5`) | `2,162.4 / 3,526.0 /` **`3,680.2 tok/s`** (`8.91 s`) |
| `5× V100-16GB` (`80 GB`, `--parallel hybrid --split 10` `PIX 1+4`) | **`0`** | **`164.59 tok/s`** | *(use `--stages auto` for S4 prefill)* |

### Quickstart with VoltaXceed
```bash
sha256sum -c SHA256SUMS.txt
./build-volta/vx chat ./VX-P6-Uncensored-NL4-00001-of-00005.gguf --stages auto
./build-volta/vx serve ./VX-P6-Uncensored-NL4-00001-of-00005.gguf --stages auto --host 0.0.0.0 --port 8080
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

**`VX-P6-Uncensored-NL4`**는 Uncensored `Q8_0`에서 **100% 신규 양자화**한 **비선형 4비트(`4.36 bpw`, `71.26 GB` GPU 샤드 + `28.80 GB` RAM 상주 `IQ4_NL` PLE)** **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`>= v0.1.3`) 전용 모델입니다(`gate/up = NL4_16`, `down = IQ4_NL`, 공용 `mtp.vxd` 동봉).

- **`5× V100-16GB (80 GB, 1 PIX + 4 NV2, 1,053 MHz, 미스 0, 0 mismatches)` 실측**:
  - `PP-5`: 디코드 **`173.58 tok/s`** (`T4 PP-5` 대비 **`+7.7 tok/s`** 우위) · S4 프리필 `4K/16K/32K` **`2,162.4 / 3,526.0 / 3,680.2 tok/s`** (`8.91 s`)
  - `Hybrid 1+4` (`PIX`): 디코드 **`164.59 tok/s`**
- 표준 `llama.cpp` 호환이 필요한 경우 표준 4비트 모델인 **`VX-P6-Uncensored-T4-IQ4XS-IQ4NL`**을 선택하세요.
