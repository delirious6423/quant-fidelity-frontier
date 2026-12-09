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

# VX-P6-Uncensored-T5-Q5K-Q51 (Q5-Class, `5.72 bpw`, 96–128 GB VRAM Tier) — Standard GGUF + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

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
