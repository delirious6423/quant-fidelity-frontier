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
  - q8_0
  - quantized
  - uncensored
  - moe
  - qwen4exp
  - speculative-decoding
  - mtp
  - volta
  - v100
---

# VX-P6-Uncensored-Q8_0 (Full 8-Bit, `8.50 bpw`, Sharded `<20 GB/shard` + 2D `BF16`) — Standard GGUF + Universal `mtp.vxd`

[English](#english) · [한국어](#한국어)

---

<a id="english"></a>

## English

**`VX-P6-Uncensored-Q8_0`** is an **optimized, Hugging-Face-sharded full 8-bit (`8.50 bpw` non-PLE, `133.69 GB` in 7 shards `< 20 GB` each + `28.80 GB` RAM-resident `IQ4_NL` PLE = `162.49 GB` total)** GGUF repack of **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`).

- **Optimized vs. Monolithic `188.2 GB` `Q8_0`**:
  - Converts all remaining 2D `F32` dense matrices to `BF16` (`0` 2D `F32` remaining) and separates the `28.80 GB` `IQ4_NL` PLE table into Shard 8 (`-25.7 GB` total disk/RAM footprint).
  - Splits into `< 20 GB` shards for reliable download and parallel mmap prefetch.
- **100% Standard GGUF Compatibility**: Runs natively on **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** (`>= v0.1.3` Volta `T64` `Q8_0` prefill + AVX2 `4.06 GB/s/core` offload) AND standard `llama.cpp`.
- **Universal `mtp.vxd` Included (`1.89 GB`)**: Drop-in 1-layer speculative drafter (`fingerprint 5a393b88a1ee86be`, `0 mismatches`).

### Verified Benchmarks (`Tesla V100`, `#120` 12-Prompt `512t`, `KV f16`, `relax 0.30`)

| Hardware & Topology | Decode (`+ mtp.vxd`) | S4 Prefill (`pf_hi`) |
|---|---:|---:|
| `4× V100-16GB` (`PP-4`, multi-root `PCIe x8`, `877.5 MHz`) | **`88.14 tok/s`** | 32K **`742.3 tok/s`** |
| `4× V100-16GB NVLink` (single-PLX `Gen3 x16` uplink, `1,053 MHz`) | **`78.69 tok/s`** | 4K `206.2` / 16K **`376.8 tok/s`** |
| `1× V100-32GB` (`PCIe x16`, `877.5 MHz`) | **`49.93 tok/s`** | 32K **`494.3 tok/s`** |
| `1× V100-16GB` (`PCIe x8`, `877.5 MHz`) | **`30.60 tok/s`** | 32K **`392.3 tok/s`** |

### Quickstart with VoltaXceed
```bash
sha256sum -c SHA256SUMS.txt
./build-volta/vx chat ./VX-P6-Uncensored-Q8_0-00001-of-00008.gguf --stages auto
./build-volta/vx serve ./VX-P6-Uncensored-Q8_0-00001-of-00008.gguf --stages auto --host 0.0.0.0 --port 8080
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

**`VX-P6-Uncensored-Q8_0`**은 **[orcarouter/Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored)** (`qwen4exp`)의 **풀 8비트(`8.50 bpw`, 7개 샤드 `133.69 GB` + 8번 샤드 RAM PLE `28.80 GB` = 총 `162.49 GB`)** 최적화 분할본입니다.

- **단일 `188.2 GB` `Q8_0` 대비 최적화**: 잔여 2D `F32` 밀집 행렬을 `BF16`으로 변환하고 `28.80 GB` PLE를 8번 샤드로 분리해 전체 용량을 **`-25.7 GB` 절감**, 샤드당 `< 20 GB`로 분할했습니다.
- **V100 실측 성능**: `4× V100-16GB` 멀티-루트 PCIe x8 **`88.14 tok/s`** (32K `742.3`), `4× V100 NV2` 단일-PLX 업링크(`1,053 MHz`) **`78.69 tok/s`**, `1× V100-32GB` **`49.93 tok/s`**, `1× V100-16GB` **`30.60 tok/s`**.
- **[VoltaXceed](https://github.com/wjsghk7664/VoltaXceed)** 및 표준 `llama.cpp` 100% 호환 + 공용 `mtp.vxd` 동봉.
