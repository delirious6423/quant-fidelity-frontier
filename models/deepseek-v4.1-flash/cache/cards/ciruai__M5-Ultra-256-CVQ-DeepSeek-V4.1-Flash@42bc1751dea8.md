---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- cvq
- cvq-v2
- ciru-rcs
- apple-silicon
- m5-ultra
- quantized
- mixture-of-experts
- trellis-quantization
- multimodal
---

<p align="center">
  <img src="https://huggingface.co/ciruai/M5-Ultra-256-CVQ-DeepSeek-V4.1-Flash/resolve/main/assets/cvq-badge.png" width="230" alt="CVQ: Ciru Vector Quantization">
</p>

# M5 Ultra 256 - CVQ-v2 - DeepSeek-V4.1-Flash

**DeepSeek-V4.1-Flash** in **CVQ-v2 (Ciru Vector Quantization — `2.58 bpw` Trellis)**, engineered to run **full 1M-context DeepSeek-V4.1-Flash on a single stock 256 GiB Apple M5 Ultra** with **Ciru RCS** — with zero `sysctl` overrides, native Metal 4.1 lazy vision, and persistent NVMe prefix caching.

- **Fits `1× 256 GiB` stock M5 Ultra (up to full 1M context):** **`180.1 GiB` pinned weights** (`-105.7 GiB` / `-37.0%` vs native MXFP4's `285.83 GiB`), **`191.70 GiB` wired at `256K` context** (~64 GiB OS headroom) and **`207.27 GiB` wired at full `1M` context** via `SwaWinPool` (~48 GiB headroom). Native 189.13 GiB Engram stays `mmap`-backed at `0 GiB` wired RAM.
- **Faster than native MXFP4:** **`55.89 tok/s` plain M=1 (`+5.6%` faster)**, **`102.4 tok/s` real-world 12-task hybrid average (`+5.8%` faster**, up to **`113.6–134 tok/s`** on coding and math; `80.7–86.3 tok/s` prose), and **`5.5 s` warm / `15.7 s` cold load (`~6.7×` faster than MXFP4's `36.8 s`)**.
- **Verified functional & Gold Oracle fidelity:** **`12 / 12` (`100%`)** on executable Python coding, bugfix, multi-step math, and strict JSON/logic tasks (matching native MXFP4), **`+0.64%` overall PPL** across 65,472 held-out tokens (`-0.49%` Code, `-1.57%` Math, `-0.14%` Chat, `93.02%` top-1 / `99.80%` top-10, median KL `0.00250`).

- **Why CVQ, with full charts & comparisons:** [CVQ launch page](https://downloads.ciru.ai/cvq)
- **The engine that runs it:** [Ciru RCS setup guide and downloads](https://downloads.ciru.ai/share/c562af68d9434b33e3139f2950ce0dc0/guide.html)
- **Sibling CVQ checkpoints:** [M5 Ultra 512 - CVQ-v2.3 - Amazon Ergo 1.1T](https://huggingface.co/ciruai/M5-Ultra-512-CVQ-Amazon-Ergo-1.1T) · [M5 Ultra 256 - CVQ - GLM-5.3-Flash](https://huggingface.co/ciruai/M5-Ultra-256-CVQ-GLM-5.3-Flash) · [M5 Ultra 256 - CVQ - Inkling 2 Mini](https://huggingface.co/ciruai/M5-Ultra-256-CVQ-Inkling-2-Mini)

CVQ is a format for one chip family and one engine. These weights load in Ciru RCS on Apple M5 / M6 Silicon (Metal 4.1). They do not load in Transformers, MLX, or llama.cpp.

## At a glance

| | |
|---|---|
| Source model | `deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657f` |
| Format | `ciru_cvq_v2` (`V=2, L=15` 1MAD trellis `0x9E3779B1u`, 256B empirical `int8` LUT, speed-weighted global knapsack `λ=0.30` across 30,720 units, lossless W8 `lm_head`, native FP8 dense/attention/indexer, native MXFP4 3-layer MTP, native `mmap` Engram, native Vision shard) |
| Expert precision | `2.5800` actual bpw (`2.9528` active bpw; `R ∈ {4,5,6,7}`, edge layers `L0,L1,L14,L39` floored at `R >= 5`) |
| Pinned weights (`mtp=on`) | **`180.1 GiB`** (`172.4 GiB` `mtp=off`; native MXFP4 is `285.83 GiB`) |
| Wired Metal (`256K` / `1M` ctx) | **`191.70 GiB` / `207.27 GiB`** on stock `1× 256 GiB` M5 Ultra (`0` `sysctl` edits) |
| Total download size | **`369.50 GiB`** across 48 `.safetensors` shards (`179.47 GiB` text/MoE/MTP + `0.90 GiB` vision + `189.13 GiB` mmap Engram) |
| Minimum hardware | **Single stock `256 GiB` Apple M5 Ultra** (macOS 27.2+) |

## Paired Qualification Scorecard vs Native MXFP4 (Apple M5 Ultra)

| Metric | Native MXFP4 | **CVQ-v2 (`2.58 bpw`)** | Delta |
|---|---:|---:|---:|
| Pinned text / MoE / MTP weights | `285.83 GiB` | **`180.1 GiB`** | **`−105.7 GiB` (`−37.0%`)** |
| Wired Metal @ `256K` / `1M` ctx | `297.44 GiB` *(OOM 256)* | **`191.70 / 207.27 GiB`** | **Fits stock `1× 256 GiB`** |
| Load time (warm / cold) | `36.8 s` | **`5.5 s / 15.7 s`** | **`~6.7×` faster** |
| Plain `M=1` decode | `52.90 tok/s` | **`55.89 tok/s`** | **`+5.6%` faster** |
| 12-task real-world hybrid avg | `96.8 tok/s` | **`102.4 tok/s`** | **`+5.8%` faster** (up to `113.6–134` coding/math) |
| Batch `B=4` / `B=8` hybrid aggregate | `122.90 / 176.98 tok/s` | **`119.41 / 159.98 tok/s`** | `90–97%` of MXFP4 |
| Prefill `4K` / `16K` / `64K` (`INT8-NAX`) | `5,175 / 6,433 / 6,586` | **`4,790 / 5,785 / 5,925`** | `90–93%` of MXFP4 |
| Executable Coding / Math / Logic (`12` tasks) | `12 / 12` (`100%`) | **`12 / 12` (`100%`)** | **Exact parity** |
| 65,472-tok PPL (`3.792` ref) | `3.792` | **`3.817` (`+0.64%`)** | Code `−0.49%`, Math `−1.57%`, Chat `−0.14%` |
| Native Metal 4.1 Vision & NVMe Prefix Cache | Shared engine | **`0 GiB` idle / `128 ms` 256K reload** | `925.6 MiB` lazy vision in `106 ms`; `6.51 GiB/s` reload |

Full per-domain metrics and hardening receipts are in [CIRU_RCS_EDITION.md](CIRU_RCS_EDITION.md).

## Verification

All 48 shards are listed in `SHA256SUMS`:

```sh
shasum -a 256 -c SHA256SUMS
```

## License and attribution

This is a quantized copy of DeepSeek-V4.1-Flash, distributed under the [MIT License](LICENSE). Quantized and published by Ciru. Ciru is not affiliated with DeepSeek.
