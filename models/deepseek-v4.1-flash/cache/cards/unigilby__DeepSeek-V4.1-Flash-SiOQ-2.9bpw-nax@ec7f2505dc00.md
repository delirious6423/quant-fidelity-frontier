---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - sioq
  - apple-silicon
  - metal
  - nax
  - moe
  - mixed-precision
  - trellis
  - deepseek
  - tensorfold
---

# DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax

Histogram-guided heterogeneous mixed-tier **SiOQ-2.9bpw** weight pack of `DeepSeek-V4.1-Flash`, designed for **256 GiB Apple Silicon** Macs (**Apple M5 Ultra** Metal 4.1 NAX `nax` and **Apple M1–M4** Metal 3.2 SIMD `msimd`).

- **Format Specification & Reference Library:** https://github.com/gilby/sioq
- **Serving Engine (`gilby/TensorFold` fork, `sioq` branch):** https://github.com/gilby/TensorFold/tree/sioq
- **Container ABI:** `.sioq` (`"SIOQ0001"`, `layout_abi = 1 / nax`, `SIOQ_TIER_MIXED_EXPERT_BANK`, 16 KiB zero-copy `mmap`, per-shard `CRC32C`)
- **Wired GPU Footprint:** **`210.1 GiB`** (fits comfortably on 256 GiB unified memory with full KV-cache headroom)
- **Engram Tables:** Excluded from this repository to avoid duplicating ~190 GiB of untouched upstream shards. Point `--engram-dir` at the official upstream `DeepSeek-V4.1-Flash` Engram files (loaded on-demand over NVMe).

## How Histogram-Guided Mixed-Tier MoE Works

Using a measured `[40][384]` router activation histogram (`1.34M` tokens, `Gini = 0.7518`), SiOQ packs **three precision tiers inside each MoE expert bank** via 32-byte per-expert descriptors:
- **Top 15% hottest experts:** Untouched **lossless MXFP4** (`4.25 bpw`)
- **Next 25% warm experts:** **`3.00 bpw`** FWHT-128 trellis
- **Cold 60% tail experts:** **`2.50 bpw`** FWHT-128 trellis

This yields **`2.86 bpw` (~`2.9bpw`) storage** while the router sees **`3.54–3.83 bpw` effective active precision** — delivering **3× lower KL divergence** and **+35% to +50% higher concurrent decode throughput** than uniform 3.0 bpw formats at the same memory footprint.

## Verified Benchmarks (Apple M5 Ultra, Live 5-Way Shootout)
*Same serving engine, 44 evaluation prompts, full 129,280-vocab KL divergence, built-in DSpark speculative decoding (`--parallel 8 --context 65536`):*

| Checkpoint / Format | Wired GPU RAM | KL vs Release (mean / med) | KL vs `SiOQ-L0` (mean / med) | HC70 Flips | `sparkDash` 20-Cell GM (`c=1 / c=4 / c=16`) | Prefill `4K / 8K / 16K` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **`SiOQ-2.9bpw-nax` (this repo)** | **210.1 GiB** | **`0.0124` / `0.0010`** | **`0.0217` / `0.0012`** | **`0/42`** | **`103.05`** (`62.5 / 106.9 / 146.3`) | `1,584 / 1,798 / 1,919` |
| `FITQ-t3` (uniform 3.0 bpw) | 206.8 GiB | `0.0387` / `0.0038` | `0.0257` / `0.0044` | `0/42` | `76.57` (`47.0 / 75.0 / 126.2`) | `1,900 / 2,260 / 2,480` |
| `TFQ5-3b` (uniform 3.0 bpw) | 212.1 GiB | `0.0372` / `0.0048` | `0.0360` / `0.0061` | `1/42` | `68.65` (`55.1 / 82.8 / 54.2`) | `788 / 944 / 1,042` |

## Quick Start

```bash
hf download unigilby/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax --local-dir ./DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax

# Clone and build the gilby/TensorFold fork (sioq branch)
git clone -b sioq https://github.com/gilby/TensorFold.git TensorFold-sioq
cd TensorFold-sioq && zig build dsv41-metal-serve -Doptimize=ReleaseFast

TF_DSV41_ENGRAM_DIR=/path/to/DeepSeek-V4.1-Flash-engram \
  ./zig-out/bin/tensorfold-dsv41 serve \
  /path/to/DeepSeek-V4.1-Flash-SiOQ-2.9bpw-nax \
  --host 127.0.0.1 --port 8080 --context 65536 --parallel 8
```

## License

Retains the upstream **MIT** license of `DeepSeek-V4.1-Flash`.
