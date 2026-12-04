---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash
tags:
  - sioq
  - apple-silicon
  - metal
  - nax
  - moe
  - lossless
  - deepseek
  - tensorfold
---

# DeepSeek-V4.1-Flash-SiOQ-L0-nax

Lossless **SiOQ-L0** weight pack of `DeepSeek-V4.1-Flash`, pre-swizzled for **Apple Silicon** (**Apple M5 Pro / Max / Ultra** Metal 4.1 NAX `nax` and **Apple M1–M4** Metal 3.2 SIMD `msimd`) with **0 bits of weight loss**.

- **Format Specification & Reference Library:** https://github.com/gilby/sioq
- **Serving Engine (`gilby/TensorFold` fork, `sioq` branch):** https://github.com/gilby/TensorFold/tree/sioq
- **Container ABI:** `.sioq` (`"SIOQ0001"`, `layout_abi = 1 / nax`, 16 KiB zero-copy `mmap`, per-shard `CRC32C`)
- **Wired GPU Footprint:** `~282.1 GiB` (512 GiB unified memory class — `8.9 GiB` smaller than the unaccelerated release engine)
- **Engram Tables:** Excluded from this repository to avoid duplicating ~190 GiB of untouched upstream shards. Point `--engram-dir` at the official upstream `DeepSeek-V4.1-Flash` Engram files (loaded on-demand over NVMe).

## Verified Benchmarks

### Apple M5 Ultra (512 GiB, Metal 4.1 NAX) — Live 5-Way Shootout
*Same serving engine, 44 evaluation prompts, full 129,280-vocab KL divergence, built-in DSpark speculative decoding (`--parallel 8 --context 65536`):*

| Checkpoint / Format | Wired GPU RAM | KL vs Release (mean / med) | HC70 Flips | `sparkDash` 20-Cell GM (`c=1 / c=4 / c=16`) | Prefill `4K / 8K / 16K` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Official Release (`orig`, `A8` act) | 291.0 GiB | `0.0000` / `0.0000` | `0/42` | `119.61` (`88.7 / 120.2 / 179.8`) | `1,228 / 1,410 / 1,514` |
| **`SiOQ-L0-nax` (this repo, `A16` BF16 act)** | **282.1 GiB** | `0.0119` / `0.0007` | **`0/42`** | **`148.44`** (`97.1 / 157.5 / 213.5`) | **`3,052 / 3,732 / 4,147`** |
| `SiOQ-2.9bpw-nax` (256 GiB class) | 210.1 GiB | `0.0124` / `0.0010` | `0/42` | `103.05` (`62.5 / 106.9 / 146.3`) | `1,584 / 1,798 / 1,919` |
| `FITQ-t3` (uniform 3.0 bpw) | 206.8 GiB | `0.0387` / `0.0038` | `0/42` | `76.57` (`47.0 / 75.0 / 126.2`) | `1,900 / 2,260 / 2,480` |
| `TFQ5-3b` (uniform 3.0 bpw) | 212.1 GiB | `0.0372` / `0.0048` | `1/42` | `68.65` (`55.1 / 82.8 / 54.2`) | `788 / 944 / 1,042` |

*Note: `SiOQ-L0-nax` preserves 100% of release weights (`0` bits lost) and evaluates with full BF16 (`A16`) activations instead of dynamic FP8 (`A8`), producing `0.0007` median KL and `0/42` high-confidence flips against `orig`.*

### Apple M3 Ultra (512 GiB, Metal 3.2 SIMD — Zero NAX Required)
The exact same `SiOQ-L0-nax` pack runs natively on Apple M1–M4 Macs via Metal 3.2 SIMD kernels (`281.7 GiB` wired): **`83.83 tok/s`** 20-cell GM (`c=1: 60.24`, `c=4: 86.10`, `c=8: 93.38`, `c=16: 111.51`, structured `c=16: 152.0 tok/s`).

## Quick Start

```bash
hf download unigilby/DeepSeek-V4.1-Flash-SiOQ-L0-nax --local-dir ./DeepSeek-V4.1-Flash-SiOQ-L0-nax

# Clone and build the gilby/TensorFold fork (sioq branch)
git clone -b sioq https://github.com/gilby/TensorFold.git TensorFold-sioq
cd TensorFold-sioq && zig build dsv41-metal-serve -Doptimize=ReleaseFast

TF_DSV41_ENGRAM_DIR=/path/to/DeepSeek-V4.1-Flash-engram \
  ./zig-out/bin/tensorfold-dsv41 serve \
  /path/to/DeepSeek-V4.1-Flash-SiOQ-L0-nax \
  --host 127.0.0.1 --port 8080 --context 65536 --parallel 8
```

## License

Retains the upstream **MIT** license of `DeepSeek-V4.1-Flash`.
