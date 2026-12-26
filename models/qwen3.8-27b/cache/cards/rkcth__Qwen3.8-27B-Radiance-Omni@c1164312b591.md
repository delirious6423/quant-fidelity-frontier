---
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-27B
- z-lab/Qwen3.8-27B-DFlash2
base_model_relation: quantized
tags:
- radiance
- radiance-omni
- omni
- hats
- qwen3.8
- qwen35
- iq8r
- exl3
- ktq
- qad
- w8a8
- gptq
- hadamard
- i6-4r
- dflash2
- vision
- 16gb
- amd
- rocm
- rdna4
- nvidia
- ada
- blackwell
---

# Qwen3.8-27B — Radiance Omni `v3.2.0` (`.omni` 16 GB EXL3 & 32 GB IQ8R + `i6-4r` KV)

![Radiance Omni v3.2.0 BetterBench 26.12.2.2 Speed Shootout](assets/v320_betterbench_speed_shootout.jpg)

Self-verifying, single-file **`.omni` v1.0** bundles of **Qwen3.8-27B** (`16 GB` `EXL3 3.50 bpw QAD` and `32 GB` `IQ8R`) with **DFlash2**, **Vision**, **4 built-in HATS profiles**, certified **asymmetric `i6-4r` / tight-VRAM `i4r` KV cache** across AMD RDNA4 & NVIDIA Ada/Blackwell, and **tiny `.omnipatch` updaters** (`3.8 KiB` for 16 GB, `1.15 MiB` for 32 GB)!

## Highlights (`v3.2.0`)

- **Certified `i6-4r` (32 GB) & Tight-VRAM `i4r` (16 GB) Across AMD RDNA4 + NVIDIA `sm_89` / `sm_120`:**
  - **16 GB EXL3 BetterBench `26.12.2.2` (`1× R9700 @ 15,360 MiB`):** **`130.10 tok/s` `c=1` (`+3.95%` vs Stock)**, **`310.16 tok/s` `c=4` (`+6.63%`)**, **`311.71 tok/s` `c=8` (`+2.46%`)**, and **`+90.88%` usable context (`24,656 → 47,064` tokens, unlocking `pp@32K`)** automatically!
  - **16 GB EXL3 `i6-4r` Certification:** True-BF16 KLD **`0.000048`** (`1.0001×` PPL on AMD; `0.000061` KLD & **`+29.1%` `c=1`** on NVIDIA RTX PRO 6000 `sm_120`, `69.34 t/s` on L40S `sm_89`), `6/6` NIAH, Disjoint-Dev `104/120` vs `i6r` `103/120`.
  - **32 GB IQ8R `i6-4r` Certification:** True-BF16 KLD **`0.000042`** (`1.0001×` PPL), crosses **`202,656` tokens context (`+19.9%`)** on a single 32 GB GPU with `6/6` `32K/64K/128K` NIAH.
- **4 Built-In Per-Request HATS Profiles (BOTH 16 GB & 32 GB!):** `auto` *(default)*, `auto_uncensored`, `prose_en`, and `prose_de` — `32 GB IQ8R` now gains `prose_en` + `prose_de` via a `1.15 MiB` `.omnipatch`!
- **QualityBench (`71.75%` Avg):** `81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6, `89.75%` BFCL, `31.08%` BCB-Hard.

## Verified `v3.2.0` Files & Checksums

| Variant | File | Profiles | Exact Size | SHA-256 |
|---|---|---|---|---|
| **16 GB** `EXL3 3.50 bpw` (`v3`) | [`qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `14,357,881,664 B (13.37 GiB)` | `e8f9c2cfbe490d0a79d10571394352faf619d4701a4a853c1b4f6c11d38f4e42` |
| **32 GB** `IQ8R` (`v7`) | [`qwen3.8-27b-iq8r-dflash-v3.omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-iq8r-dflash-v3.omni) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `30,885,827,392 B (28.76 GiB)` | `7bc0fa5f2aba0014f90df30f3f0acf547d9ceaf28cfd6d4c531aa9f48fff9210` |
| **16 GB** Delta Patch (`v2 → v3`) | [`patches/qwen3.8-27b-exl3-3.50bpw-16gb-v1_to_v2.omnipatch`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/patches/qwen3.8-27b-exl3-3.50bpw-16gb-v1_to_v2.omnipatch) | delta patch | `3,918 B (3.8 KiB)` | `cbadbb38118fca4562b97d8251755283a5b7d633a1c951079838f5f413271bd6` |
| **32 GB** Delta Patch (`v6 → v7`) | [`patches/qwen3.8-27b-iq8r-dflash-v2_to_v3.omnipatch`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/patches/qwen3.8-27b-iq8r-dflash-v2_to_v3.omnipatch) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `1,201,342 B (1.15 MiB)` | `7984e7ca1968ad9fdad5a9ae012dcad49cbea3db5657355b2293befaaa6eb029` |

## Quick Start (`v3.2.0`)

```bash
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.2.0
radiance-omni run qwen3.8-27b         # auto-picks 16gb EXL3 or 32gb IQ8R

# Existing v3.1.x owners: upgrade in seconds with 3.8 KiB / 1.15 MiB .omnipatch!
radiance-omni update --apply qwen3.8-27b
```

## Attribution

Built on **`Qwen/Qwen3.8-27B`**, **`z-lab/Qwen3.8-27B-DFlash2`**, upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**, **`@Hero422`** (EXL3-V3 `mad` quantization), and **`@keptn42`** (`keptn42/radiance-ktq`). See [`RELEASE_NOTES_v3.2.0.md`](https://github.com/rkcth/radiance-omni/blob/v3.2.0/docs/RELEASE_NOTES_v3.2.0.md).
