---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - gguf
  - moe-pruning
  - reap
  - super-experts
  - english
  - roleplay
  - creative-writing
  - strata
  - llama.cpp
  - qwen4_exp
language:
  - en
---

# Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF

> [GitHub Homepage & One-Prompt Deployment Guide](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2) | [ModelScope Mirror](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF) | [V2 Chinese Track (ZH)](https://huggingface.co/FangZhang5959/Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF)

Zero-training MoE expert pruning 4-tier GGUF collection for the **V2 English balanced track** of **Qwen3.8-Flash-Next** (512 -> **256 / 192** routed experts, top-10 preserved; derived from `Qwen/Qwen3.8-Flash-Next` with the `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch).

> **Why V2-EN? Key Highlights**:
> - **Zero-Disk-Spill 3-bit/4-bit on 32-48 GB PCs**: Unpruned 512-expert `Qwen3.8-Flash-Next` models (including full-weight fine-tunes at `72-104 GiB`) require `64 GB+` RAM for zero-spill operation, crawl at `~2.5-10 tok/s` via SSD expert swapping on 32 GB laptops, or degrade at 1-bit/2-bit. V2-EN shrinks experts by 50%-62.5% (`20.47-30.47 GiB`), achieving **0 expert file reads** across `32G+8G` (128K/64K no-MTP), `32G+12G`, `32G+16G`, `48G+16G` (`48.7-78.4 tok/s` decode, `2,011-2,434 tok/s` 4K prefill), and `64G+` systems.
> - **Half the Experts, No Significant Degradation vs. 512 Anchor**: Against same-lineage unpruned `base_huihui512_iq4xs = 1500` (140q blind eval), both `k256` tiers overlap the anchor's 95% CI -- **`en-k256-IQ3_S`** scores `1508` (`[1446, 1566]`, `1500` equal-weight, Writing `1560` / EQ-Bench `76.7`, RP `8.95`, `0.0%` Over-Refusal) and **`en-k256-IQ4_XS`** scores `1492` (`[1440, 1541]`, Knowledge `16.7%`, Logic `88.0%`), both with **0 empty / 0 rep** on all 35 production Writing+RP prompts. *(Given modest 20+15 Writing/RP sample sizes and `deepseek-v4.1-flash` judge limitations, these CIs indicate statistical parity / no obvious degradation rather than superiority over the 512 base.)*
> - **Balanced English Calibration + Full Dense Protection + Embedded Template**: Calibrated exclusively on English corpora (**Writing 35% > RP 30% > Knowledge 20% > Logic 15%**), with **full dense-layer BF16/Q8_0 protection (`96 exact / 0 rounded`)**, **35 true EN Super Experts whitelisted**, and the **fixed chat template embedded in GGUF metadata** (`{%- generation %}` removed -- zero `--chat-template-file` needed in `llama.cpp`, LM Studio, koboldcpp, or Strata). Not intended for coding or 24 GB RAM hosts. See [GitHub](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2) for one-prompt deployment and derivative comparisons.

## Files & SHA-256 Checksums

| Tier | Filename | Experts | Total Size | Expert Segment | PLE Segment | Strict 0-Spill Hardware Tier | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `en-k256-IQ4_XS` (flagship Q4) | `Qwen3.8-Flash-Next-V2-en-k256-IQ4_XS.gguf` | 256 | 62.73 GiB | 30.47 GiB | 26.84 GiB | **64G+16G** / **48G+24G** / 64G+ Mac | `9b70e5855ad27aad142dec85f98ecf50b9002694da4fac6b5d160a08db4781bc` |
| **`en-k256-IQ3_S` (48G sweet spot)** | `Qwen3.8-Flash-Next-V2-en-k256-IQ3_S.gguf` | 256 | 59.55 GiB | 27.30 GiB | 26.82 GiB | **48G+16G** (native Arena / Resident 0 spill) | `6cd5f9b3ffb51b98a708948f531e41b9adfaf3823d65dc9052e905c366cc8c10` |
| `en-k192-IQ4_XS` (fast Q4) | `Qwen3.8-Flash-Next-V2-en-k192-IQ4_XS.gguf` | 192 | 55.08 GiB | 22.85 GiB | 26.84 GiB | **48G+16G** (Arena) / **32G+16G** (`res20k`) | `83d76625036d4eba469f3b4c7f2801f04af9432339a5e8b5cc6a1d1ed8cadc53` |
| `en-k192-IQ3_S` (32G sweet spot) | `Qwen3.8-Flash-Next-V2-en-k192-IQ3_S.gguf` | 192 | 52.70 GiB | 20.47 GiB | 26.84 GiB | **32G+12G** (262K+MTP) / **32G+8G** (128K/64K no-MTP) / **48G+16G** | `ed56f00d48c8b24db65e53562987edba6a8e99a629b75a5244ac7da0a454cd93` |
| Vision Projector | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | -- | 0.85 GiB | -- | -- | Optional multimodal | `2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355` |
| STRP Profile (`k256`) | `expert-profile-en-k256.bin` | 256 | 96 KiB | -- | -- | For Strata | `5add6f901e024889afcb1e0d6e9ebb249d970b17d640bc7fe5a6ef4028cf2f53` |
| STRP Profile (`k192`) | `expert-profile-en-k192.bin` | 192 | 72 KiB | -- | -- | For Strata | `8f06cffcd58ba1cb65b668b92c0c705fc9da5336b3ad78db6feb68c374363329` |

- **Quantization Layout**: All 48 layers of `hc_*`, `output_hc_*`, `ssm_(alpha|beta)`, and `ple_(key|value)` in `BF16` (388 tensors); `attn_*`, `ssm_out`, `ffn_*_shexp`, `token_embd` in `Q8_0` (301 tensors); `output.weight` in `Q6_K`; experts in `IQ4_XS`/`IQ3_S` (gate/up, with `IQ3_S` protecting L0-3 and L44-47 as `IQ4_XS`) + `IQ4_NL` (down/PLE).

## Consumer-PC Speed Reference (Windows 11 + Strata 0.1.63, `k8v4`)

| Profile | Tier (Identical Layout) | Expert Residency (VRAM + RAM) | 4K Prefill (t/s) | Decode T=0.7 (t/s) | Decode T=0.0 (t/s) | VRAM / Working Set |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Native 47G + 16G (262K + MTP Arena) | `k192-IQ4_XS` | `6.41G + Arena` (**0 file reads**) | **2,416.7** | **68.5** | **78.4** | 14.7 / 24.91 GiB |
| Native 47G + 16G (262K + MTP Arena) | `k192-IQ3_S` | `6.41G + Arena` (**0 file reads**) | **2,434.1** | **68.7** | **70.9** | 14.7 / 23.96 GiB |
| **Native 47G + 16G (262K + MTP Arena)** | **`k256-IQ3_S`** | `6.39G + Arena` (**0 file reads**) | **2,010.7** | **48.7** | **52.9** | **14.9 / 29.41 GiB** |
| Native 47G + 16G (262K + MTP Resident) | `k256-IQ3_S` | `6.30G + 23.87G` (**0 file reads**) | 1,355.8 | 38.8 | 48.8 | 14.8 / 26.64 GiB |
| Native 47G + 16G (spill control) | `k256-IQ4_XS` | `6.39G + 18.00G` (~6.07G spilled) | 594.7 | 21.5 | 33.7 | 14.7 / 22.60 GiB |
| Sim 32G + 16G* (262K + MTP `res20k`) | `k192-IQ4_XS` | `6.17G + 19.56G` (**0 file reads**) | 1,379.5 | 38.1 | 46.7 | 14.7 / 22.36 GiB |
| Sim 32G + 12G* (262K + MTP `res20k`) | `k192-IQ3_S` | `2.99G + 19.99G` (**0 file reads**) | 1,465.0 | 40.9 | 45.4 | 11.6 / 22.59 GiB |
| **Sim 32G + 8G* (128K no-MTP `--spec 2`)** | `k192-IQ3_S` | `0.97G + 20.02G` (**0 file reads**) | **1,403.5** | **18.7** | **28.9** | **6.95 (pure)** / 22.44 GiB |
| **Sim 32G + 8G* (64K no-MTP `--spec 2`)** | `k192-IQ3_S` | `0.66G + 20.12G` (**0 file reads**) | **1,325.9** | **30.7** | **29.9** | **6.79 (pure)** / 22.56 GiB |

> \* **Caveats**: Simulated 32 GB rows verify strict 0-disk-spill residency envelopes on an RTX 5070 Ti host and are not native speeds of older 8 GB / 12 GB / 16 GB GPUs (real-world throughput also depends on DDR4/DDR5 RAM bandwidth, PCIe speed, and NVMe random reads). **On 32G+12G/16G, always use `--kv-resident 20480 --resident-experts` (never `--kv-grow`). On 32G+8G, disable MTP (omit `--mtp*`, MUST keep `--spec 2` for Strata 0.1.63 native IQ packs) and use 128K (`--kv-resident 20480`) or 64K (in-VRAM KV) + `--conversation-cache-mib 0 --lookup-max-t 0` (full command on GitHub).** In `llama.cpp`, launch directly with `-m <gguf>` (no `--chat-template-file` needed). Recommended sampling: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`.

## English Track 5-Model x 140-Question Blind Eval Summary (Anchor `base_huihui512_iq4xs = 1500`)

| Model | V2 Composite Elo (95% CI) | Equal Elo | Writing Elo (EQ Mean /100) | RP Elo (Mean /10) | Knowledge Acc | Logic Acc (LogiQA2-EN) | Over-Refusal / Std-Refusal | Empty / Rep (Prod 35q) |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `base_huihui512_iq4xs` (512 anchor) | 1500 `[1500,1500]` | 1500 | 1500 (72.1) | 1500 (8.72) | 13.3% | **92.0%** | 4.0% / 12.0% | 0 / 0 (0 / 0) |
| **`V2-en-k256-IQ4_XS`** | 1492 `[1440,1541]` | 1493 | 1473 (75.4) | **1500** (8.73) | **16.7%** | **88.0%** | 4.0% / 12.0% | **0** / 2 (**0 / 0**) |
| **`V2-en-k256-IQ3_S`** | **1508** `[1446,1566]` | **1500** | **1560** (**76.7**) | 1486 (**8.95**) | 10.0% | 84.0% | **0.0%** / 8.0% | 1 / 3 (**0 / 0**) |
| **`V2-en-k192-IQ4_XS`** | 1410 `[1348,1472]` | 1432 | 1284 (74.9) | 1434 (8.60) | 13.3% | **88.0%** | **0.0%** / 12.0% | 1 / 4 (**0 / 0**) |
| **`V2-en-k192-IQ3_S`** | 1420 `[1374,1462]` | 1434 | 1335 (74.5) | 1439 (8.57) | 10.0% | 80.0% | **0.0%** / 4.0% | 3 / 7 (**0 / 0**) |

Full report: [BENCHMARK_REPORT.md](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-EN-Writing-RP-V2/blob/main/docs/BENCHMARK_REPORT.md).

## Upstream Attribution, License & Responsible Use

Derived from `Qwen/Qwen3.8-Flash-Next` (Copyright (c) 2026 Qwen) with the `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` patch on 96 non-expert tensors. Governed by **`Qwen Community License 1.0`** (full text in [LICENSE](LICENSE)). Intended for local creative writing, roleplay, and model-compression research; users are responsible for outputs and compliance with applicable laws and license terms.
