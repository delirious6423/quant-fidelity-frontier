---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model:
- Qwen/Qwen3.8-Flash-Next
- incoai/Qwen3.8-Flash-Next-DFlash2
base_model_relation: quantized
tags:
- radiance
- radiance-omni
- omni
- hats
- qwen3.8
- qwen4exp
- moe
- iqr-v4
- 4-bit
- gptq
- dflash2
- i6r
- vision
- amd
- rocm
- rdna4
- nvidia
- ada
- blackwell
---

# Qwen3.8-Flash-Next — Radiance Omni `v3.2.0` (`.omni` IQR-v4 + `incoai` DFlash2 `hc_mean`)

![Radiance Omni v3.2.0 BetterBench 26.12.2.2 Speed Shootout](assets/v320_betterbench_speed_shootout.jpg)

Self-verifying, single-file **`.omni` v1.0** bundle of **Qwen3.8-Flash-Next** (`IQR-v4` + Vision + **`@incoai` DFlash2 `hc_mean`** + auto `i6r` KV + 4 HATS profiles) for **[Radiance Omni `v3.2.0`](https://github.com/rkcth/radiance-omni/releases/tag/v3.2.0)** — delivering a massive **`+54.8%` `c=4`**, **`+41.2%` `c=8`**, and **`+37.0%` `64K` prefill** speed leap over Stock MTP!

## Highlights (`v3.2.0`)

- **NEW `@incoai` DFlash2 (`tap_mode=hc_mean`, `d=7 adaptive`, `draft-coupling=on`):**
  - First-principles tap-mode fix (`pool_rows k=4` across completed 4-stream hyper-connection state `b_h`) lifted DFlash2 acceptance by `+42%–+102%` over naive `a_x.x` taps, turning `Qwen3.8-Flash-Next` into a throughput powerhouse!
  - **BetterBench `26.12.2.2` (`2× R9700`, `TP=2`, `expert_tiered`, auto `i6r` KV):**
    - **`c=1` Decode:** **`260.86 tok/s`** vs Stock `219.76` (**`+18.70%`**)
    - **`c=4` Aggregate:** **`469.08 tok/s`** vs Stock `302.96` (**`+54.83%`**)
    - **`c=8` Aggregate:** **`467.40 tok/s`** vs Stock `330.93` (**`+41.24%`**)
    - **`pp@64K` Prefill:** **`7,232.8 tok/s`** vs Stock `5,281.3` (**`+36.95%`**)
    - **KV Capacity:** **`1,048,608` tokens**, Boot **`66.86 s`** (`-19.48 s` vs Stock)
- **QualityBench (`76.49%` Avg):** `95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval, `72.00%` LCB6, `31.08%` BCB-Hard.
- **4 Built-In Per-Request HATS Profiles:** `auto` *(default)*, `auto_uncensored`, `prose_en`, and `prose_de`.

## Verified `v3.2.0` File & Checksum

| Variant | File | Profiles | Exact Size | SHA-256 |
|---|---|---|---|---|
| **2× 32 GB / 96 GB** `IQR-v4 + DFlash2` (`v3`) | [`qwen3.8-next-flash-iqr-v4-df2-v3.omni`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni/resolve/main/qwen3.8-next-flash-iqr-v4-df2-v3.omni) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `122,410,849,088 B (114.00 GiB)` | `3e6e1670bb64371692a5774799f4aecb26ec4505b450788c90847a18da198259` |

*(Note: Because `v3.2.0` replaces MTP weights with `@incoai`'s DFlash2 drafter weights, upgrading from `v3.0/v3.1` requires downloading `qwen3.8-next-flash-iqr-v4-df2-v3.omni` directly.)*

## Quick Start (`v3.2.0`)

```bash
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.2.0
radiance-omni run qwen3.8-flash-next
```

## Attribution

Built on **`Qwen/Qwen3.8-Flash-Next`**, **`@incoai`** ([`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), Apache-2.0), and upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)**. See [`RELEASE_NOTES_v3.2.0.md`](https://github.com/rkcth/radiance-omni/blob/v3.2.0/docs/RELEASE_NOTES_v3.2.0.md).
