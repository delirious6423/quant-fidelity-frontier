---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/sync-strata/Sync-v2-shared/blob/main/LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- sync-strata
- fitq-v2
- moe
- sync-v2
- qwen3.8-flash-next
---

# Sync v2 Shared Parts for Qwen3.8-Flash-Next (FITQ v2.0.0)

Shared runtime weights for the **Sync v2** (FITQ v2.0.0) model family derived from **Qwen3.8-Flash-Next**. Runs on **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0** or later (a fork of [Strata](https://github.com/Niko1221/Strata)).

Shared runtime weights for all Sync v2 models (`Sync-v2-S`, `Sync-v2-M`, `Sync-v2-L`, `Sync-v2-XL`): the FITQ v2.0.0 Mix4 shared trunk (`sync-v2-trunk-mix4-safe4p5.gguf`), the slim 1-tensor IQ4_NL PLE/n-gram table (`ple/sync-v2-ple-iq4nl.gguf`, `28,800,138,432` B = `26.82 GiB`, saving `3.63 GiB` vs legacy common GGUF), the MTP draft head (`mtp-rt/`), the Qwen3.8 tokenizer (`tokenizer/`), and the optional BF16 vision projector (`mmproj-Qwen3.8-Flash-Next-BF16.gguf`, from [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)).

## Files

Total payload: **33.99 GB (31.65 GiB)** (`33,987,384,690` bytes). Full checksums are also provided in [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Size | SHA-256 (prefix) | Description |
|---|---:|---|---|
| `sync-v2-trunk-mix4-safe4p5.gguf` | 3,445,291,072 B (3.21 GiB) | `ea535e1ecfa030a4` | FITQ v2.0.0 Mix4 shared trunk (safe 4.5-bit) |
| `sync-v2-trunk-mix4-safe4p5.meta.json` | 639 B | `280bda9251b1e6f7` | Shared trunk build and verification metadata |
| `ple/sync-v2-ple-iq4nl.gguf` | 28,800,138,432 B (26.82 GiB) | `f39e92ebc5cdae23` | Slim 1-tensor IQ4_NL PLE / n-gram lookup table (saves 3.63 GiB vs legacy common GGUF) |
| `mtp-rt/dense.bin` | 116,099,072 B (110.72 MiB) | `c724dc0b0822ada5` | MTP draft layer dense weights |
| `mtp-rt/dense.txt` | 1,880 B | `8773c81ebb0986e3` | MTP draft layer dense metadata |
| `mtp-rt/draft_vocab.bin` | 425,196 B | `b1e1d3a7a9e4bf86` | MTP draft vocabulary (from upstream Strata, MIT) |
| `mtp-rt/experts.bin` | 707,788,800 B (675.00 MiB) | `09398406be61f1f5` | MTP draft layer experts |
| `tokenizer/chat_template.jinja` | 9,993 B | `12827f24b742ea4e` | Qwen3.8 chat template |
| `tokenizer/merges.txt` | 3,600,844 B (3.43 MiB) | `080cf95432173729` | Qwen3.8 BPE merges |
| `tokenizer/token_type.json` | 744,960 B | `5088c8c298fc06af` | Qwen3.8 token types |
| `tokenizer/tokenizer.json` | 554 B | `87be2ac47d8bc739` | Qwen3.8 tokenizer config |
| `tokenizer/vocab.json` | 5,737,005 B (5.47 MiB) | `4ba64f0332abcfb0` | Qwen3.8 vocabulary |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 907,543,008 B (865.50 MiB) | `b1a82259702816a5` | Optional vision encoder / mmproj (BF16, from ISTA-DASLab) |
| `LICENSE` | 3,235 B | `a0dc422560841fd6` | Model license |

## Credits & License

- Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team (Qwen Community License 1.0).
- Optional BF16 mmproj in shared parts: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
- Engine: [Sync-Strata](https://github.com/hiruhiru2005/sync-strata), forked from [Strata](https://github.com/Niko1221/Strata) (MIT).
- License: **Qwen Community License 1.0** ([`LICENSE`](LICENSE)).
