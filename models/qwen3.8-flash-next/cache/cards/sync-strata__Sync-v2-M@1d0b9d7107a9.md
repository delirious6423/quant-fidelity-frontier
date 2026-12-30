---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/sync-strata/Sync-v2-M/blob/main/LICENSE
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

# Qwen3.8-Flash-Next Sync-v2-M (FITQ v2.0.0)

A **FITQ v2.0.0** (`2.25 bpw`, FP32 `s_row`, A8 block size `128`) re-quantized expert pack of **Qwen3.8-Flash-Next** for single consumer GPU inference with **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0** or later (a fork of [Strata](https://github.com/Niko1221/Strata)). **This is not a standalone GGUF: it does not load in llama.cpp or upstream Strata.**

- **Codec**: `fitq2-v200` (`2.25 bpw`, `srow_dtype=fp32`, `a8_block_size=128`)
- **Recommended RAM**: 48 GB RAM
- **Required shared parts**: [sync-strata/Sync-v2-shared](https://huggingface.co/sync-strata/Sync-v2-shared) (download once and reuse across S / M / L / XL)
- **Local pack folder name**: `sync-v2-m`

## Files

Total payload: **36.27 GB (33.78 GiB)** (`36,267,777,993` bytes). Full checksums are also provided in [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Size | SHA-256 (prefix) | Description |
|---|---:|---|---|
| `MANIFEST.json` | 1,470 B | `149bee9e2255653c` | Pack manifest (file names, byte sizes, SHA-256 checksums) |
| `compat-bf16.json` | 36,116 B | `02efffb529190f12` | BF16 compatibility layout table read by the engine |
| `dense.bin` | 1,538,035,200 B (1.43 GiB) | `23f06527ca2ebd2d` | Dense weights read by the engine from the pack |
| `dense_nq.bin` | 755,548,160 B (720.55 MiB) | `26c68e7391f15fae` | Supplementary dense weights (non-quantized table) |
| `dense_nq.txt` | 2,013 B | `486b6ad57421e2d3` | Supplementary dense weights metadata |
| `experts.v3.bin` | 33,973,622,784 B (31.64 GiB) | `78fb88077113f692` | FITQ v2.0.0 routed experts (FP32 s_row, A8 block 128) |
| `experts_k.txt` | 382,912 B | `acd677de01e5f27b` | Per-expert bit-width / codebook table |
| `fitq_pack_meta.json` | 18,036 B | `a6baf0d499c8a120` | FITQ v2.0.0 codec and verification metadata |
| `hadamard.txt` | 32,756 B | `407511a0cff8ef8d` | Hadamard rotation metadata |
| `index.txt` | 93,669 B | `a2150ca2d15ba59f` | Tensor index table for dense weights |
| `native_experts.txt` | 1,642 B | `0f509be665c3109f` | Native expert pack header metadata |
| `LICENSE` | 3,235 B | `a0dc422560841fd6` | Model license |

## Credits & License

- Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team (Qwen Community License 1.0).
- Optional BF16 mmproj in shared parts: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
- Engine: [Sync-Strata](https://github.com/hiruhiru2005/sync-strata), forked from [Strata](https://github.com/Niko1221/Strata) (MIT).
- License: **Qwen Community License 1.0** ([`LICENSE`](LICENSE)).
