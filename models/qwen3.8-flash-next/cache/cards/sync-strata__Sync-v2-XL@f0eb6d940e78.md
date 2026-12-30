---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/sync-strata/Sync-v2-XL/blob/main/LICENSE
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

# Qwen3.8-Flash-Next Sync-v2-XL (FITQ v2.0.0)

A **FITQ v2.0.0** (`4.00 bpw`, FP32 `s_row`, A8 block size `128`) re-quantized expert pack of **Qwen3.8-Flash-Next** for single consumer GPU inference with **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) v0.3.0** or later (a fork of [Strata](https://github.com/Niko1221/Strata)). **This is not a standalone GGUF: it does not load in llama.cpp or upstream Strata.**

- **Codec**: `fitq2-v200` (`4.00 bpw`, `srow_dtype=fp32`, `a8_block_size=128`)
- **Recommended RAM**: 64–96 GB RAM
- **Required shared parts**: [sync-strata/Sync-v2-shared](https://huggingface.co/sync-strata/Sync-v2-shared) (download once and reuse across S / M / L / XL)
- **Local pack folder name**: `sync-v2-xl`

## Reassembling `experts.v3.bin` (Split Due to 50 GB Hub Single-File Limit)

`experts.v3.bin` is **60.40 GB (56.25 GiB)** (`60,397,891,584` bytes), which exceeds Hugging Face's 50 GB single-file limit. It is split verbatim into 2 parts (described in [`experts.v3.bin.parts.json`](experts.v3.bin.parts.json)):

| Part | Byte Offset | Size | SHA-256 |
|---|---:|---:|---|
| `experts.v3.bin.part00` | `0` | 30,000,000,000 B (27.94 GiB) | `7d245b9e3417f37d3e2112356efa8f74a65c968faa5d1822af804d0a6c6ed355` |
| `experts.v3.bin.part01` | `30,000,000,000` | 30,397,891,584 B (28.31 GiB) | `be7a39ec3770d1641e974f18c974c4ee1e90f1f0a31b4678815dccd96408a86d` |

**Full reassembled file SHA-256**: `39f6e24112af33ca307cacefd971e232ac7bd3bd3b2b908150aaf701648a052a`

### Reassembly Commands

**Linux / macOS:**
```bash
cat experts.v3.bin.part00 experts.v3.bin.part01 > experts.v3.bin
echo "39f6e24112af33ca307cacefd971e232ac7bd3bd3b2b908150aaf701648a052a  experts.v3.bin" | sha256sum -c -
```

**Windows (Command Prompt):**
```cmd
copy /b experts.v3.bin.part00 + experts.v3.bin.part01 experts.v3.bin
certutil -hashfile experts.v3.bin SHA256
```

**Cross-platform Python:**
```python
import hashlib, shutil
with open('experts.v3.bin', 'wb') as out:
    for part in ('experts.v3.bin.part00', 'experts.v3.bin.part01'):
        with open(part, 'rb') as inp:
            shutil.copyfileobj(inp, out, 16 * 1024 * 1024)
```

## Files

Total payload: **62.69 GB (58.39 GiB)** (`62,692,047,516` bytes). Full checksums are also provided in [`SHA256SUMS.txt`](SHA256SUMS.txt).

| File | Size | SHA-256 (prefix) | Description |
|---|---:|---|---|
| `MANIFEST.json` | 1,471 B | `89136a2d4090f506` | Pack manifest (file names, byte sizes, SHA-256 checksums) |
| `compat-bf16.json` | 36,116 B | `02efffb529190f12` | BF16 compatibility layout table read by the engine |
| `dense.bin` | 1,538,035,200 B (1.43 GiB) | `23f06527ca2ebd2d` | Dense weights read by the engine from the pack |
| `dense_nq.bin` | 755,548,160 B (720.55 MiB) | `26c68e7391f15fae` | Supplementary dense weights (non-quantized table) |
| `dense_nq.txt` | 2,013 B | `486b6ad57421e2d3` | Supplementary dense weights metadata |
| `experts_k.txt` | 382,912 B | `18b0b1d2f0af28c5` | Per-expert bit-width / codebook table |
| `fitq_pack_meta.json` | 18,089 B | `e66ec6ffdcda608c` | FITQ v2.0.0 codec and verification metadata |
| `hadamard.txt` | 32,756 B | `407511a0cff8ef8d` | Hadamard rotation metadata |
| `index.txt` | 93,669 B | `a2150ca2d15ba59f` | Tensor index table for dense weights |
| `native_experts.txt` | 1,650 B | `6e39fecc4a308e85` | Native expert pack header metadata |
| `LICENSE` | 3,235 B | `a0dc422560841fd6` | Model license |
| `experts.v3.bin.part00` | 30,000,000,000 B (27.94 GiB) | `7d245b9e3417f37d` | FITQ v2.0.0 routed experts part 1/2 (offset 0) |
| `experts.v3.bin.part01` | 30,397,891,584 B (28.31 GiB) | `be7a39ec3770d164` | FITQ v2.0.0 routed experts part 2/2 (offset 30,000,000,000) |
| `experts.v3.bin.parts.json` | 661 B | `73f2fca5aa4b2748` | Split manifest with exact byte offsets, per-part SHA-256, and full-file SHA-256 |

## Credits & License

- Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team (Qwen Community License 1.0).
- Optional BF16 mmproj in shared parts: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF).
- Engine: [Sync-Strata](https://github.com/hiruhiru2005/sync-strata), forked from [Strata](https://github.com/Niko1221/Strata) (MIT).
- License: **Qwen Community License 1.0** ([`LICENSE`](LICENSE)).
