---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
- unsloth/DeepSeek-V4.1-Flash-1017-GGUF
base_model_relation: quantized
library_name: gguf
tags:
- gguf
- deepseek
- moe
- engram
- talus
- strix-halo
- gfx1151
---

# DeepSeek-V4.1-Flash-1017 UD-IQ1_M (4096-Byte Aligned for Talus)

4096-byte sector-aligned repack of Unsloth's `UD-IQ1_M` GGUF shards and `IQ4_NL` Engram table for [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), enabling direct (`O_DIRECT`) NVMe expert and Engram streaming in [Talus](https://github.com/nsbradley88/talus-public) on 128 GB unified-memory hosts (such as AMD Strix Halo / `gfx1151`).

Quantized weight values are unchanged from upstream `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`; only tensor offsets are padded to 4096-byte alignment.

Pair with the optional drafter pack [j2ipper/DeepSeek-V4.1-Flash-DSpark](https://huggingface.co/j2ipper/DeepSeek-V4.1-Flash-DSpark) for accelerated speculative decoding.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00006.gguf` | 5.78 MB (5,783,552 bytes) | `b6cb1c842a7d4827f713f2115210c74853a5f011776824f5ed044044b2701248` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00002-of-00006.gguf` | 49.71 GB (49,707,881,984 bytes) | `e481ee319decc45ce430869233827ebb089c17213cb91626693aa654d921a6a2` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00003-of-00006.gguf` | 49.29 GB (49,293,205,504 bytes) | `61be5ffcd87e17446d5f95b166eeb4cc06e4967b6ee3c1cfb9cbce2390773dc6` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00004-of-00006.gguf` | 40.80 GB (40,803,504,140 bytes) | `de1e11d60259155c8f065b8a2074f569409a602761d06c39d85de82350b0a7ed` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00005-of-00006.gguf` | 106 bytes | `e93d8c7a65d1e8973e0c3a714dc7a9bb93ab1214a57cffed4b57da58b7a4eabf` |
| `DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00006-of-00006.gguf` | 110.60 GB (110,595,290,816 bytes) | `3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3` |

All hashes are also published in `SHA256SUMS` for `talus-setup` verification.
