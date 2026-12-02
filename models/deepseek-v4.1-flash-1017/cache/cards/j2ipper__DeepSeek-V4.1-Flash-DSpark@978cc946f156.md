---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
library_name: gguf
tags:
- gguf
- dspark
- speculative-decoding
- deepseek
- talus
- strix-halo
- gfx1151
---

# DeepSeek-V4.1-Flash DSpark Drafter Pack (Talus)

Optional DSpark speculative-decoding drafter pack for [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), packaged for [Talus](https://github.com/nsbradley88/talus-public) alongside [j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096](https://huggingface.co/j2ipper/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-a4096).

Every proposed draft token is verified by the target model, preserving exact target output parity while accelerating decode.

## Files

| File | Size | SHA-256 |
|---|---|---|
| `DeepSeek-V4.1-Flash-DSpark.gguf` | 7.97 GB (7,972,959,936 bytes) | `9438de8accbc27d7a2e089ace18bb515cb5cfdee491c21ff3d17f36d9c0a7648` |
| `DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin` | 5.20 GB (5,202,247,680 bytes) | `57349453739912d19c63cb8a62e4cb492d5c93e52c9870fc937593acf8f8fb2b` |
| `DeepSeek-V4.1-Flash-DSpark-experts.IQ3_XXS.bin.json` | 58.7 KB (58,689 bytes) | `c443c6aaba64c126aebfd2b2cd6ab0c8ebed370bf6b16b295a8db9eb42580e08` |
| `DeepSeek-V4.1-Flash-DSpark-dense.Q4_K.gguf` | 317.6 MB (317,621,984 bytes) | `1a6afffb6c06f4168f1d3b9908d5fc95baa9601f6b69bdee10e2c85a14bd882f` |

All hashes are also published in `SHA256SUMS` for `talus-setup` verification.
