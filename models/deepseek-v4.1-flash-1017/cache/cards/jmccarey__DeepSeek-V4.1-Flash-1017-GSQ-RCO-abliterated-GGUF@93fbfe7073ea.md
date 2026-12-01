---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: mit
tags:
- gguf
---

# DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF . + Strata-deepseek-v4.1-flash-IST-DAS

`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` with the tensor patch from `huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF` applied by `ei patch`.

| | repo | commit | path |
|---|---|---|---|
| base | [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | `65d53bc8be65123e255ff02f3ded958b6dbf54fd` | `/` |
| patch | [huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF) | `73fa239749dfc09e847ea5e1149626d064224d92` | `Strata-deepseek-v4.1-flash-IST-DAS` |

Settings: layers 0-40; ablate-experts 2 (`blk\.(\d+)\.(attn_output_b|ffn_down|ffn_down_shexp|ffn_down_exps)\.weight$`); keyed: no.
40 tensors replaced in place; every other byte, header included, is the base file's.

| file | tensors replaced |
|---|---|
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf` | 0 |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00006.gguf` | 11 |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00006.gguf` | 10 |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00006.gguf` | 10 |
| `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00005-of-00006.gguf` | 9 |
| `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | 0 |


As in the base repo, a shard is a shared file kept under its own name; link it before loading: `ln -s DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00006-of-00006.gguf`.

llama.cpp: `ln -s DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00006-of-00006.gguf && llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf`
