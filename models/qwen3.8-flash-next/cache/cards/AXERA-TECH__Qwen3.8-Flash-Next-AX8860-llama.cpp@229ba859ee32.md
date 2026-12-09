---
library_name: llama.cpp
base_model:
- Qwen/Qwen3.8-Flash-Next
---

# Qwen3.8-Flash-Next on AX8860 (llama.cpp + ggml-axera)

权重文件先行上传；NPU kernel、预编译程序、使用说明和性能数据整理好后补上，届时本页会更新。

The weight files are uploaded first. NPU kernels, prebuilt programs, usage and performance numbers will follow, and this page will be updated then.

## 文件 / Files

| 文件 / file | 大小 / size |
|---|---|
| `qwen3.8-flash-next-fp8-00001-of-00004.gguf` | 3.0 GB |
| `qwen3.8-flash-next-fp8-00002-of-00004.gguf` | 54.4 GB |
| `qwen3.8-flash-next-fp8-00003-of-00004.gguf` | 45.0 GB |
| `qwen3.8-flash-next-fp8-00004-of-00004.gguf` | 26.8 GB |

四个分片是同一个 GGUF，加载时指向第 1 片即可 / the four shards form one GGUF; point the loader at the first shard.

代码 / code: https://github.com/ZHEQIUSHUI/llama.cpp
