---
library_name: llama.cpp
base_model:
- Qwen/Qwen3.8-Flash-Next
---

# Qwen3.8-Flash-Next on AX8860 (llama.cpp + ggml-axera)

在爱芯 AX8860 的 NPU 上用 llama.cpp 运行 Qwen3.8-Flash-Next（FP8 GGUF）：48 层 MoE（512 专家，每 token 激活 10 个），文本 + 图像输入，OpenAI 兼容服务。上下文最长 262144（按 `-c` 申请 KV）；速度会继续更新。
Qwen3.8-Flash-Next (FP8 GGUF) on the Axera AX8860 NPU with llama.cpp: a 48-layer MoE (512 experts, 10 active per token), text + image input, OpenAI-compatible server. Context up to 262144 (the KV cache is allocated for the `-c` you ask for); speed will keep improving.

## 性能 / Performance

| | |
|---|---|
| decode | **25 tokens/s**（8k 上下文时约 23，20 万时约 22 / about 23 at 8k context, about 22 at 200k） |
| 3908 token prompt | **3.82 s**（约 1024 tokens/s / about 1024 tokens/s） |
| 7816 token prompt | **7.58 s**（约 1031 tokens/s / about 1031 tokens/s） |
| 上下文 / context | 最长 262144，`run.sh` 默认 32768 / up to 262144, `run.sh` defaults to 32768 |

`sh bench.sh` 复现 / reproduce（生成 128 token / 128 generated tokens；短 prompt 仅列耗时 / short prompts report time only）：

| prompt | prompt 耗时 / time | decode tokens/s |
|---|---:|---:|
| 5 token | 0.31 s | — |
| 47 token | 0.54 s | — |
| 1963 token | 1.82 s | 23.3 |
| 3908 token | 3.82 s | 23.3 |
| 7816 token | 7.58 s | 23.3 |

更长的 prompt（单次运行）/ longer prompts (single runs):

| prompt | `-c` | prompt 耗时 / time | decode tokens/s |
|---|---:|---:|---:|
| 13804 token | 16384 | 17.8 s（约 775 tokens/s） | 23.3 |
| 30720 token | 32768 | 36.9 s（约 832 tokens/s） | 23.2 |
| 60122 token | 65536 | 82.0 s（约 734 tokens/s） | 22.7 |
| 200268 token | 262144 | 341 s（约 586 tokens/s） | 21.8 |

## 快速开始 / Quick start

```sh
sh run.sh "The capital of France is" 64           # 文本 / text
sh run.sh -i bus.jpg "Describe this image." 256   # 图像 / image
sh run.sh -c                                      # 命令行对话 / chat
sh run.sh -s 8080                                 # 服务端 / server
CTX=131072 sh run.sh -s 8080                      # 更长的上下文，最大 262144 / longer context, up to 262144
sh bench.sh                                       # 性能复现 / benchmark
```

需要 128 GB 内存版本的 AX8860（NPU 侧权重约 74 GB 常驻），已在 SDK V0.9.0 上验证；模型文件建议放在 NVMe 上。HF 下载的文件没有执行权限，用 `sh` 调用即可 / needs the 128 GB AX8860 (about 74 GB of NPU-side weights stay resident), verified on SDK V0.9.0; keep the model files on NVMe. Call the scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-flash-next-fp8-0000{1..4}-of-00004.gguf` | 模型权重（FP8），四个分片共 129 GB，加载时指向第 1 片 / weights (FP8), four shards, 129 GB in total; point the loader at the first shard |
| `mmproj-qwen3.8-flash-next-bf16.gguf` | 视觉编码器 / vision encoder，908 MB，md5 `5f31c507e476a1a94f5e50ddd5fb856a` |
| `bin/` | llama.cpp 板端程序 / board programs |
| `kernels/` | NPU kernel、配置和 NPU 侧权重（`qwen4exp-banks.bin` 72.5 GB、`qwen4exp-gdn-nvfp4.bin` 1.2 GB），`kernels.md5` 为校验表 / NPU kernels, configuration and the NPU-side weights; `kernels.md5` lists the checksums |
| `run.sh` | 运行脚本 / run script |
| `bench.sh` 及 prompt | 性能复现 / benchmark |

## 说明 / Notes

- 只有本 fork 能加载这个 GGUF，上游 llama.cpp 不支持该结构 / only this fork loads the GGUF; upstream llama.cpp does not support the architecture.
- NPU 上：线性注意力（GDN）的投影为 NVFP4，其余权重为 FP8，由 `kernels/` 里的两个权重文件提供；n-gram 嵌入表（约 50 GB）留在 GGUF 里按需从磁盘读取，所以第一次处理某段文本会比之后慢 / on the NPU the linear-attention (GDN) projections are NVFP4 and the remaining weights FP8, read from the two weight files in `kernels/`; the n-gram embedding table (about 50 GB) stays in the GGUF and is read from disk on demand, so the first pass over a text is slower than later ones.
- 上下文按 `-c` 申请，最大 262144，一套 kernel 覆盖全部长度；`run.sh` 默认 32768，用 `CTX` 环境变量修改。历史越长，prompt 处理的每 token 耗时越长；decode 速度基本不随上下文下降（见上表）/ the context is allocated for the `-c` you ask for, up to 262144, with one kernel set for every length; `run.sh` defaults to 32768, change it with the `CTX` environment variable. Per-token prompt time grows with the history; decode speed stays nearly flat with context (see the tables).
- 服务端默认关闭思考（`--reasoning off`）/ the server does not think by default.
- 运行时独占 NPU 4 核；服务端 `-np 1` / takes all 4 NPU cores; the server runs `-np 1`.
- 板上的输出在运行间不是逐比特确定的：同一请求重复发送，`temperature 0` 下的续写也可能不同 / board output is not bit-deterministic between runs: the same request sent twice can continue differently even at `temperature 0`.

## 正确性 / Correctness

- 中文 PPL（内部测试集）：`-c 256 --chunks 3` 板上 13.20，CPU 参考（BF16 权重）12.72；`-c 512 --chunks 3` 板上 11.16，CPU 参考 10.60 / Chinese PPL on an internal file: 13.20 on the board vs 12.72 for the CPU reference (BF16 weights) at `-c 256 --chunks 3`, and 11.16 vs 10.60 at `-c 512 --chunks 3`.
- 长上下文 needle：约 1.4 万、3 万、6 万、20 万 token 的 prompt 开头藏一条信息再提问，全部答对；其中 6 万 token 的用例连续运行 60 次全部答对 / long-context needle: a fact placed at the start of prompts of about 14k, 30k, 60k and 200k tokens is recalled correctly; the 60k case passed 60 consecutive runs.
- 文本续写、代码生成正常；图片描述正确（蓝白 EMT Madrid 电动公交车、`cero emisiones`、行人）/ text and code generation work; image descriptions are correct (blue/white EMT Madrid electric bus, `cero emisiones`, pedestrians).
- 服务端多轮记忆、中文、图片输入正常；按 PID `SIGTERM` 可退出 / server multi-turn memory, Chinese and image input work; the process exits on `SIGTERM`.

## 源码 / Sources

- llama.cpp：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `wip/q38fn-r28` @ `042b01277`

## 更新 / Changelog

- 2026-12-10：首发。文本 + 图像，上下文最长 262144 / first release: text + image, context up to 262144.
