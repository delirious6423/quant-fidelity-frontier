---
library_name: llama.cpp
base_model:
- Qwen/Qwen3.8-Flash-Next
---

# Qwen3.8-Flash-Next on AX8860 (llama.cpp + ggml-axera)

在爱芯 AX8860 的 NPU 上用 llama.cpp 运行 Qwen3.8-Flash-Next：48 层 MoE（512 专家，每 token 激活 10 个），文本 + 图像输入，OpenAI 兼容服务，上下文最长 262144。
Qwen3.8-Flash-Next on the Axera AX8860 NPU with llama.cpp: a 48-layer MoE (512 experts, 10 active per token), text + image input, OpenAI-compatible server, context up to 262144.

## 性能 / Performance

| | |
|---|---|
| decode | **33.7 tokens/s**（6 万上下文 29.9，25 万 24.0 / 29.9 at 60k context, 24.0 at 250k） |
| 7816 token prompt | **5.87 s**（1330 tokens/s） |
| 250052 token prompt | **303 s**（826 tokens/s） |
| 上下文 / context | 最长 262144 / up to 262144 |

`sh bench.sh` 复现 / reproduce（生成 128 token / 128 generated tokens；短 prompt 仅列耗时 / short prompts report time only）：

| prompt | prompt 耗时 / time | decode tokens/s |
|---|---:|---:|
| 5 token | 0.27 s | 33.5 |
| 47 token | 0.41 s | 33.4 |
| 1963 token | 1.99 s（986 tokens/s） | 32.7 |
| 3908 token | 3.20 s（1221 tokens/s） | 34.0 |
| 7816 token | 5.87 s（1330 tokens/s） | 33.7 |

长 prompt（`sh bench.sh n60k n200k n250k`，`-c 262144`，生成 64 token；prompt 中间藏一条信息，结果里打印回答）/ long prompts (`-c 262144`, 64 generated tokens; a fact is hidden in the middle of the prompt and the answer is printed):

| prompt | prompt 耗时 / time | decode tokens/s |
|---|---:|---:|
| 60052 token | 57.8 s（1040 tokens/s） | 29.9 |
| 200052 token | 228 s（877 tokens/s） | 25.1 |
| 250052 token | 303 s（826 tokens/s） | 24.0 |

## 快速开始 / Quick start

```sh
sh run.sh "The capital of France is" 64           # 文本 / text
sh run.sh -i bus.jpg "Describe this image." 256   # 图像 / image
sh run.sh -c                                      # 命令行对话 / chat
sh run.sh -s 8080                                 # 服务端 / server
CTX=262144 sh run.sh -s 8080                      # 最长上下文 / the longest context
sh bench.sh                                       # 性能复现 / benchmark
```

需要 128 GB 内存版本的 AX8860（NPU 侧权重约 74 GB 常驻），已在 SDK V0.9.0 上验证；模型文件建议放在 NVMe 上。HF 下载的文件没有执行权限，用 `sh` 调用即可 / needs the 128 GB AX8860 (about 74 GB of NPU-side weights stay resident), verified on SDK V0.9.0; keep the model files on NVMe. Call the scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-flash-next-fp8-0000{1..4}-of-00004.gguf` | 模型（FP8），四个分片共 129 GB，加载时指向第 1 片；词表、n-gram 嵌入表从这里读 / the model (FP8), four shards, 129 GB in total; point the loader at the first shard; the vocabulary and the n-gram embedding table are read from it |
| `mmproj-qwen3.8-flash-next-bf16.gguf` | 视觉编码器 / vision encoder，908 MB，md5 `5f31c507e476a1a94f5e50ddd5fb856a` |
| `bin/` | llama.cpp 板端程序 / board programs |
| `kernels/` | NPU kernel、配置和 NPU 侧权重（`dense.bin` 14 GB、`experts_seg0..2.bin` 各 20 GB），`kernels.md5` 为校验表 / NPU kernels, configuration and the NPU-side weights; `kernels.md5` lists the checksums |
| `run.sh` | 运行脚本 / run script |
| `bench.sh` 及 prompt | 性能复现 / benchmark |

## 说明 / Notes

- 只有本 fork 能加载这个 GGUF，上游 llama.cpp 不支持该结构 / only this fork loads the GGUF; upstream llama.cpp does not support the architecture.
- NPU 上的矩阵权重为 NVFP4（索引器、路由、词嵌入、PLE 为 BF16）；n-gram 嵌入表（约 50 GB）留在 GGUF 里按需从磁盘读取，所以第一次处理某段文本会比之后慢 / the NPU matrices are NVFP4 (indexer, router, word embedding and PLE in BF16); the n-gram embedding table (about 50 GB) stays in the GGUF and is read from disk on demand, so the first pass over a text is slower than later ones.
- prompt 按每轮 4096 token 处理，自己调用 llama.cpp 程序时请加 `-b 4096 -ub 4096`（`run.sh`、`bench.sh` 已带）；更小的 `-ub` 也能运行，但 prompt 处理更慢 / prompts run in rounds of 4096 tokens: pass `-b 4096 -ub 4096` when calling the programs yourself (`run.sh` and `bench.sh` do); a smaller `-ub` works but processes prompts more slowly.
- `run.sh` 默认上下文 32768，用 `CTX` 环境变量修改，最大 262144；NPU 侧的 KV 始终按 262144 分配 / `run.sh` defaults to a 32768 context, change it with `CTX`, up to 262144; the NPU-side KV is always allocated for 262144.
- 服务端默认关闭思考（`--reasoning off`）/ the server does not think by default.
- 运行时独占 NPU 4 核；服务端 `-np 1` / takes all 4 NPU cores; the server runs `-np 1`.
- 板上的输出在运行间不是逐比特确定的：同一请求重复发送，`temperature 0` 下的续写也可能不同 / board output is not bit-deterministic between runs: the same request sent twice can continue differently even at `temperature 0`.

## 正确性 / Correctness

- 中文 PPL（内部测试集）：`-c 256 --chunks 3` 板上 14.45，CPU 参考（BF16 权重）12.72；`-c 512 --chunks 3` 板上 13.21，CPU 参考 10.60。比上一版（13.20 / 11.16）高，来自 NPU 侧矩阵改为 NVFP4 / Chinese PPL on an internal file: 14.45 on the board vs 12.72 for the CPU reference (BF16 weights) at `-c 256 --chunks 3`, and 13.21 vs 10.60 at `-c 512 --chunks 3`; higher than the previous version (13.20 / 11.16) because the NPU matrices are now NVFP4.
- 长上下文 needle：6 万、20 万、25 万 token 的 prompt 中间藏一条信息再提问，全部答对；6 万 token 的用例重复 5 次全部答对 / long-context needle: a fact hidden in the middle of 60k, 200k and 250k-token prompts is recalled correctly; the 60k case passed 5 repeated runs.
- 文本续写、代码生成正常；图片描述正确（蓝白 EMT Madrid 电动公交车、`cero emisiones`、`eléctrico EMTe` 标识）/ text and code generation work; image descriptions are correct (blue/white EMT Madrid electric bus, `cero emisiones`, the `eléctrico EMTe` badge).
- 服务端多轮记忆、中文、图片输入正常；按 PID `SIGTERM` 可退出 / server multi-turn memory, Chinese and image input work; the process exits on `SIGTERM`.

## 源码 / Sources

- llama.cpp：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `wip/q38flash` @ `04ca8f8cd`

## 更新 / Changelog

- 2026-12-16：换用新的融合 kernel：decode 25 → 33.7 tokens/s，7816 token prompt 7.58 → 5.87 s，20 万 token prompt 341 → 228 s，PPL 略高（见正确性）；NPU 侧权重改为 `dense.bin` + `experts_seg*.bin`（旧的 `qwen4exp-*` 文件已删除，GGUF 和 mmproj 不变）/ new fused kernels: decode 25 → 33.7 tokens/s, a 7816-token prompt 7.58 → 5.87 s, a 200k-token prompt 341 → 228 s, a somewhat higher PPL (see Correctness); the NPU-side weights are now `dense.bin` + `experts_seg*.bin` (the old `qwen4exp-*` files are gone; the GGUF and the mmproj are unchanged).
- 2026-12-10：首发。文本 + 图像，上下文最长 262144 / first release: text + image, context up to 262144.
