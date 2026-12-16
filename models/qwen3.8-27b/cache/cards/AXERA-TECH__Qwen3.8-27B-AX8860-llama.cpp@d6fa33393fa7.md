---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: llama.cpp
pipeline_tag: image-text-to-text
language:
  - zh
  - en
tags:
  - axera
  - ax8860
  - gguf
  - mxfp4
  - speculative-decoding
---

# Qwen3.8-27B on AX8860 (llama.cpp + ggml-axera)

在爱芯 AX8860 的 NPU 上用 llama.cpp 运行 Qwen3.8-27B（MXFP4 GGUF）：文本 + 图像输入，最长 256k 上下文，可选 MTP 投机解码，多并发（`-np 1..8`），OpenAI 兼容服务。
Qwen3.8-27B (MXFP4 GGUF) on the Axera AX8860 NPU with llama.cpp: text + image input, up to 256k context, optional MTP speculative decoding, multi-concurrency (`-np 1..8`), OpenAI-compatible server.

## 性能 / Performance

| | |
|---|---|
| decode | **13.8 tokens/s** |
| decode，MTP 投机解码 / with MTP (`MTP=1`) | 最高 / up to **35.1 tokens/s**（2.52x） |
| decode，多并发 / multi-concurrency (`-np 8`) | `N = 2` 聚合 **21.8 tokens/s**；`N = 4` 聚合 **40.4 tokens/s**；`N = 8` 聚合 **70.9 tokens/s** |
| 4k prompt，MTP / MTP on 4k | 13.5 → **20.8 tokens/s**（1.54x，accepted 32/90） |
| 4k prompt prefill | **1262 tokens/s**（3908 token 3.10 s） |
| 上下文 / context | 最长 / up to 262144 |

MTP（`MTP=1`，`-np 1`）按内容 / by content:

| 内容 / content | 普通 / plain | MTP | 加速 / speed-up | 接受率 / accept |
|---|---:|---:|---:|---:|
| 代码 / code | 13.9 | **35.1** | 2.52x | 0.785 |
| 中译英 / translation | 13.7 | **28.6** | 2.09x | 0.596 |
| Markdown 表格 / table | 13.8 | **31.0** | 2.25x | 0.687 |
| 数学解题 / maths | 13.8 | **32.0** | 2.32x | 0.709 |
| 中文短文 / Chinese essay | 13.7 | **20.6** | 1.51x | 0.342 |
| 英文故事 / English story | 13.7 | **20.4** | 1.49x | 0.338 |
| 代码，推荐采样 / code, sampled | 13.7 | **29.0** | 2.12x | 0.618 |
| 中文短文，推荐采样 / essay, sampled | 13.7 | **20.0** | 1.46x | 0.322 |

单位 tokens/s；每项最多生成 256 token，未注明的为贪心解码 / tokens/s; up to 256 tokens each, greedy unless noted.

多并发实测（同口径 `-np 8`，贪心解码，128 token/路）/ Multi-concurrency (`-np 8`, greedy, 128 tokens/lane):

| 并发 / concurrency | 单用户 / per-user | 聚合 / aggregate | 单步耗时 / step |
|---|---:|---:|---:|
| `N = 1` | **11.2** | **11.2** | 89 ms |
| `N = 2` | **10.9** | **21.8** | 92 ms |
| `N = 4` | **10.1** | **40.4** | 99 ms |
| `N = 8` | **8.9** | **70.9** | 113 ms |

`sh bench.sh` 复现 / reproduce（生成 128 token / 128 generated tokens；短 prompt 仅列耗时 / short prompts report time only）：

| prompt | `-c` | prompt 耗时 / time | decode tokens/s |
|---|---:|---:|---:|
| 5 token | 8192 | 0.22 s | — |
| 47 token | 8192 | 0.22 s | — |
| 3908 token | 8192 | 3.10 s | 13.6 |
| 5 token | 16384 | 0.21 s | — |
| 47 token | 16384 | 0.22 s | — |
| 3908 token | 16384 | 3.09 s | 13.6 |
| 3908 token，推荐采样 / sampled | 8192 | 3.09 s | 13.3 |

## 快速开始 / Quick start

```sh
sh run.sh "The capital of France is" 64           # 文本 / text
sh run.sh -i bus.jpg "Describe this image." 256   # 图像 / image
sh run.sh -c                                      # 命令行对话 / chat
sh run.sh -s 8080                                 # OpenAI 兼容服务 / server
NP=8 sh run.sh -s 8080                            # 8 路多并发（默认 CTX=65536）/ 8-way concurrency
NP=4 sh run.sh -s 8080                            # 4 路多并发（每路 16384 cell）/ 4-way concurrency
MTP=1 sh run.sh -s 8080                           # MTP 投机解码（仅 NP=1）/ speculative decoding (NP=1 only)
CTX=131072 sh run.sh -s 8080                      # 长上下文 / long context (default 16384)
sh bench.sh                                       # 性能复现 / benchmark
```

需要 AX8860，SDK V0.5.1 或更新；HF 下载的文件没有执行权限，用 `sh` 调用即可 / needs an AX8860 with SDK V0.5.1+; call the scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-27b-mxfp4.gguf` | 模型权重 / weights，14.8 GB，md5 `32f5a603d4f75edb16ccf7ff3a35bdd6` |
| `mmproj-qwen3.8-27b-bf16.gguf` | 视觉编码器 / vision encoder，931 MB，md5 `d2b989d06a0eb9109bab182ec2ff03f2` |
| `bin/` | llama.cpp 板端程序（静态链接）/ board programs (static) |
| `kernels/` | NPU kernel + `manifest.json`（含单并发与多并发 kernel） |
| `run.sh`，`chat_template.jinja` | 运行脚本与服务端对话模板 / run script and the server's chat template |
| `bench.sh` 及 prompt | 性能复现 / benchmark |
| `scenes/` | 8 个测试场景请求 / 8 scene requests |

## 说明 / Notes

- MTP 为可选：`MTP=1 sh run.sh -s` 显式开启（仅 `NP=1`），服务端不再用自适应门控把它关掉；不设置 `MTP` 时保持普通解码。贪心请求请显式带 `presence_penalty: 0` / MTP is opt-in: `MTP=1 sh run.sh -s` enables it explicitly (`NP=1` only) and bypasses the adaptive gate; without `MTP` the server stays non-speculative. Greedy requests should set `presence_penalty: 0`.
- 服务端默认使用模型卡推荐的采样参数，但 presence penalty 默认为 0（模型卡的 1.5 会让模型回避复述提示里出现过的内容，如文件名、数字、代码，影响 agent 与工具调用）；`PRESENCE_PENALTY=1.5 sh run.sh -s` 可恢复，请求里自带的 `presence_penalty` 优先。文本补全与图像描述为贪心解码 / the server uses the model card's recommended sampling, except that the presence penalty defaults to 0 (the card's 1.5 makes the model avoid repeating text from the prompt such as file names, numbers and code, which hurts agents and tool calls); `PRESENCE_PENALTY=1.5 sh run.sh -s` restores it, and a request's own `presence_penalty` wins. Completion and image description are greedy.
- 服务端默认关闭思考（`--reasoning off`），并允许对话中段的 system 消息（Codex 等 agent 客户端可用）/ the server does not think by default and accepts a mid-conversation system message (works with agent clients such as Codex).
- Prompt cache 默认放在 4 GB 内存（`NP=1`）；设置 `CACHE_DIR=<SSD 目录>` 可落盘，重启后仍能命中 / the prompt cache lives in 4 GB of host memory (`NP=1`); set `CACHE_DIR=<an SSD directory>` to keep it on disk across restarts.
- KV cache 为 FP8（E4M3）；长上下文使用滚动 checkpoint（默认 `-ctxcp 4`），内存不随上下文线性增长 / the KV cache is FP8 (E4M3); long context uses rolling checkpoints (default `-ctxcp 4`), so memory does not grow linearly with context.
- 运行时独占 NPU 4 核；服务端默认 `-np 1`，可通过 `NP=2..8` 开启多并发（支持多路纯文本、多路并发图片及图文混合输入；`NP > 1` 时默认 `CTX=65536` 按路均分，关闭 prompt cache 且不支持 `MTP=1`）/ takes all 4 NPU cores; the server defaults to `-np 1` and supports `NP=2..8` multi-concurrency (text, concurrent image, and mixed text+image; at `NP > 1`, `CTX` defaults to `65536` split across lanes, prompt cache is off, and `MTP=1` is disabled).
- `llama-bench` 可用，请加 `-b 4096 -ub 4096` / `llama-bench` works; pass `-b 4096 -ub 4096`.
- 个别环境下连续请求偶发 `ret = -3`，重试即可 / in rare cases a back-to-back request fails with `ret = -3`; retry it.
- MTP 每轮猜 3 个 token，由目标模型逐个验证；贪心时输出与普通解码一致 / MTP drafts 3 tokens per round, each verified by the target model; greedy output equals plain decoding.

## 正确性 / Correctness

- "The capital of France is" 的贪心输出与上一版逐字节相同；图像描述正确 / the greedy output of "The capital of France is" is byte-identical to the previous release; image descriptions correct.
- MTP 默认关闭（`MTP=1` 开启）；开启后输出由目标模型逐 token 验证，与普通贪心解码一致 / MTP is off by default (`MTP=1` enables it); every draft is verified by the target model and greedy output equals plain decoding.
- 多并发（`NP=2..8`）已通过纯文本并发、多路图片并发（`N=1/4/8`）、图文混合并发（4 文本 + 4 图片）及多轮图文问答回归验证；单路与 `-np 1` 在贪心解码下仅在近似平局 token 处可能因 batched matmul 累加顺序不同而分歧，不存在跨路状态串扰 / multi-concurrency (`NP=2..8`) is verified on concurrent text, concurrent images (`N=1/4/8`), mixed text+image (4 text + 4 image), and multi-turn image Q&A; greedy output may differ from `-np 1` only at near-tie tokens due to batched matmul reduction order, with no cross-lane state leakage.
- `r3client.py grow` 到 ≥60k prompt token 不 OOM，checkpoint 内存平稳 / `r3client.py grow` reaches ≥60k prompt tokens without OOM and checkpoint memory stays flat.

## 源码 / Sources

- llama.cpp：[Nnow2024/llama.cpp](https://github.com/Nnow2024/llama.cpp) `feat/qwen38-27b-multibatch` @ `682579d`
- kernel 源码 / kernel sources：[Nnow2024/ax-dsl-kernels](https://github.com/Nnow2024/ax-dsl-kernels) `feat/qwen38-27b-multibatch`（`models/qwen38_27b`）

## 许可协议 / License

主模型与视觉编码器权重均遵循 **Apache-2.0** 许可协议（源自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）/ Both the target model and vision encoder weights are released under the **Apache-2.0** license.

## 更新 / Changelog

- 2026-12-16：更新静态板端二进制（`682579d`）与 NPU kernel，新增 2–8 路多并发支持（`NP=2..8 sh run.sh -s`，`N=8` 聚合 70.9 tokens/s），支持多路并发图片与图文混合输入；修复 `--kv-unified` 下的多并发 cell 跟踪并将 mixed-step 默认切分为 `t128`；`-np 1` 路径、MTP 与输出保持兼容 / Updated static board binaries (`682579d`) and NPU kernels with 2–8-way multi-concurrency (`N=8` aggregate 70.9 tokens/s) for text, concurrent image, and mixed text+image workloads; fixed `--kv-unified` cell tracking and defaulted mixed-step to `t128`; `-np 1`, MTP, and outputs remain compatible.
- 2026-11-11：服务端未指定模板时自动使用包内 `chat_template.jinja`（手动启动的服务不再让 agent 客户端收到 HTTP 500）；服务模式 presence penalty 默认改为 0 / the server uses the package's `chat_template.jinja` when no template is given (a hand-started server no longer answers agent clients with HTTP 500); the server's default presence penalty is now 0.
- 2026-11-09：统一板端 bin；MTP 验证逻辑修复；贪心场景显式 `presence_penalty: 0`；perplexity 固定走全 logits / unified board bins; MTP verification fixes; explicit `presence_penalty: 0` in greedy scenes; perplexity keeps the full-logits head.
