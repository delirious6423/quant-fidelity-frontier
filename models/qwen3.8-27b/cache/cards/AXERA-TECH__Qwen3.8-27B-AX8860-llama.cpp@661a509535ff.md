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
  - dflash
---

# Qwen3.8-27B on AX8860 (llama.cpp + ggml-axera)

在爱芯 AX8860 的 NPU 上用 llama.cpp 运行 Qwen3.8-27B（MXFP4 GGUF）：文本 + 图像输入，最长 256k 上下文，可选 MTP（单路）或 DFlash2（单路/多并发）投机解码，多并发（`-np 1..8`），OpenAI 兼容服务。
Qwen3.8-27B (MXFP4 GGUF) on the Axera AX8860 NPU with llama.cpp: text + image input, up to 256k context, optional MTP (single-lane) or DFlash2 (single/multi-concurrency) speculative decoding, multi-concurrency (`-np 1..8`), OpenAI-compatible server.

## 性能 / Performance

测试平台：AX8860（4 核 NPU，LPDDR5X 7500 MT/s，SDK `V0.11.0_20261211160211`）/ Hardware: AX8860 (4-core NPU, LPDDR5X-7500, SDK `V0.11.0_20261211160211`).

| | |
|---|---|
| decode | **13.8–14.2 tokens/s** |
| decode，MTP 投机解码 / with MTP (`MTP=1`) | 最高 / up to **35.1 tokens/s**（**2.52x**） |
| decode，DFlash2 投机解码 / with DFlash2 (`DFLASH=1`) | 6 类贪心均值 **33.1 tokens/s**（`scenes` 最高 **44.2 tokens/s**，**3.23x**；代码单路最高 **59.8 tokens/s**，**4.3x**）；`N = 4` 聚合 **149.5**（E2E **133.6**）；`N = 8` 聚合 **157.5 tokens/s**（E2E **136.9 tokens/s**） |
| decode，多并发 / multi-concurrency (`-np 8` / `-np 4`) | 普通 `N = 2` **21.8** / `N = 4` **40.4** / `N = 8` **70.9 tokens/s**；DFlash2 `N = 2` **84.2**（E2E **77.2**）/ `N = 4` **149.5**（E2E **133.6**）/ `N = 8` **157.5 tokens/s**（E2E **136.9 tokens/s**） |
| 4k prompt，MTP / MTP on 4k | 13.5 → **20.8 tokens/s**（1.54x，accepted 32/90） |
| 4k prompt prefill | **1262 tokens/s**（3908 token 3.10 s） |
| 上下文 / context | 最长 / up to 262144 |

按内容对比（同条件 `-np 1`，`scenes/` 8 场景；`MTP=1` 或 `DFLASH=1`）/ By content (matched `-np 1`, 8 `scenes/` workloads; `MTP=1` or `DFLASH=1`):

| 内容 / content | 普通 / plain | MTP | **DFlash2** | **DFlash2 加速 / speed-up** |
|---|---:|---:|---:|---:|
| 代码 / code | 13.9 | 35.1 | **38.4** | **2.76x** |
| 中译英 / translation | 13.7 | 28.6 | **44.2** | **3.23x** |
| Markdown 表格 / table | 13.8 | 31.0 | **36.2** | **2.62x** |
| 数学解题 / maths | 13.8 | 32.0 | **42.4** | **3.07x** |
| 中文短文 / Chinese essay | 13.7 | 20.6 | **15.7** | 1.15x |
| 英文故事 / English story | 13.7 | 20.4 | **21.5** | **1.57x** |
| 代码，推荐采样 / code, sampled | 13.7 | 29.0 | **28.7** | **2.09x** |
| 中文短文，推荐采样 / essay, sampled | 13.7 | 20.0 | **12.4** | 0.91x |

单位 tokens/s；每项最多生成 256 token，未注明的为贪心解码 / tokens/s; up to 256 tokens each, greedy unless noted.

DFlash2 多并发实测（`DFLASH=1`，`block_size=8`，`--spec-draft-n-max 7`，贪心解码，`-np 4` / `-np 8`）/ DFlash2 multi-concurrency (`DFLASH=1`, `block_size=8`, `--spec-draft-n-max 7`, greedy, `-np 4` / `-np 8`):

| 并发 / 场景 / workload | 单用户 / per-user | 聚合 / aggregate | 端到端 / E2E | 说明 / notes |
|---|---:|---:|---:|---|
| `N = 1` 代码 / code (Fibonacci, 128 tok) | **59.8** | **59.8** | **55.0** | `verify_1x8` |
| `N = 2` 代码 / code (Fibonacci, 128 tok/路) | **42.1** | **84.2** | **77.2** | `verify_2x8` + `lm_head.verify16` |
| `N = 4` 代码 / code (Fibonacci, 128 tok/路) | **37.4** | **149.5** | **133.6** | `verify_4x8` + `lm_head.verify32` |
| `N = 8` 代码 / code (Fibonacci, 128 tok/路, `-np 8`) | **19.7** | **157.5** | **136.9** | `dflash.draft8` + `verify_4x8 × 2` |
| `N = 4` 异构 4 路 / heterogeneous 4-way | — | — | **59.6** | 代码/数学/散文混合（长尾散文接受率较低） |
| `N = 8` 异构 8 路 / heterogeneous 8-way (`-np 8`) | **16.9** | **134.9** | **78.2** | 代码/数学/散文混合（8 路并发，0 错误） |
| `N = 4` 图文混合 / mixed 2IMG + 2TXT | — | — | **34.5** | 2 张图识别准确，0 错误 |
| `N = 4` 并发 4 图 / concurrent 4IMG | — | — | **25.2** | 4 张图识别准确，0 错误 |

单位 tokens/s；聚合为纯 decode 吞吐，端到端（E2E）为总生成 token 除以端到端 wall-clock（含 prefill/ViT）/ tokens/s; aggregate is decode-only throughput, and E2E is total completion tokens divided by end-to-end wall time (including prefill/ViT).

多并发实测（普通解码，同口径 `-np 8`，贪心解码，128 token/路）/ Multi-concurrency (plain decode, `-np 8`, greedy, 128 tokens/lane):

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
MTP=1 sh run.sh -s 8080                           # MTP 投机解码（仅 NP=1）/ MTP speculative decoding (NP=1 only)
DFLASH=1 sh run.sh -s 8080                        # DFlash2 投机解码（单路）/ DFlash2 speculative decoding (NP=1)
DFLASH=1 NP=4 sh run.sh -s 8080                   # DFlash2 4 路多并发（纯文本+多模态）/ DFlash2 4-way concurrency
DFLASH=1 NP=8 sh run.sh -s 8080                   # DFlash2 8 路多并发（默认 LLAMA_DFLASH_MAX_CONC=8）/ DFlash2 8-way concurrency
CTX=131072 sh run.sh -s 8080                      # 长上下文 / long context (default 16384)
sh bench.sh                                       # 性能复现 / benchmark
```

需要 AX8860，SDK V0.5.1 或更新；HF 下载的文件没有执行权限，用 `sh` 调用即可 / needs an AX8860 with SDK V0.5.1+; call the scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-27b-mxfp4.gguf` | 主模型权重 / target weights，14.8 GB，md5 `32f5a603d4f75edb16ccf7ff3a35bdd6` |
| `mmproj-qwen3.8-27b-bf16.gguf` | 视觉编码器 / vision encoder，931 MB，md5 `d2b989d06a0eb9109bab182ec2ff03f2` |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 投机解码草稿权重（Q8_0 GGUF，Apache-2.0）/ DFlash2 draft weights (Q8_0 GGUF, Apache-2.0)，1.92 GiB，md5 `128d85f1eef5bb08e281cb760e68f7c6` |
| `bin/` | llama.cpp 板端程序（静态链接）/ board programs (static) |
| `kernels/` | NPU kernel + `manifest.json`（含单并发、多并发与 DFlash2 kernel，按需懒加载） |
| `run.sh`，`chat_template.jinja` | 运行脚本与服务端对话模板 / run script and the server's chat template |
| `bench.sh` 及 prompt | 性能复现 / benchmark |
| `scenes/` | 8 个测试场景请求 / 8 scene requests |

## 说明 / Notes

- 投机解码为可选：`MTP=1 sh run.sh -s` 显式开启 MTP（仅 `NP=1`）；`DFLASH=1 sh run.sh -s` 或 `DFLASH=1 NP=4 sh run.sh -s` 显式开启 DFlash2（支持 `NP=1..8` 纯文本与多模态）；二者互斥。不设置 `MTP` 和 `DFLASH` 时保持普通解码，且多并发与 DFlash2 kernel 均按需懒加载，不增加 `-np 1` / `MTP=1` 启动开销。贪心请求请显式带 `presence_penalty: 0` / Speculative decoding is opt-in: `MTP=1` enables MTP (`NP=1` only), `DFLASH=1` enables DFlash2 (`NP=1..8`, text & multimodal), and the two are mutually exclusive. Without them the server stays non-speculative; multi-concurrency and DFlash2 kernels load lazily on demand with zero overhead on `-np 1` / `MTP=1`. Greedy requests should set `presence_penalty: 0`.
- 服务端默认使用模型卡推荐的采样参数，但 presence penalty 默认为 0（模型卡的 1.5 会让模型回避复述提示里出现过的内容，如文件名、数字、代码，影响 agent 与工具调用）；`PRESENCE_PENALTY=1.5 sh run.sh -s` 可恢复，请求里自带的 `presence_penalty` 优先。文本补全与图像描述为贪心解码 / the server uses the model card's recommended sampling, except that the presence penalty defaults to 0 (the card's 1.5 makes the model avoid repeating text from the prompt such as file names, numbers and code, which hurts agents and tool calls); `PRESENCE_PENALTY=1.5 sh run.sh -s` restores it, and a request's own `presence_penalty` wins. Completion and image description are greedy.
- 服务端默认关闭思考（`--reasoning off`），并允许对话中段的 system 消息（Codex 等 agent 客户端可用）/ the server does not think by default and accepts a mid-conversation system message (works with agent clients such as Codex).
- Prompt cache 默认放在 4 GB 内存（`NP=1`）；设置 `CACHE_DIR=<SSD 目录>` 可落盘，重启后仍能命中 / the prompt cache lives in 4 GB of host memory (`NP=1`); set `CACHE_DIR=<an SSD directory>` to keep it on disk across restarts.
- KV cache 为 FP8（E4M3）；长上下文使用滚动 checkpoint（默认 `-ctxcp 4`），内存不随上下文线性增长 / the KV cache is FP8 (E4M3); long context uses rolling checkpoints (default `-ctxcp 4`), so memory does not grow linearly with context.
- 运行时独占 NPU 4 核；服务端默认 `-np 1`，可通过 `NP=2..8` 开启多并发（支持多路纯文本、多路并发图片及图文混合输入；`NP > 1` 时默认 `CTX=65536`，采用动态统一 KV 页表按需共享整池物理页，单路可动态突破 `CTX / NP` 上限，关闭 prompt cache 且不支持 `MTP=1`）/ takes all 4 NPU cores; the server defaults to `-np 1` and supports `NP=2..8` multi-concurrency (text, concurrent image, and mixed text+image; at `NP > 1`, `CTX` defaults to `65536` with a dynamic unified KV page table so active lanes share the full pool and can exceed `CTX / NP`; prompt cache is off and `MTP=1` is disabled).
- `llama-bench` 可用，请加 `-b 4096 -ub 4096` / `llama-bench` works; pass `-b 4096 -ub 4096`.
- 个别环境下连续请求偶发 `ret = -3`，重试即可 / in rare cases a back-to-back request fails with `ret = -3`; retry it.
- MTP 每轮猜 3 个 token、DFlash2 每轮以 `block_size=8`（7 个 draft token）并行生成，均由目标模型逐个验证；贪心时输出与普通解码一致 / MTP drafts 3 tokens per round and DFlash2 drafts 7 tokens (`block_size=8`) per round, each verified by the target model; greedy output matches plain decoding.

## 正确性 / Correctness

- "The capital of France is" 的贪心输出与上一版逐字节相同；图像描述正确 / the greedy output of "The capital of France is" is byte-identical to the previous release; image descriptions correct.
- MTP 默认关闭（`MTP=1` 开启）；开启后输出由目标模型逐 token 验证，与普通贪心解码一致 / MTP is off by default (`MTP=1` enables it); every draft is verified by the target model and greedy output equals plain decoding.
- DFlash2 默认关闭（`DFLASH=1` 开启）；已通过 `N=1`、`N=2`、`N=4` 纯文本同/异构并发、`2IMG+2TXT` 混合并发及 `4IMG` 并发图片验证，所有图片识别准确，日志 `SEQ_MISS` / `GGML_ASSERT` / `abort` 错误计数为 0 / DFlash2 is off by default (`DFLASH=1` enables it); verified on `N=1/2/4` homogeneous and heterogeneous text, `2IMG+2TXT` mixed, and `4IMG` concurrent image workloads with accurate vision outputs and zero `SEQ_MISS` / `GGML_ASSERT` / `abort` errors.
- 多并发（`NP=2..8`）已通过纯文本并发、多路图片并发（`N=1/4/8`）、图文混合并发（4 文本 + 4 图片）及多轮图文问答回归验证；单路与 `-np 1` 在贪心解码下仅在近似平局 token 处可能因 batched matmul 累加顺序不同而分歧，不存在跨路状态串扰 / multi-concurrency (`NP=2..8`) is verified on concurrent text, concurrent images (`N=1/4/8`), mixed text+image (4 text + 4 image), and multi-turn image Q&A; greedy output may differ from `-np 1` only at near-tie tokens due to batched matmul reduction order, with no cross-lane state leakage.
- `r3client.py grow` 到 ≥60k prompt token 不 OOM，checkpoint 内存平稳 / `r3client.py grow` reaches ≥60k prompt tokens without OOM and checkpoint memory stays flat.

## 源码 / Sources

- llama.cpp：[Nnow2024/llama.cpp](https://github.com/Nnow2024/llama.cpp) `feat/qwen38-27b-dflash2` @ `307f4ff7e`（已合入 `axera-dev` @ `72f5454bd`）
- kernel 源码 / kernel sources：[Nnow2024/ax-dsl-kernels](https://github.com/Nnow2024/ax-dsl-kernels) `feat/qwen38-27b-dflash2` @ `1de5150`（`models/qwen38_27b`，已合入 `main` @ `86f69c3`）

## 许可协议 / License

主模型、视觉编码器与 DFlash2 草稿模型权重均遵循 **Apache-2.0** 许可协议（源自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）/ Target model, vision encoder, and DFlash2 draft weights are released under the **Apache-2.0** license.

## 更新 / Changelog

- 2026-12-18：同步上游 `llama.cpp` `axera-dev`（`72f5454bd`）与 `ax-dsl-kernels` `main`（`86f69c3`），并为 `qwen38_27b` 移植动态统一 KV 页表与专用 scratch 页隔离，更新静态板端二进制（`307f4ff7e`）与 `run.sh`（`DFLASH=1` 默认 `LLAMA_DFLASH_MAX_CONC=8`）；板端全量复测（SDK `V0.11.0_20261211160211`）通过：`NP=8 CTX=65536` 下单路 16k needle 与 12k+3 短文本混合并发均精准召回，`DFLASH=1` 代码 `N=4` 聚合 **149.5 tokens/s**（E2E **133.6**）、`N=8` 聚合 **157.5 tokens/s**（E2E **136.9**），`Plain NP=1` / `MTP=1` / `Plain NP=8` / 多模态全项 0 错误 / Synced upstream `llama.cpp` `axera-dev` (`72f5454bd`) and `ax-dsl-kernels` `main` (`86f69c3`), ported dynamic unified KV page table and scratch page isolation to `qwen38_27b`, and updated static board binaries (`307f4ff7e`) and `run.sh` (`LLAMA_DFLASH_MAX_CONC=8` for `DFLASH=1`); verified on board (SDK `V0.11.0_20261211160211`) with 16k needle and mixed 12k+short concurrency passing under `NP=8 CTX=65536`, `DFLASH=1` code reaching **149.5 tokens/s** (`N=4`) and **157.5 tokens/s** (`N=8`), and 0 errors across all modes.
- 2026-12-17：更新静态板端二进制（`de33adb`）与 NPU kernel，新增 DFlash2 多并发投机解码支持（`DFLASH=1 sh run.sh -s`，`N=1` 纯 decode 59.6 tokens/s、`N=4` 聚合 138.8 tokens/s / E2E 115.9 tokens/s，支持多路纯文本与多路图片/图文混合并发）；纳入 `Qwen3.8-27B-DFlash2-Q8_0.gguf` 与 13 个懒加载 DFlash2 kernel（含 `verify_1x8/2x8/4x8`、`lm_head.verify16/32`、`dflash.draft/4/8` 等）；`-np 1` 普通解码、普通多并发与 `MTP=1` 路径保持兼容 / Updated static board binaries (`de33adb`) and NPU kernels with DFlash2 multi-concurrency speculative decoding (`DFLASH=1`, `N=1` decode 59.6 tokens/s, `N=4` aggregate 138.8 tokens/s / E2E 115.9 tokens/s, text & multimodal); added `Qwen3.8-27B-DFlash2-Q8_0.gguf` and 13 lazy-loaded DFlash2 kernels; `-np 1` plain decode, plain multi-concurrency, and `MTP=1` remain compatible.
- 2026-12-16：更新静态板端二进制（`913ea9b`）与 NPU kernel，新增 2–8 路多并发支持（`NP=2..8 sh run.sh -s`，`N=8` 聚合 70.9 tokens/s），支持多路并发图片与图文混合输入；修复 `--kv-unified` 下的多并发 cell 跟踪并将 mixed-step 默认切分为 `t128`；`-np 1` 路径、MTP 与输出保持兼容 / Updated static board binaries (`913ea9b`) and NPU kernels with 2–8-way multi-concurrency (`N=8` aggregate 70.9 tokens/s) for text, concurrent image, and mixed text+image workloads; fixed `--kv-unified` cell tracking and defaulted mixed-step to `t128`; `-np 1`, MTP, and outputs remain compatible.
- 2026-11-11：服务端未指定模板时自动使用包内 `chat_template.jinja`（手动启动的服务不再让 agent 客户端收到 HTTP 500）；服务模式 presence penalty 默认改为 0 / the server uses the package's `chat_template.jinja` when no template is given (a hand-started server no longer answers agent clients with HTTP 500); the server's default presence penalty is now 0.
- 2026-11-09：统一板端 bin；MTP 验证逻辑修复；贪心场景显式 `presence_penalty: 0`；perplexity 固定走全 logits / unified board bins; MTP verification fixes; explicit `presence_penalty: 0` in greedy scenes; perplexity keeps the full-logits head.
