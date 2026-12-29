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

在爱芯 **AX8860 / AX8860P** 的 NPU 上用 `llama.cpp` 运行 **Qwen3.8-27B**（MXFP4 GGUF）：文本 + 图像输入，最长 **256K** 上下文，FP8 KV Cache，**默认开启 DFlash2 块扩散投机解码**（支持单路及 2–8 路多并发纯文本与多模态），统一分页 KV（`-kvu`）与多用户 LCP/RAM 前缀缓存，OpenAI 兼容服务。

Qwen3.8-27B (MXFP4 GGUF) on the Axera **AX8860 / AX8860P** NPU with `llama.cpp`: text + image input, up to **256K** context, FP8 KV Cache, **DFlash2 block-diffusion speculative decoding ON by default** (single-lane & 2–8-way concurrent text/multimodal), unified paged KV (`-kvu`) with multi-user LCP/RAM prefix caching, OpenAI-compatible server.

## 性能 / Performance

> 以下结果均在 AX8860 / AX8860P 平台实测（默认关闭思考 `--reasoning off`，推荐 SDK `V0.9.0+`，最低 `V0.5.1+`；提交 `03c686b01` / `6982c85`）/ Measured on AX8860 / AX8860P (thinking off by default via `--reasoning off`; recommended SDK `V0.9.0+`, minimum `V0.5.1+`; commits `03c686b01` / `6982c85`).

| 指标 / Metric | 实测性能 / Measured |
|---|---|
| 单路普通解码 / plain decode (`DFLASH=0`) | **14.0–14.1 tokens/s** |
| **单路 DFlash2 投机解码（默认）/ DFlash2 (`NP=1`, default)** | 代码 **58.8** / 翻译 **61.5** / 数学 **55.9** / 中文短文 **20.5** / SVG 动画 **68.7** / Fibonacci 代码 **75.3** / 麦克劳林推导 **92.2 tokens/s**（最高 **6.5×**） |
| **DFlash2 多并发 / DFlash2 multi-concurrency (`NP=2..8`)** | 麦克劳林：`N=4` 聚合 **267.1**（单路 **66.5**，E2E **224.2**）/ `N=8` 聚合 **349.5 tokens/s**（单路 **45.4**，E2E **289.2**）；Fibonacci 代码（128t）：`N=2` 聚合 **122.3** / `N=4` 聚合 **181.9–210.6** / `N=8` 聚合 **252.1–254.9 tokens/s**（E2E **205.7–213.7**）；混合负载：`N=4` 聚合 **93.6** / `N=8` 聚合 **142.8 tokens/s** |
| **普通多并发 / plain multi-concurrency (`NP=8, DFLASH=0`)** | `N=1` **14.0** / `N=2` **27.4** / `N=4` **49.8** / `N=8` 聚合 **80.5–84.4 tokens/s** |
| **多模态并发（DFlash2 `NP=4`）/ Multimodal concurrent** | `2IMG+2TXT` E2E **57.6 tokens/s**；`4IMG` 并发 4 图 E2E **48.7 tokens/s** |
| 长上下文 prefill / long prompt prefill | 4K prompt **1,326.7 tokens/s**；12K–16K prompt **1,263 tokens/s**；Prompt Cache 186 MiB 保存 **16–18 ms** |
| 上下文与显存 / context & CMM | 最长 / up to **262,144**（`NP=4..8 -c 262144 -kvu` 峰值 CMM 约 **26.7–27.9 GiB**） |

按内容对比（同条件 `-np 1`，`scenes/` 场景 + `svg_pelican` + `maclaurin`，最多生成 256 token，未注明为贪心解码）/ By content (matched `-np 1`, `scenes/` workloads + `svg_pelican` + `maclaurin`, up to 256 tokens, greedy unless noted):

| 内容 / content | 普通 / plain | **DFlash2** | **加速 / speed-up** |
|---|---:|---:|---:|
| 代码 / code (`1_code`) | 14.1 | **58.8** | **4.17×** |
| 中译英 / translation (`2_translate`) | 14.1 | **61.5** | **4.36×** |
| Markdown 表格 / table (`3_table`) | 14.1 | **47.2** | **3.35×** |
| 数学解题 / maths (`4_math`) | 14.1 | **55.9** | **3.96×** |
| 中文短文 / Chinese essay (`5_zh_essay`) | 14.1 | **20.5** | **1.45×** |
| 英文故事 / English story (`6_en_story`) | 14.1 | **32.8** | **2.33×** |
| 代码，推荐采样 / code, sampled (`7_code_rec`) | 14.1 | **39.1** | **2.77×** |
| 中文短文，推荐采样 / essay, sampled (`8_zh_essay_rec`) | 14.1 | **16.1** | **1.14×** |
| SVG 动画 / animated SVG (`svg_pelican`) | 14.1 | **68.7** | **4.87×** |
| 麦克劳林推导 / Maclaurin (`maclaurin`) | 14.1 | **92.2** | **6.53×** |

DFlash2 多并发实测（默认开启 DFlash2，`block_size=8`，`--spec-draft-n-max 7`，贪心解码，`-c 262144 -kvu`）/ DFlash2 multi-concurrency (default DFlash2, `block_size=8`, `--spec-draft-n-max 7`, greedy, `-c 262144 -kvu`):

| 并发 / 场景 / workload | 单用户 / per-user | 聚合 / aggregate | 端到端 / E2E | 核路径 / kernel path |
|---|---:|---:|---:|---|
| `N = 1` 代码 / code (Fibonacci, 128 tok) | **74.8** | **75.3** | **62.9** | `verify_1x8_dyn` + `draft_b8_opt` + `lm_head.argmax` |
| `N = 2` 代码 / code (Fibonacci, 128 tok/路) | **60.7** | **122.3** | **104.0** | `verify_2x8_dyn` + `lm_head.verify16.argmax` |
| `N = 4` 麦克劳林推导 / Maclaurin (256 tok/路) | **66.5** | **267.1** | **224.2** | `verify_4x8_dyn` + `draft_4x8_opt` + `lm_head.verify32.argmax` |
| `N = 4` 代码 / code (Fibonacci, 128 tok/路) | **45.1–52.3** | **181.9–210.6** | **150.4–172.3** | `verify_4x8_dyn` + `draft_4x8_opt` + `lm_head.verify32.argmax` |
| `N = 4` 混合负载 / mixed (中/英/代码/数学, 256 tok/路) | **38.7** | **93.6** | **88.2** | `verify_4x8_dyn` |
| `N = 8` 麦克劳林推导 / Maclaurin (256 tok/路) | **45.4** | **349.5** | **289.2** | 单发 `verify_8x8_dyn` + `draft_8x8_opt` + `lm_head.verify64.argmax` |
| `N = 8` 代码 / code (Fibonacci, 128 tok/路) | **31.3–35.8** | **252.1–254.9** | **205.7–213.7** | 单发 `verify_8x8_dyn` + `draft_8x8_opt` + `lm_head.verify64.argmax` |
| `N = 8` 混合负载 / mixed (中/英/代码/数学, 256 tok/路) | **28.4** | **142.8** | **133.4** | `verify_8x8_dyn` |
| `N = 4` 图文混合 / `2IMG + 2TXT` (128 tok/路) | — | — | **57.6** | `vit3072` + `verify_4x8_dyn`，识别准确，0 错误 |
| `N = 4` 并发 4 图 / `4IMG` (128 tok/路) | — | — | **48.7** | `vit3072` + `verify_4x8_dyn`，识别准确，0 错误 |

普通多并发实测（`NP=8 DFLASH=0`，单发 64 层 `batch_decode_b8_dyn`，贪心解码，128 token/路）/ Plain multi-concurrency (`NP=8 DFLASH=0`, 64-layer `batch_decode_b8_dyn`, greedy, 128 tokens/lane):

| 并发 / concurrency | 单用户 / per-user | 聚合 / aggregate |
|---|---:|---:|
| `N = 1` | **13.9** | **14.0** |
| `N = 2` | **13.6** | **27.4** |
| `N = 4` | **12.4** | **49.8** |
| `N = 8` | **10.3–10.5** | **80.5–84.4** |

## 快速开始 / Quick start

```sh
sh run.sh "The capital of France is" 64           # 文本 / text (greedy)
sh run.sh -i bus.jpg "Describe this image." 256   # 图像 / image (greedy)
sh run.sh -c                                      # 命令行对话 / chat
sh run.sh -s 8080                                 # OpenAI 兼容服务（默认开启 DFlash2，CTX=32768）
CTX=131072 sh run.sh -s 8080                      # 128K 单用户 Agent / MCP 服务
NP=4 sh run.sh -s 8080                            # 4 路并发（-c 262144 -kvu，4x8 DFlash2 + LCP/RAM 缓存）
NP=8 sh run.sh -s 8080                            # 8 路并发（-c 262144 -kvu，8x8 DFlash2 + LCP/RAM 缓存）
DFLASH=0 sh run.sh -s 8080                        # 关闭投机解码（纯原生 / batch8 普通解码）
REASONING=auto sh run.sh -s 8080                  # 按需开启思考模式（默认关闭）
CACHE_DIR=/mnt/ssd/cache sh run.sh -s 8080        # 使用 SSD 持久化 Prompt Cache
sh bench.sh                                       # 性能复现 / benchmark
```

需要 AX8860 / AX8860P，推荐 SDK `V0.9.0+`（最低 `V0.5.1+`）；HF 下载的文件没有执行权限，用 `sh` 调用即可 / requires AX8860 / AX8860P with SDK `V0.9.0+` recommended (`V0.5.1+` minimum); invoke scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-27b-mxfp4.gguf` | 主模型权重 / target weights，14.8 GB，md5 `32f5a603d4f75edb16ccf7ff3a35bdd6` |
| `mmproj-qwen3.8-27b-bf16.gguf` | 视觉编码器 / vision encoder，931 MB，md5 `d2b989d06a0eb9109bab182ec2ff03f2` |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 投机解码草稿权重（Q8_0 GGUF，Apache-2.0）/ DFlash2 draft weights (Q8_0 GGUF, Apache-2.0)，1.92 GiB，md5 `128d85f1eef5bb08e281cb760e68f7c6` |
| `bin/` | ARM64 静态链接 `llama.cpp` 程序（`03c686b01`，`llama-server/cli/completion/mtmd-cli/bench/perplexity`） |
| `kernels/` | 34 个 NPU kernel + `manifest.json`（全部文本算子均通过硬件同步屏障、SDMA 通道切换串行化与 ABI 一致性静态审计） |
| `run.sh`，`chat_template.jinja` | 运行脚本与服务端对话模板 / run script and server chat template |
| `bench.sh`，`scenes/` | 性能复现脚本与 8 个测试场景 |

## 说明 / Notes

- **DFlash2 默认开启（已移除旧版 MTP）**：当目录存在 `Qwen3.8-27B-DFlash2-Q8_0.gguf` 时，`run.sh -s` 默认开启 DFlash2（支持 `NP=1..8` 纯文本与多模态），所有场景（含低接受率中文短文与 8 路异构并发）均超越普通解码；如需关闭可设 `DFLASH=0`。贪心请求请显式带 `presence_penalty: 0`。
- **多用户统一分页 KV 与 LCP 前缀缓存**：`NP > 1` 默认 `-c 262144 -kvu`（峰值仅占约 26.7–27.9 GiB CMM），支持多用户共享系统提示词 LCP 路由与 RAM/SSD 前缀缓存命中（8 核并行 `slot_state` 保存 186 MiB 仅 ~17 ms）。
- 服务端默认关闭思考（`--reasoning off`）、`presence_penalty` 默认为 0（适配 Agent/工具调用，不抑制复述文件名/代码；`PRESENCE_PENALTY=1.5` 可恢复模型卡设置）。

## 正确性与稳定性 / Correctness & Stability

- **全量静态算子审计 / Static kernel audit**：全部文本 / Prefill / Decode / DFlash2 / LM Head 算子均通过硬件同步屏障、SDMA 通道切换串行化与 ABI 一致性静态审计（0 违规），消除多并发长程任务中的硬件调度超时风险。
- **精度与功能验证 / Accuracy & functional checks**：
  - 贪心 `"The capital of France is" → "Paris"`、Maclaurin 级数推导、VLM `bus.jpg`（单路、`2IMG+2TXT`、`4IMG` 准确识别蓝白公交、`M1 SOL SEVILLA` / `EMT MADRID` / `cero emisiones` 与前景人物）、4K/16K 大海捞针（普通与 DFlash2 双路径均精准召回）；
  - `NP=4` 与 `NP=8` 256K 统一分页 KV（`-c 262144 -kvu`）：多路异构并发零跨槽串话、多轮 RAM/LCP 前缀缓存精准命中与精确秘钥召回。
- **长稳压测 / Stress stability**：
  - 4 并发 256K 统一 KV 池 12 轮冷启混跑压测（覆盖中英文高熵散文触发自适应降级、代码/数学 `4×8` DFlash2、3 解码+1 长提示交错 `mixed_step` 与多轮 LCP/RAM/`-ctxcp` 检查点回滚）：**12/12 全部通过**，**0 异常超时、0 单槽空输出、0 跨槽串话、12/12 缓存命中与秘钥召回、退出后 0 KB CMM 泄漏**；
  - 单路 Growing-Context Agent 16 轮长烤（16/16 PASS）与 8 路并发 48 轮 Agent 工具调用长烤（48/48 PASS），0 泄漏。

## 源码 / Sources

- `llama.cpp`：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `opt/qwen38-27b-dflash2-multiuser` @ `03c686b01`
- kernel 源码 / kernel sources：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) `opt/qwen38-27b-dflash2-multiuser` @ `6982c85`（`models/qwen38_27b`）

## 许可协议 / License

主模型、视觉编码器与 DFlash2 草稿模型权重均遵循 **Apache-2.0** 许可协议（源自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）/ Target model, vision encoder, and DFlash2 draft weights are released under the **Apache-2.0** license.

## 更新 / Changelog

- **2026-12-28（`03c686b01` / `6982c85`）**：**多并发 NPU 稳定性加固、27 核洁净重编与多轮缓存修复**
  - **27 个文本算子洁净重编**：采用加固的 SDMA 通道切换串行化与条件分支换入换出修复，重编全部 **27** 个文本 / Prefill / Decode / DFlash2 / Mixed-Step / LM Head 算子，全部通过硬件同步屏障、SDMA 切换规则与 ABI 一致性静态审计。
  - **算子层修复**：将 `verify_dflash_dyn` 的 KV 写入移至注意力计算之后并完善验证步同步；修复全掩码分页注意力数值边界与 `mixed_step` 分段长度保护；为 `dflash_draft_opt` 实现按槽独立门控。
  - **运行时修复**：补齐输出头直接写入前的 ARM64 D-Cache 刷出；将 KV 占位页严格隔离在活跃页池之外并强化页索引边界保护；补齐 `qwen38_27b` 多槽 `state_seq_commit` 与安全恢复校验，并修复 `slot_commit_verify` 在部分接受后未回写最新位置导致的多轮缓存回退问题；修复混合批状态回滚、拒绝采样命中结束符立即停止、草稿队列复位、线程池互斥与大缓冲分块缓存刷出。
  - **长稳与零回退验证**：4 并发 256K 12 轮冷启混跑压测全部通过（0 超时、0 空输出、0 跨槽串话、12/12 多轮缓存命中、0 KB CMM 泄漏），`NP=1/4/8` 与多模态性能零回退。
- **2026-12-25**：
  - 全包 NPU 核通过硬件同步屏障静态审计，移除旧版 MTP 核并统一至 DFlash2 路线。
  - **纯无损单用户与多用户 DFlash2 引擎升级**（`llama.cpp` @ `58d50b690`，`ax-dsl-kernels` @ `9337778`）：
    - 引入单发 64 层无分支动态 `verify_{1,2,4,8}x8_dyn`（片上融合 `dflash_fc`）与 `batch_decode_b8_dyn`；
    - 引入片上融合 `sel_hidden` + 仅草稿行 LM Head 的 `dflash2_draft_{b8,4x8,8x8,8x4}_opt` 与 `lm_head.verify{8,16,32,64}.argmax`（支持按行 greedy 位掩码）；
    - 支持 8 核并行 `slot_state` 读写（186 MiB 保存 16–18 ms）、38K 长上下文前缀缓存命中（TTFT ~459 ms）与 `NP > 1` 统一分页 KV（`-c 262144 -kvu`）多用户 LCP/RAM 前缀缓存。
- 2026-12-18：同步上游 `llama.cpp` `axera-dev`（`72f5454bd`）与 `ax-dsl-kernels` `main`（`86f69c3`），并为 `qwen38_27b` 移植动态统一 KV 页表与专用 scratch 页隔离。
- 2026-12-17：新增 DFlash2 多并发投机解码支持（`DFLASH=1`）与 `Qwen3.8-27B-DFlash2-Q8_0.gguf`。
- 2026-12-16：新增 2–8 路多并发支持（`NP=2..8`）。
- 2026-11-11：服务端默认使用包内 `chat_template.jinja`，`presence_penalty` 默认为 0。
- 2026-11-09：统一 ARM64 静态二进制，贪心场景显式 `presence_penalty: 0`。
