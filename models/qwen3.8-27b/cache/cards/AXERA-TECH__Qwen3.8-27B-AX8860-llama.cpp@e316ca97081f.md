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

在爱芯 AX8860 的 NPU 上用 llama.cpp 运行 Qwen3.8-27B（MXFP4 GGUF）：文本 + 图像输入，最长 256k 上下文，**默认开启 DFlash2 块扩散投机解码**（支持单路及 2–8 路多并发纯文本与多模态），统一分页 KV（`-kvu`）与多用户 LCP/RAM 前缀缓存，OpenAI 兼容服务。
Qwen3.8-27B (MXFP4 GGUF) on the Axera AX8860 NPU with llama.cpp: text + image input, up to 256k context, **DFlash2 block-diffusion speculative decoding ON by default** (single-lane & 2–8-way concurrent text/multimodal), unified paged KV (`-kvu`) with multi-user LCP/RAM prefix caching, OpenAI-compatible server.

## 性能 / Performance

测试平台：AX8860（4 核 NPU，48 GiB CMM，LPDDR5X 7500 MT/s，SDK `V0.11.0_20261211160211`）/ Hardware: AX8860 (4-core NPU, 48 GiB CMM, LPDDR5X-7500, SDK `V0.11.0_20261211160211`).

| 指标 / Metric | 实测性能 / Measured |
|---|---|
| 单路普通解码 / plain decode (`DFLASH=0`) | **14.0–14.1 tokens/s** |
| **单路 DFlash2 投机解码（默认）/ DFlash2 (`NP=1`, default)** | 6 类贪心均值 **44.75 tokens/s**（8 场景均值 **40.47 tokens/s**；代码 **55.49** / 翻译 **57.86** / 数学 **55.33** / Fibonacci 代码 **75.34** / 麦克劳林推导 **91.72 tokens/s**，最高 **6.5x**） |
| **DFlash2 多并发 / DFlash2 multi-concurrency (`NP=2..8`)** | 代码（Fibonacci 128t）：`N=2` 聚合 **122.26**（E2E **103.98**）/ `N=4` 聚合 **210.64**（单路 **52.25**，E2E **172.29**）/ `N=8` 聚合 **254.93 tokens/s**（单路 **35.81**，E2E **213.72 tokens/s**）；`scenes` 8 路代码+数学聚合 **237.07 tokens/s**，8 路异构混合聚合 **78.60 tokens/s** |
| **普通多并发 / plain multi-concurrency (`NP=8, DFLASH=0`)** | `N=1` **14.03** / `N=2` **27.35** / `N=4` **49.84** / `N=8` 聚合 **84.44 tokens/s**（单步 95.5 ms） |
| **多模态并发（DFlash2 `NP=4`）/ Multimodal concurrent** | `2IMG+2TXT` E2E **57.60 tokens/s**；`4IMG` 并发 4 图 E2E **48.66 tokens/s** |
| 长上下文 prefill / long prompt prefill | 12k–16k prompt **1263 tokens/s**（4k prompt **1201 tokens/s**）；Prompt Cache 186 MiB 保存 **16–18 ms** |
| 上下文 / context | 最长 / up to **262144**（`NP=8 -c 262144 -kvu` 峰值 CMM **27.9 GiB / 48 GiB**） |

按内容对比（同条件 `-np 1`，`scenes/` 8 场景 + `maclaurin`，最多生成 256 token，未注明为贪心解码）/ By content (matched `-np 1`, 8 `scenes/` workloads + `maclaurin`, up to 256 tokens, greedy unless noted):

| 内容 / content | 普通 / plain | 旧版 DFlash2 | **新版 DFlash2（无损）** | **较普通解码加速 / speed-up** |
|---|---:|---:|---:|---:|
| 代码 / code (`1_code`) | 14.0 | 41.28 | **55.49** | **3.96x** |
| 中译英 / translation (`2_translate`) | 14.0 | 42.57 | **57.86** | **4.13x** |
| Markdown 表格 / table (`3_table`) | 14.0 | 34.87 | **47.22** | **3.37x** |
| 数学解题 / maths (`4_math`) | 14.0 | 40.10 | **55.33** | **3.95x** |
| 中文短文 / Chinese essay (`5_zh_essay`) | 14.0 | 13.84 | **19.78** | **1.41x** |
| 英文故事 / English story (`6_en_story`) | 14.0 | 22.17 | **32.84** | **2.35x** |
| 代码，推荐采样 / code, sampled (`7_code_rec`) | 14.0 | 27.27 | **39.14** | **2.80x** |
| 中文短文，推荐采样 / essay, sampled (`8_zh_essay_rec`) | 14.0 | 12.15 | **16.08** | **1.15x** |
| **6 类贪心均值 / greedy6_avg** | 14.0 | 32.47 | **44.75** | **3.20x** |
| **8 场景均值 / scenes8_avg** | 14.0 | 29.28 | **40.47** | **2.89x** |
| 麦克劳林推导 / Maclaurin (`maclaurin`) | 14.0 | 68.55 | **91.72** | **6.55x** |

DFlash2 多并发实测（默认开启 DFlash2，`block_size=8`，`--spec-draft-n-max 7`，贪心解码，`-np 8 -c 262144 -kvu`）/ DFlash2 multi-concurrency (default DFlash2, `block_size=8`, `--spec-draft-n-max 7`, greedy, `-np 8 -c 262144 -kvu`):

| 并发 / 场景 / workload | 单用户 / per-user | 聚合 / aggregate | 端到端 / E2E | 核路径 / kernel path |
|---|---:|---:|---:|---|
| `N = 1` 代码 / code (Fibonacci, 128 tok) | **74.76** | **75.34** | **62.85** | `verify_1x8_dyn` (64.7 ms) + `draft_b8_opt` (8.0 ms) + `lm_head.argmax` (3.4 ms) |
| `N = 2` 代码 / code (Fibonacci, 128 tok/路) | **60.66** | **122.26** | **103.98** | `verify_2x8_dyn` (71.6 ms) + `lm_head.verify16.argmax` |
| `N = 4` 代码 / code (Fibonacci, 128 tok/路) | **52.25** | **210.64** | **172.29** | `verify_4x8_dyn` (87.3 ms) + `draft_4x8_opt` (8.8 ms) + `lm_head.verify32.argmax` |
| `N = 8` 代码 / code (Fibonacci, 128 tok/路) | **35.81** | **254.93** | **213.72** | 单发 `verify_8x8_dyn` (125.1 ms) + `draft_8x8_opt` (11.2 ms) + `lm_head.verify64.argmax` |
| `N = 4` 代码+数学 / `np4_code` (256 tok/路) | **51.24** | **161.81** | **149.46** | `verify_4x8_dyn` |
| `N = 8` 代码+数学 / `np8_code` (256 tok/路) | **37.82** | **237.07** | **214.73** | `verify_8x8_dyn` |
| `N = 8` 8 场景异构 / `np8_mixed` (256 tok/路) | **17.66** | **78.60** | **77.48** | `verify_8x8_dyn`（较普通多并发 `63.56` 快 +23.7%） |
| `N = 4` 图文混合 / `2IMG + 2TXT` (128 tok/路) | — | — | **57.60** | 重建 `vit3072` + `verify_4x8_dyn`，识别准确，0 错误 |
| `N = 4` 并发 4 图 / `4IMG` (128 tok/路) | — | — | **48.66** | 重建 `vit3072` + `verify_4x8_dyn`，识别准确，0 错误 |

普通多并发实测（`NP=8 DFLASH=0`，单发 64 层 `batch_decode_b8_dyn`，贪心解码，128 token/路）/ Plain multi-concurrency (`NP=8 DFLASH=0`, 64-layer `batch_decode_b8_dyn`, greedy, 128 tokens/lane):

| 并发 / concurrency | 单用户 / per-user | 聚合 / aggregate | 单步耗时 / step |
|---|---:|---:|---:|
| `N = 1` | **13.92** | **14.03** | 71.8 ms |
| `N = 2` | **13.57** | **27.35** | 73.7 ms |
| `N = 4` | **12.36** | **49.84** | 80.9 ms |
| `N = 8` | **10.47** | **84.44** | 95.5 ms |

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

需要 AX8860，SDK V0.5.1 或更新；HF 下载的文件没有执行权限，用 `sh` 调用即可 / needs an AX8860 with SDK V0.5.1+; call the scripts with `sh`.

## 文件 / Files

| 文件 / File | 说明 / Description |
|---|---|
| `qwen3.8-27b-mxfp4.gguf` | 主模型权重 / target weights，14.8 GB，md5 `32f5a603d4f75edb16ccf7ff3a35bdd6` |
| `mmproj-qwen3.8-27b-bf16.gguf` | 视觉编码器 / vision encoder，931 MB，md5 `d2b989d06a0eb9109bab182ec2ff03f2` |
| `Qwen3.8-27B-DFlash2-Q8_0.gguf` | 投机解码草稿权重（Q8_0 GGUF，Apache-2.0）/ DFlash2 draft weights (Q8_0 GGUF, Apache-2.0)，1.92 GiB，md5 `128d85f1eef5bb08e281cb760e68f7c6` |
| `bin/` | llama.cpp 板端程序（静态链接，`llama-server/cli/completion/mtmd-cli/bench/perplexity`） |
| `kernels/` | 34 个 NPU kernel + `manifest.json`（全部通过 `bec3862d8` barrier 静态审计，0 未加 barrier 的 while_exit/switch） |
| `run.sh`，`chat_template.jinja`，`model.json` | 运行脚本、对话模板与 `axmm` 模型配置 |
| `bench.sh`，`scenes/` | 性能复现脚本与 8 个测试场景 |

## 说明 / Notes

- **DFlash2 默认开启（已移除旧版 MTP）**：当目录存在 `Qwen3.8-27B-DFlash2-Q8_0.gguf` 时，`run.sh -s` 默认开启 DFlash2（支持 `NP=1..8` 纯文本与多模态），所有场景（含低接受率中文短文与 8 路异构并发）均超越普通解码；如需关闭可设 `DFLASH=0`。贪心请求请显式带 `presence_penalty: 0`。
- **多用户统一分页 KV 与 LCP 前缀缓存**：`NP > 1` 默认 `-c 262144 -kvu`（`NP=8` 峰值仅占 27.9 GiB / 48 GiB CMM），支持多用户共享系统提示词 LCP 路由与 RAM/SSD 前缀缓存命中（8 核并行 `slot_state` 保存 186 MiB 仅 ~17 ms）。
- 服务端默认关闭思考（`--reasoning off`）、`presence_penalty` 默认为 0（适配 Agent/工具调用，不抑制复述文件名/代码；`PRESENCE_PENALTY=1.5` 可恢复模型卡设置）。

## 正确性与稳定性 / Correctness & Stability

- **Gate 0（全包静态 Barrier 审计）**：`34/34 PASS, 0 FAIL`（`high_risk_while_switch=0`，所有新增优化核 `swap_bytes=0`），彻底根治长程任务中 4 核 `WHILE` 退出缺 `DispatcherBarrier` 引起的 `0x8006008b` NPU 超时风险。
- **Gate 1（精度与功能）**：
  - 贪心 `"The capital of France is" → "Paris"`、Maclaurin `1/120`、VLM `bus.jpg`（单路、`2IMG+2TXT`、`4IMG`）、4K/16K 大海捞针（普通与 DFlash2 双路径均精准召回）；
  - `NP=8 -c 262144 -kvu --cache-ram 2048`（64-bit `kv_all > 4 GiB`）：8 路异构并发零串扰、4 路共享前缀缓存 100% 命中（`cache_n=2032`）。
- **Gate 3（稳定性长烤）**：单路 Growing-Context Agent 16 轮长烤（16/16 PASS，均速 56.89 t/s）与 8 路并发 48 轮 Agent 工具调用长烤（48/48 PASS），`0` `CANCELED`、`0` `dmesg` 错误、退出后 CMM 完整回落（0 泄漏）。

## 源码 / Sources

- llama.cpp：[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) `opt/qwen38-27b-dflash2-multiuser` @ `58d50b690`
- kernel 源码 / kernel sources：[ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels) `opt/qwen38-27b-dflash2-multiuser` @ `9337778`（`models/qwen38_27b`）

## 许可协议 / License

主模型、视觉编码器与 DFlash2 草稿模型权重均遵循 **Apache-2.0** 许可协议（源自 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)）/ Target model, vision encoder, and DFlash2 draft weights are released under the **Apache-2.0** license.

## 更新 / Changelog

- **2026-12-25**：
  - **全包 34/34 NPU 核通过 `bec3862d8` Barrier 静态审计（0 FAIL）**：全部重建 28 个受影响/新增 kernel（含 `vit3072`、`group16`、`prefill{64,80,128,256}`、`mixed.step*`、`gdn.apply`、`ctx_prefill` 及全部 DFlash2/multi-batch 核），移除旧版 MTP 核。
  - **纯无损单用户与多用户 DFlash2 大幅提速**（`llama.cpp` @ `58d50b690`，`ax-dsl-kernels` @ `9337778`）：
    - 新增单发 64 层无分支动态 `verify_{1,2,4,8}x8_dyn`（片上融合 `dflash_fc`）与 `batch_decode_b8_dyn`（`verify_1x8 = 64.7 ms` 达 ~97% MBU，`verify_8x8 = 125.1 ms` 取代原 2×`verify_4x8_1blk`）；
    - 新增片上融合 `sel_hidden` + 仅草稿行 LM Head 的 `dflash2_draft_{b8,4x8,8x8,8x4}_opt` 与 `lm_head.verify{8,16,32,64}.argmax`（支持按行 greedy 位掩码）；
    - 新增 8 核并行 `slot_state` 读写（186 MiB 保存 61.8 ms → 17 ms）与短 prompt `ckpt_tail_one_min=256` 优化（TTFT 回归归零）；
    - 实测提升：`NP=1` `greedy6_avg` **32.47 → 44.75 t/s（+37.8%）**、`maclaurin` **91.72 t/s**；`NP=4` 代码 **106.24 → 161.81 t/s（+52.3%）**（Fibonacci 128t **210.64 t/s**）；`NP=8` 代码 **125.23 → 237.07 t/s（+89.3%）**（Fibonacci 128t **254.93 t/s**）、8 路异构 **43.08 → 78.60 t/s（+82.5%）**；多模态 `4IMG` **+93.1%**；`Plain NP=8` **70.9 → 84.44 t/s**。
  - 更新 `run.sh` 与 `model.json`：默认开启 DFlash2，`NP > 1` 默认 `-c 262144 -kvu` 并启用多用户 LCP/RAM 前缀缓存；通过 Gate 0–3 全量验证（含 16K Needle、256K 8 路隔离与单/多路长烤 0 错误 0 CMM 泄漏）。
- 2026-12-18：同步上游 `llama.cpp` `axera-dev`（`72f5454bd`）与 `ax-dsl-kernels` `main`（`86f69c3`），并为 `qwen38_27b` 移植动态统一 KV 页表与专用 scratch 页隔离。
- 2026-12-17：新增 DFlash2 多并发投机解码支持（`DFLASH=1`）与 `Qwen3.8-27B-DFlash2-Q8_0.gguf`。
- 2026-12-16：新增 2–8 路多并发支持（`NP=2..8`）。
- 2026-11-11：服务端默认使用包内 `chat_template.jinja`，`presence_penalty` 默认为 0。
- 2026-11-09：统一板端 bin，贪心场景显式 `presence_penalty: 0`。
