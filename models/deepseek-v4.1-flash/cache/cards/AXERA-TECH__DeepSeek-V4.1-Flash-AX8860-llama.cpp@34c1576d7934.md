---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash
  - nvidia/DeepSeek-V4.1-Flash-NVFP4
library_name: llama.cpp
pipeline_tag: text-generation
language:
  - zh
  - en
tags:
  - axera
  - ax8860
  - llama.cpp
  - deepseek-v4.1-flash
  - moe
  - nvfp4
  - speculative-decoding
  - dspark
  - axshmem
  - neulink
---

# DeepSeek-V4.1-Flash on 4×AX8860 (`llama.cpp` + `ggml-axera`)

[English README](./README_EN.md)

在 4×AX8860P（PCIe 多卡 NPU + AXCL 3.4.0 + 4 进程 AXSHMEM 图内 NeuLink C2C 环网，0 `libaxccl`）上使用纯静态 C++ `llama.cpp`（`ggml-axera`）运行 DeepSeek-V4.1-Flash（官方 ModelOpt NVFP4）：

- **Superchunk Mega-Prefill**：采用 `T=16384 HYB(256+128)` → `8192` → `4096` → `2048` → `tail` 贪心切波，结合原生 `ax.dsl.nonzero`、384 MiB 1-Hop AXSHMEM、`2×10 MiB` 分块 Ring Reduce-Scatter 与 `ExecuteAsyncV2`。`T=16384 HYB(256+128)` 在运行期依据路由计数动态分桶：单专家命中 ≥129 token 走 `256-lane` 计算密集桶（权重复用 ×2），余量 1..128 token 复用同片 `SHARED_OCM` 走 `128-lane` 低 padding 桶。20L CED-L20 在 64K 达 7,816.5 tok/s、128K 达 7,681.7 tok/s（16.55 s Prompt / 16.96 s TTFT，较 `T=4096` 提速 18.1%）；Full-40L 在 64K 达 3,399.0 tok/s、128K 达 3,315.9 tok/s（38.33 s Prompt / 38.74 s TTFT，提速 17.3%，省 6.71 s），冷热 40/40（100%）大海捞针精确召回。
- **单路破百与多并发 Mega-Verify**：单路 `B=1` 3L DSpark MTP（Verify-8）在短结构化与 48K 上下文均突破 100 tok/s（Short Struct 100.97 tok/s / 峰 105.4，48K 100.09 tok/s，148K 87.06 tok/s）；`B=4` 多用户并发（Verify-4）有效聚合 Decode 达 163.28 tok/s（严格服务端时间戳窗口口径），高并发扩展至 `B=8` 241.9 tok/s、`B=16` 316.1 tok/s（峰 317.0 tok/s）。
- **低功耗高能效与零显存泄漏**：50 Hz 硬件芯片级功耗实测（25,745 采样点）：Idle 46.2 W（11.6 W/芯），`B=1` Decode 96.0–96.5 W，`B=4` Verify-4 98.2–104.1 W（1.66 tok/s/W），20L 128K Prefill 147.8 W（44.3 tok/s/W）；已清理历史废弃 1L MTP 与重复镜像核，退出 ΔCMM = 0 MiB（4 芯归零）、0 残留进程。
- **内置 Web Chat UI**：支持 LaTeX 数学公式渲染、多语言代码高亮、多格式文档解析与 64K–256K 上下文档位切换。

## 上游模型权重

本仓库仅托管轻量运行资产（便携 AVX2 静态裁剪二进制、零张量 GGUF Tokenizer 外壳、Strict-AOT `.axmodel` 核包、Web UI 与启动脚本），不重复托管 476 GB 官方权重：

- 官方 ModelOpt NVFP4 权重（直接加载，推荐）：[nvidia/DeepSeek-V4.1-Flash-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4)（MIT）
- 官方基础模型：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)（MIT）

## 实测性能

测试规格：4×AX8860P，LPDDR5X 7496 Mbps，480 GiB CMM，AXCL 3.4.0，0 自定义 `.so`，0 `libaxccl`，全部指标由原始服务端日志逐行核验。

### 1. Superchunk Prefill 吞吐与大海捞针召回（4K → 128K，40/40 Recall）

#### 20L CED-L20（`CED=1, ExecV2=1, -c 262144`）

| 档位（实测 Prompt Tokens） | T=4096 (tok/s) | T=8192 (tok/s) | T=16384 HYB (tok/s) | T=16384 Prompt / TTFT | Warm TTFT | 较 T=4096 |
|---|---:|---:|---:|---:|---:|---:|
| 4K (4,029) [1] | 5,345.0 | 5,326.1 | 5,053.2 [1] | 0.80 s / 0.81 s | 175.4 ms | -5.5% [1] |
| 16K (16,243) [1] | 6,616.7 | 6,851.4 | 6,523.7 [1] | 2.49 s / 2.54 s | 206.7 ms | -1.4% [1] |
| 30K (30,753) | 6,562.6 | 6,965.9 | **7,338.8** | 4.19 s / 4.30 s | 247.7 ms | +11.8% |
| 64K (65,070) | 6,719.0 | 7,225.6 | **7,816.5** | 8.32 s / 8.53 s | 325.5 ms | +16.3% |
| 128K (127,110) | 6,505.7 | 7,035.9 | **7,681.7** | 16.55 s / 16.96 s | 329.5 ms | +18.1% (-3.03 s) |
| 边际 64K→128K (62,040 tok) | 6,296.2 | 6,847.3 | **7,545.1** | — | — | +19.8% |

#### Full-40L 全层 Prefill（`CED=0, ExecV2=1, -c 131072`）

| 档位（实测 Prompt Tokens） | T=4096 (tok/s) | T=8192 (tok/s) | T=16384 HYB (tok/s) | T=16384 Prompt / TTFT | Warm TTFT | 较 T=4096 |
|---|---:|---:|---:|---:|---:|---:|
| 4K (4,029) [1] | 2,543.0 | 2,546.0 | 2,551.3 | 1.58 s / 1.60 s | 166.2 ms | +0.3% |
| 16K (16,243) [1] | 3,001.6 | 3,120.5 | 3,113.2 | 5.22 s / 5.27 s | 206.7 ms | +3.7% |
| 30K (30,753) | 3,026.4 | 3,232.2 | **3,382.4** | 9.09 s / 9.20 s | 240.9 ms | +11.8% |
| 64K (65,070) | 2,948.0 | 3,170.6 | **3,399.0** | 19.14 s / 19.35 s | 332.8 ms | +15.3% |
| 128K (127,110) | 2,827.3 | 3,054.2 | **3,315.9** | 38.33 s / 38.74 s | 490.2 ms | +17.3% (-6.71 s) |
| 边际 64K→128K (62,040 tok) | 2,711.0 | 2,940.9 | **3,233.0** | — | — | +19.3% |

> [1] 4K（4,029）与 16K（16,243）均小于 16384，不触发 `T=16384` 波（沿用 4096/8192 波）；20L 首轮冷启存在约 40–119 ms 首次缺页抖动，40L 下 4K/16K 与 `T=8192` 持平（+0.2% / -0.2%）。加载态 CMM 为 `[88441, 88374, 88378, 88391] MiB`（较 `T=4096` 增加 5.19 GiB/芯，剩余余量超过 33.6 GiB/芯）；退出后 ΔCMM = `[0, 0, 0, 0] MiB`。
>
> 口径说明：DeepSeek-V4.1-Flash 后 20 层（L20..L39）架构共享 L20 KV Cache；默认 `CED=1` 走官方 20L CED-L20 路径，设 `CED=0` 即可切换为 Full-40L 全层 Prefill。

### 2. 单路 Decode（`B=1`，`(n_pred - 1) / eval_s`，Short → 148K）

| 场景（Prompt Tokens） | 实测生成长度（V4 / V8） | V4 Decode (tok/s) | V4 E2E (tok/s) | V8 Decode (tok/s) | V8 E2E (tok/s) |
|---|---|---:|---:|---:|---:|
| Short Struct (88) | 256 / 256 | **84.84** | 70.30 | **100.97** (峰 105.4) | 75.38 |
| Short Gen (32) | 256 / 256 | **70.59** | 66.23 | **69.75** (峰 70.1) | 65.52 |
| 6K (6,001) | 248,256 / 256,159 | **80.06** | 61.40 | **92.75** (峰 101.7) | 63.29 |
| 48K (47,915) | 256,198 / 211,256 | **77.99** | 23.02 | **100.09** (峰 102.2) | 24.99 |
| 148K (148,489) | 210 / 256 | **79.62** | 8.03 | **87.06** | 9.67 |

### 3. 多用户并发 Decode（`B=4..16`，严格服务端时间戳窗口，全量 `4×256 = 1,024 tok`）

统计口径：`sum(n_pred - 1) / [max(t_end) - min(t_launch + prompt_ms)]`

| 场景（Context） | 验证模式 | Prompt 耗时 | 有效聚合 Decode (tok/s) | 单用户 (tok/s/u) | 续写 E2E Wall | 预热参考 |
|---|---|---:|---:|---:|---:|---|
| Short Struct (90) | Verify-4 | 2.54 s | **163.28** (峰 165.3) | 40.82 | 116.53 | — |
| Short Struct (90) | Verify-8 | 2.14 s | **149.03** (峰 162.7) | 37.25 | 115.25 | — |
| Short Gen (44) | Verify-4 | 1.24 s | **104.27** (峰 109.5) | 26.07 | 92.81 | — |
| Short Gen (44) | Verify-8 | 1.25 s | **76.39** (峰 76.8) | 19.09 | 70.09 | — |
| 4K 多轮 KV 命中 (4,327) | Verify-4 | 0.98 s | **99.02** (峰 102.2) | 24.75 | 90.08 | 3.62 s (5,012/s) |
| 4K 多轮 KV 命中 (4,327) | Verify-8 | 0.93 s | **61.69** (峰 73.5) | 15.42 | 58.75 | 3.62 s (5,023/s) |
| 32K 多轮 KV 命中 (33,727) | Verify-4 | 0.65 s | **83.86** | 20.97 | 79.88 | 17.32 s (7,009/s) |
| 32K 多轮 KV 命中 (33,727) | Verify-8 | 1.23 s | **73.91** | 18.48 | 67.55 | 17.25 s (7,028/s) |

高并发扩展（Short Struct，Verify-4）：`B=4` 158.0 tok/s → `B=8` 241.9 tok/s → `B=16` 316.1 tok/s（峰 317.0 tok/s），退出 ΔCMM = `[0, 0, 0, 0] MiB`。

### 4. 50 Hz 芯片功耗与能效（4 芯 INA 硬件遥测，25,745 采样点）

| 负载工况 | 4 芯总均值功耗（单芯均值） | 20 ms 瞬时峰值 | 实测能效 |
|---|---:|---:|---:|
| Idle 静态空闲 | 46.2 W (11.6 W/芯) | — | — |
| B=1 Decode (V4 / V8) | 96.0–96.5 W (24.0 W/芯) | — | 1.05 tok/s/W (V8 Struct) |
| B=4 V4 并发 Decode | 98.2–104.1 W (24.5–26.0 W/芯) | — | 1.66 tok/s/W (Short Struct) |
| 20L 128K Prefill (T=4096) | 147.8 W (37.0 W/芯) | 203.4 W | 44.3 tok/s/W |
| 40L 128K Prefill (T=4096) | 142.6 W (35.7 W/芯) | 212.9 W | 19.8 tok/s/W |

## 目录结构

```text
DeepSeek-V4.1-Flash-AX8860-llama.cpp/
├── dsv41_shell_256k_v41.gguf                         # 零张量 GGUF Tokenizer 外壳（4K~256K 通用）
├── deepseek-ai-DeepSeek-V4.1-Flash.jinja             # 官方 Chat 模板
├── WEIGHTS.md5 / SHA256SUMS                          # 完整校验清单
├── BIN_COMMIT / KERNELS_COMMIT                       # 对应源码提交 (4ed21ce82 / a7cab24)
├── LICENSE / NOTICE / README.md / README_EN.md
├── run.sh / bench.sh / web_ui/index.html
├── bin/ (llama-server, llama-cli)                    # 便携静态 x86-64 (AVX2/FMA/F16C, 0 AVX-512) 二进制，0 自定义 .so
├── kernels/                                          # 精简基础 Strict-AOT 核包（331.6 MiB，244 活跃条目，已清废弃旧核）
│   ├── manifest.json
│   └── kernels.md5
└── mega_kernels/                                     # Native NVFP4 Superchunk Mega-Prefill & Mega-Verify 核包（553.4 MiB，272 条目 / 544 实文件）
    ├── manifest.json
    ├── kernels.md5
    ├── prefill/                                      # T=2048/4096/8192/16384 HYB(256+128) MoE v2 (native nonzero) + L20 publish_kv_t1024 + SP4 Attn
    ├── verify/                                       # Multi-Batch Verify-4 (B=2..16)
    └── verify_v8/                                    # Multi-Batch Verify-8 (B=2..16)
```

## 快速开始

```sh
hf download UOPiceman/Deepseek-V4.1-flash-AX8860-llama.cpp --local-dir DeepSeek-V4.1-Flash-AX8860-llama.cpp
cd DeepSeek-V4.1-Flash-AX8860-llama.cpp
hf download nvidia/DeepSeek-V4.1-Flash-NVFP4 --local-dir ./DeepSeek-V4.1-Flash-NVFP4

# 1) 启动 256K 默认服务 + Web UI（默认开启 T=16384 HYB Superchunk Mega-Prefill + ExecuteAsyncV2 + 3L DSpark Verify-8）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 sh run.sh -s 8000

# 2) 启动 Full-40L 全层 Prefill 服务（128K，同样启用 T=16384 HYB）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 CED=0 CONTEXT=128k sh run.sh -s 8000

# 3) 按需降档至 T=8192 或 T=4096（更低 CMM 占用）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 SUPERCHUNK=4096 sh run.sh -s 8000

# 4) 启动 4 路 / 16 路多并发 Mega-Verify 服务（自动启用 Verify-4 多批宏核）
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 NP=4 sh run.sh -s 8000
CHECKPOINT=./DeepSeek-V4.1-Flash-NVFP4 NP=16 sh run.sh -s 8000

# 5) 运行多并发基准测试
sh bench.sh http://127.0.0.1:8000 128
```

## 校验与源码

```sh
sha256sum -c SHA256SUMS && md5sum -c WEIGHTS.md5 && (cd kernels && md5sum -c kernels.md5) && (cd mega_kernels && md5sum -c kernels.md5)
```

- `llama.cpp`：[UOPiceman/llama.cpp (`feat/dsv41-mega-nvfp4-t16384`)](https://github.com/UOPiceman/llama.cpp/tree/feat/dsv41-mega-nvfp4-t16384)（`4ed21ce82`；上游 [ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp)）
- `ax-dsl-kernels`：[UOPiceman/ax-dsl-kernels-fork (`feat/dsv41-mega-nvfp4-t16384`)](https://github.com/UOPiceman/ax-dsl-kernels-fork/tree/feat/dsv41-mega-nvfp4-t16384)（`a7cab24`；上游 [ZHEQIUSHUI/ax-dsl-kernels](https://github.com/ZHEQIUSHUI/ax-dsl-kernels)）
- 许可证：MIT License（`LICENSE`、`NOTICE`）
