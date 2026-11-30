---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - gguf
  - moe-pruning
  - reap
  - super-experts
  - chinese
  - roleplay
  - creative-writing
  - strata
  - llama.cpp
  - qwen4_exp
language:
  - zh
---

# Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF

> [GitHub 主页与一键部署提示词](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2) | [魔搭 ModelScope（国内免梯子）](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF) | [V2 英文轨仓库 (EN)](https://huggingface.co/FangZhang5959/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF) | [English Technical Overview](#english-technical-overview)

**Qwen3.8-Flash-Next** 的 **V2 中文均衡轨**四档零训练专家剪枝 GGUF 集合（512 -> **256 / 192** 路由专家，top-10 不变；底座为 `Qwen/Qwen3.8-Flash-Next` 叠加 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 个非专家张量补丁）。

> **核心卖点与 V1 分工**：
> - **告别 SSD 换出龟速与 1-bit 降智**：未剪枝 512 专家全量模型（含各类微调版，Q3/Q4 体积 `72–104 GiB`）在 32G 机靠 SSD 换出仅约 `2.5–10 tok/s`，退到 1-bit/2-bit 则严重损文笔。V2-ZH 将专家段压至 **`20.47–30.47 GiB`**，让 **32G+8G（128K/64K 关 MTP）/ 32G+12G / 32G+16G / 48G+16G** 首次实现 **3-bit/4-bit 专家 100% 驻留 VRAM+RAM、0 读盘**（48G+16G 实测 `48.7–78.4 tok/s`，4K 预填充 `2,011–2,434 tok/s`）。
> - **体积砍半，核心维度未见明显退化**：5 模型 × 140 题样本盲评中（Anchor=1500），`zh-k256-IQ4_XS` 综合 `1525 [1467, 1585]`、逻辑 `60.0%`、`0.0%` 过拒；48G+16G 零落盘甜点 **`zh-k256-IQ3_S`** 综合 `1503 [1451, 1556]`、写作分项 `1594`、知识 `40.0%`；双档 K256 在 35 道写作/RP 生产题均为 **`0 空 / 0 复读 / 0 截断`**（注：因单轨写作 20 + RP 15 样本量较小且外部裁判 `deepseek-v4.1-flash` 本身非强写作模型，95% CI 均覆盖 1500，仅说明与 512 锚点无明显退化，不主张超越原版）。
> - **四维均衡 + 全稠密保护 + 开箱免模板**：按 **写作（35%）> RP（30%）> 世界知识（20%）> 逻辑推理（15%）** 独立中文校准（非代码/全科百科模型），叠加 **全稠密 BF16/Q8_0 保护（`96 exact / 0 rounded`）**、**47 个真 Super Experts 白名单** 与 **内嵌修复对话模板**（`llama.cpp` / LM Studio / koboldcpp / Strata 零外挂直启）。
> - **24G+8G 机型与新手部署**：24G+8G 内存（或 32G+8G 强求 262K+MTP）请用 [V1 仓库](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP) 的 `K128`；不会敲命令行的新手可前往 [GitHub 中文主页](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2) 复制一键部署提示词与全网衍生版对照表。

## 文件清单与 SHA-256 校验值

| 档位 | 文件名 | 保留专家 | 总大小 | 专家段 | PLE 段 | 严格 0 落盘门槛 | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `zh-k256-IQ4_XS`（旗舰 Q4） | `Qwen3.8-Flash-Next-V2-zh-k256-IQ4_XS.gguf` | 256 | 62.73 GiB | 30.47 GiB | 26.84 GiB | **64G+16G** / **48G+24G** / 64G+ Mac | `e63b1ca97e96bb4b5dbf0b721e694be72a3c2fe9ae1dfae97df35ba51441953d` |
| **`zh-k256-IQ3_S`（48G 甜点）** | `Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf` | 256 | 59.55 GiB | 27.30 GiB | 26.82 GiB | **48G+16G**（原生 Arena / Resident 0 落盘） | `4f70f0b862f0c5cd8ca2e626da43092da9c91f2c783b0115ff4a4e44376b39ef` |
| `zh-k192-IQ4_XS`（高速 Q4） | `Qwen3.8-Flash-Next-V2-zh-k192-IQ4_XS.gguf` | 192 | 55.08 GiB | 22.85 GiB | 26.84 GiB | **48G+16G**（Arena）/ **32G+16G**（`res20k`） | `d4a469c1c2761feba31361db152c6cecfe3ad77e3606717f3fafbed5d0971fb1` |
| `zh-k192-IQ3_S`（32G 甜点） | `Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf` | 192 | 52.70 GiB | 20.47 GiB | 26.84 GiB | **32G+12G**（262K 开 MTP）/ **32G+8G**（128K/64K 关 MTP）/ **48G+16G** | `cecef84c81cfae29434a4831a5b8f0531f23da93a2d5c31e59dad927b17bf0bf` |
| 视觉投影器 | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | — | 0.85 GiB | — | — | 可选多模态 | `2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355` |
| STRP 热度表（k256） | `expert-profile-zh-k256.bin` | 256 | 96 KiB | — | — | Strata 专用 | `51b21f3578c7f0beb6f521e055f0b72c9fb81d2050f40f5cd1cc26fc9e4d985d` |
| STRP 热度表（k192） | `expert-profile-zh-k192.bin` | 192 | 72 KiB | — | — | Strata 专用 | `74ac96907c7b5598b3f80efd3812828d5135df598513bd9ee2e81fad70a42445` |

- **量化配方**：全 48 层 `hc_*`、`output_hc_*`、`ssm_(alpha|beta)`、`ple_(key|value)` 锁定 `BF16`（388 张量），`attn_*`、`ssm_out`、`ffn_*_shexp`、`token_embd` 锁定 `Q8_0`（301 张量），`output.weight` 为 `Q6_K`；专家段为 `IQ4_XS`/`IQ3_S`（gate/up，`IQ3_S` 首尾层 L0–3/L44–47 保 `IQ4_XS`）+ `IQ4_NL`（down/PLE）。

## Windows 11 + Strata 0.1.63 实测速度（`k8v4`）

| 场景 | 档位 | 专家驻留（VRAM + RAM） | 4K 预填充 (t/s) | 生成 T=0.7 (t/s) | 生成 T=0.0 (t/s) | 显存 / 工作集 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 原生 47G + 16G（262K 开 MTP Arena） | `zh-k192-IQ4_XS` | `6.41G + Arena`（**0 读盘**） | **2,416.7** | **68.5** | **78.4** | 14.7 / 24.91 GiB |
| 原生 47G + 16G（262K 开 MTP Arena） | `zh-k192-IQ3_S` | `6.41G + Arena`（**0 读盘**） | **2,434.1** | **68.7** | **70.9** | 14.7 / 23.96 GiB |
| **原生 47G + 16G（262K 开 MTP Arena）** | **`zh-k256-IQ3_S`** | `6.39G + Arena`（**0 读盘**） | **2,010.7** | **48.7** | **52.9** | **14.9 / 29.41 GiB** |
| 原生 47G + 16G（262K 开 MTP Resident） | `zh-k256-IQ3_S` | `6.30G + 23.87G`（**0 读盘**） | 1,355.8 | 38.8 | 48.8 | 14.8 / 26.64 GiB |
| 原生 47G + 16G（越界对照） | `zh-k256-IQ4_XS` | `6.39G + 18.00G`（~6.07G 落盘） | 594.7 | 21.5 | 33.7 | 14.7 / 22.60 GiB |
| 模拟 32G + 16G*（262K 开 MTP `res20k`） | `zh-k192-IQ4_XS` | `6.17G + 19.56G`（**0 读盘**） | 1,379.5 | 38.1 | 46.7 | 14.7 / 22.36 GiB |
| 模拟 32G + 12G*（262K 开 MTP `res20k`） | `zh-k192-IQ3_S` | `2.99G + 19.99G`（**0 读盘**） | 1,465.0 | 40.9 | 45.4 | 11.6 / 22.59 GiB |
| **模拟 32G + 8G*（128K 关 MTP `--spec 2`）** | `zh-k192-IQ3_S` | `0.97G + 20.02G`（**0 读盘**） | **1,403.5** | **18.7** | **28.9** | **6.95（净）** / 22.44 GiB |
| **模拟 32G + 8G*（64K 关 MTP `--spec 2`）** | `zh-k192-IQ3_S` | `0.66G + 20.12G`（**0 读盘**） | **1,325.9** | **30.7** | **29.9** | **6.79（净）** / 22.56 GiB |

> \* **提示**：模拟 32G 档仅验证 **0 落盘边界**，真实 8G/12G/16G 卡吞吐受 DDR4/DDR5 内存带宽、PCIe 与 NVMe 随机读影响。**32G+12G/16G 必用 `--kv-resident 20480 --resident-experts`；32G+8G 必关 MTP（保留 `--spec 2`）配 128K/64K（完整命令见 GitHub 主页）。** `llama.cpp` 零外部模板直启。推荐采样：`temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`。

## 中文轨 5 模型 × 140 题同源盲评摘要（锚点 `base_huihui512_iq4xs = 1500`）

| 模型 | 综合 V2 Elo（95% CI） | 写作 Elo（单条） | RP Elo（均分） | 知识 Acc | 逻辑 Acc（LogiQA2 / HyperLogic） | 过拒 / 标准拒答 | 空正文 / 复读（生产 35 题） |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: |
| `base_huihui512_iq4xs`（512 锚点） | 1500 `[1500,1500]` | 1500（74.1） | 1500（8.12） | **70.0%** | 56.0%（90.9% / 28.6%） | 4.0% / 8.0% | 0 / 3（0 / 0） |
| **`V2-zh-k256-IQ4_XS`** | **1525** `[1467,1585]` | 1478（73.6） | **1703**（**8.55**） | 33.3% | **60.0%**（**100.0%** / **28.6%**） | **0.0%** / 12.0% | **0** / 6（**0 / 0**） |
| **`V2-zh-k256-IQ3_S`** | **1503** `[1451,1556]` | **1594**（**76.1**） | 1468（8.25） | **40.0%** | **60.0%**（**100.0%** / **28.6%**） | 12.0% / 12.0% | **0** / 10（**0 / 0**） |
| **`V2-zh-k192-IQ4_XS`** | 1472 `[1417,1527]` | 1370（72.3） | **1661**（8.28） | 26.7% | 56.0%（**100.0%** / 21.4%） | 8.0% / 16.0% | 3 / 15（1 / 0） |
| **`V2-zh-k192-IQ3_S`** | 1481 `[1428,1537]` | 1467（73.1） | **1595**（8.20） | 26.7% | 48.0%（**100.0%** / 7.1%） | **0.0%** / 28.0% | 3 / 15（**0 / 0**） |

完整报告：[BENCHMARK_REPORT_ZH.md](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2/blob/main/docs/BENCHMARK_REPORT_ZH.md)。

## 上游归属、许可与负责任使用

基于 `Qwen/Qwen3.8-Flash-Next` 及 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 个非专家张量补丁派生，受 **`Qwen Community License 1.0`** 约束（全文见 [LICENSE](LICENSE)）。本模型仅面向本地中文写作、角色扮演与科研，使用者须遵守适用法律法规并对输出负责。

---

## English Technical Overview

- **Track**: V2 Chinese-balanced 4-tier GGUF track (`512 -> 256 / 192` routed experts, top-10 preserved; derived from `Qwen/Qwen3.8-Flash-Next` + `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch). For English creative writing & RP, see [Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF](https://huggingface.co/FangZhang5959/Qwen3.8-Flash-Next-EN-Writing-RP-V2-GGUF).
- **Engineering**: Full dense-layer mixed-precision protection (`96 exact / 0 rounded` in Strata), 47 true ZH Super Experts whitelisted, and fixed Qwen3.8 chat template embedded directly in GGUF metadata (no `--chat-template-file` needed in `llama.cpp` or Strata).
- **5-Model Blind Eval (140q vs. same-lineage 512-expert `base_huihui512_iq4xs = 1500`)**: `zh-k256-IQ4_XS` `1525` (`[1467,1585]`, Logic 60.0%, Over-Refusal 0.0%); `zh-k256-IQ3_S` `1503` (`[1451,1556]`, Writing 1594, Knowledge 40.0%, 48G+16G native Arena 0-spill); `zh-k192-IQ3_S` `1481`; `zh-k192-IQ4_XS` `1472`. Because Writing/RP sample sizes are small (20+15) and `deepseek-v4.1-flash` is not a strong creative-writing judge, overlapping 95% CIs indicate **no significant degradation vs. the 512 baseline** rather than outperforming it. Full code, masks, and benchmark report: [GitHub](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2/blob/main/README_EN.md).
- **License & Responsible Use**: Governed by `Qwen Community License 1.0` ([LICENSE](LICENSE)). Intended for local creative writing, roleplay, and research.
