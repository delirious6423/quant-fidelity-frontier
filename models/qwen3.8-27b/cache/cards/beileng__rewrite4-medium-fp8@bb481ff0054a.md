---
language:
- zh
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
tags:
- rewrite4
- rewrite4-medium
- novel-rewrite
- chinese
- web-novel
- jev
- mtp
- fp8
- safetensors
- modelopt
- text-generation
---

> **✅ 2026-12 采样参数翻案更新（必看）**：此前误以为本版本“过拟合导致语病偏多”，经后续多代控制变量盲测已正式平反——**模型权重本身并未炼爆，真正的病根是早期 vLLM 开启 MTP 时不支持 `min_p` 而被迫使用的 `top_p + top_k` 核采样硬截断（以及任何 `>1.0` 的重复惩罚）**！现版 vLLM 与 `llama.cpp` 均已完美支持 `min_p`：**请务必彻底关闭 `top_p`（设为 `1.0`）、彻底关闭 `top_k`（设为 `-1` 或 `0`）、关闭 `repetition_penalty`（设为 `1.0`），单独使用 `temperature = 0.88 ~ 0.90` + `min_p = 0.06 ~ 0.08`**，语病即可大幅消除，大刀阔斧去八股与 NSFW 表现力依然极强！（注：因 `v15` 数据集早于 `v16+` 的人称锚点升级，在复杂多人快速切换场景偶有指代混淆；追求 3B 激活极速推理与最新现代日轻/人称锚点也可同步体验 [`rewrite4-flash` 早期检查点](https://huggingface.co/collections/beileng/rewrite4-flash-6b1d6649badee1f4161b53bb)。）

> **声明**：`rewrite` 致力于探索本地模型在写作任务上的实用性边界，模型仅用作研究需求，请不要使用它进行违法违纪的生成。

<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif; border: 1px solid #cbd5e1; border-radius: 16px; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.05), 0 4px 6px -2px rgba(0,0,0,0.05); overflow: hidden; background: #ffffff; margin-bottom: 30px;">

  <div style="background: linear-gradient(135deg, #7c3aed 0%, #4c1d95 100%); padding: 24px; color: white;">
    <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
      <h1 style="margin: 0; font-size: 26px; font-weight: 800; color: white; border: none;">🖊️ rewrite4-medium · FP8</h1>
      <span style="background: #10b981; color: white; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 20px; text-transform: uppercase; letter-spacing: 0.5px;">Rewrite4 · MTP Release</span>
    </div>
    <p style="margin: 8px 0 0 0; font-size: 14px; color: #ddd6fe; font-weight: 500;">面向中文网文的「JEV 打分驱动」第四代改写模型（基于 Qwen3.8-27B）：重点强化 NSFW 表达、前端格式保持与多语种一致性，并自带重训的 MTP 投机解码</p>
  </div>

  <div style="display: flex; gap: 8px; flex-wrap: wrap; padding: 12px 24px; background: #f8fafc; border-bottom: 1px solid #e2e8f0;">
    <span style="background: #fce7f3; color: #9d174d; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 20px; border: 1px solid #fbcfe8;">🔞 NSFW 特化能力</span>
    <span style="background: #dbeafe; color: #1e40af; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 20px; border: 1px solid #bfdbfe;">📐 前端格式保持</span>
    <span style="background: #d1fae5; color: #065f46; font-size: 11px; font-weight: 700; padding: 4px 10px; border-radius: 20px; border: 1px solid #a7f3d0;">🌐 语种保持</span>
  </div>
</div>

## 模型概要

`rewrite4-medium` 是面向中文小说/网文的**「去 AI 味改写」专用模型**（基于 `Qwen/Qwen3.8-27B`，并非从零创作或续写模型）。

它的典型工作流是接收一段大模型直出的劣化小说正文（逐句末尾附带 `jevnovel3 0.8B` 打出的 AI 八股概率 `【0.xxx】`，无打分器时也可填 `【NA】`），先像真人编辑一样输出**改写思维链**，逐段诊断八股套话、翻译腔、动作拆解与节奏问题，再在 `</think>` 之后输出**大方向与人设不变、语言自然有活人感的改写正文**。

相比上一代 `rewrite3`，本代核心升级在于 **NSFW 表达特化**、**前端状态栏/HTML 标签无损保持**与**多语种/方言保持**，并在 `v15` 数据集（已同步开源至 [beileng/rewrite-v15](https://huggingface.co/datasets/beileng/rewrite-v15)）上采用了按模块有效秩定制的分层 LoRA 与 On-policy KL 蒸馏 MTP 投机头。

## 推荐版本与家族规划

本仓库是 **FP8** 版本，权重 **30.4 GB（28.3 GiB）**。

- **主力部署推荐**：面向大多数本地玩家，**首推 `IQ4_XS`（GGUF）**，14.4 GB 体积、16G 显存就能稳跑，部署门槛低；如果显存充裕（32G / 48G 及以上），**推荐 `FP8`（W8A8）**，这也是线上服务的同款主力权重。
- 本代未再单独下线逐档跑全量量化 JEV 横评（文学观感本身很难靠单一指标量化，FP8 线上实测表现已足够稳定；NVFP4 v3 与 GGUF v2 均沿用 rewrite3 验证过的最新量化配方 + `v15` 四域校准集）。

### Rewrite4 家族规划

- **`rewrite4-medium`（本次发布）**：基于 `Qwen3.8-27B` 训练的 27B 稠密主力版。
- **`rewrite4-large`（未来规划）**：待 Qwen4 发布后基于 Qwen4 训练的版本——Qwen4 除 27B 主干外还包含 Engram 查找表，不止吃显存也吃内存，总参数量比当前基于 `Qwen3.8-27B` 的版本更大。
- **`rewrite4-small`（暂定规划）**：基于商汤科技 9B 稠密 Loop Transformer 模型训练，作为 8G / 12G 显存的轻量级本地部署方案。
- **`rewrite4-fast`（视情况推进）**：如果顺利，计划基于 `Qwen4 35B-A3B` 训练的高速 MoE 版本。

## 推荐采样参数与翻案实测（重要更新！）

> **🔥 核心翻案结论**：早期发版时受限于旧版 vLLM MTP 不支持 `min_p`，曾妥协推荐 `top_p=0.90 + top_k=20`，结果核采样在固定累积概率/排名处生硬一刀切，导致中文自然搭配词被误杀、频发半截语病。**现已实测确认：只要彻底关闭 `top_p`（`1.0`）、彻底关闭 `top_k`（`-1` 或 `0`）、关闭 `repetition_penalty`（`1.0`），改用按最高概率词自适应缩放截断的 `min_p`（`0.06 ~ 0.08`），`rewrite4-medium` 的语病立刻大幅消失，且保留了 27B 稠密模型极强的改写魄力！**

强烈建议按以下最新参数推理（新版 vLLM 与 `llama.cpp` 均已原生支持）：

```json
{
  "temperature": 0.90,
  "min_p": 0.08,
  "top_p": 1.0,
  "top_k": -1,
  "repetition_penalty": 1.0,
  "max_tokens": 10240
}
```
*(注：`min_p = 0.08` 稳健干净；若希望文笔更奔放，可在 `0.05 ~ 0.08`、`temperature = 0.88 ~ 0.92` 区间微调。)*

### 1. 最新 `min_p` 盲测复查（13 篇全流派高难样本）与历史避坑对照

- **最新 `min_p` 翻案实测（`T=0.90, min_p=0.08, top_p=1.0, top_k=-1, rp=1.0`）**：在 13 篇跨流派盲测集（原文平均 JEV `0.1692`，`≥0.20` 句 `173` 句，`≥0.35` 句 `92` 句）上，`rewrite4-medium` **13/13 零截断闭合**，平均 JEV 压至 **`0.1045`（-38.2%）**，残余 `≥0.20` 句压至 **`54` 句（-68.8%）**，与原文 4-gram 重合率低至 **`0.274`**，`<MagicStatus>` 前端状态栏 100% 保留，早期 `top_p/top_k` 下的怪异语病显著改善。
- **历史 `top_p/top_k` 与 `repetition_penalty` 踩坑记录（请勿再开启！）**：

| 采样组别 | 参数配置 | 截断率 | 平均 JEV ↓ | 核心现象复盘 |
|:--|:--|--:|--:|:--|
| ❌ 开启重复惩罚 | `t=0.90, p=0.95, rp=1.05` / `rp=1.02` | 0~1/12 | `0.0659~0.1033` | **严禁开启**：哪怕 `1.02` 也会压低长 CoT 反复引用的正常主谓词 logit，直接诱发硬丢字、怪词与主客体错乱 |
| ⚠️ 旧版核采样妥协 | `t=0.85, top_p=0.90, top_k=20, rp=1.00` | 0/12 | `0.1010` | 早期旧 vLLM 不支持 `min_p` 时的权宜之计；高熵句易被 `top_k/top_p` 误切导致局部语病（**已淘汰**） |
| ✅ **最新推荐默认** | **`t=0.90, min_p=0.08, top_p=1.0, top_k=-1, rp=1.00`** | **0/13** | **`0.1045`** | **翻案最优甜点：彻底关掉 `top_p/top_k/rp`，兼顾高改写自由度（`ov=0.274`）与自然语感** |

**两个关键避坑提示**：
1. **务必关闭 `repetition_penalty`（严格保持 `1.0`，同时不要开 `presence_penalty / frequency_penalty`）**：`rewrite4-medium` 的编辑思维链常达数千字且反复引用原文关键词，任何重复惩罚都会破坏正常语法衔接。
2. **务必关闭 `top_p` 与 `top_k`，单独交由 `min_p = 0.06 ~ 0.08` 截断长尾**：vLLM 调用时显式传 `top_p=1.0`、`top_k=-1`、`min_p=0.08`；`llama.cpp` 启动时传 `--temp 0.90 --min-p 0.08 --top-p 1.0 --top-k 0 --repeat-penalty 1.0`。服务端上下文建议 `14336 ~ 16384`，`max_tokens` 给足 `10240`。

## 快速开始

> **⚠️ 重要提示（必看）**：**`rewrite4` 的 `INSTRUCTION.txt` 相比 `rewrite3` 有明确变化，`rewrite4-medium` 只能使用本仓库最新的 `INSTRUCTION.txt` 提示词！** 请勿继续沿用旧版 `rewrite3` 提示词或省略提示词（实测混用旧提示词或不加提示词都会导致去 AI 味效果大幅下降）。

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 \
VLLM_DISABLED_KERNELS="FlashInferCuteDslNvFp4LinearKernel,FlashInferCutlassNvFp4LinearKernel" \
vllm serve beileng/rewrite4-medium-fp8 \
  --served-model-name rewrite4-medium \
  --max-model-len 16384 --max-num-seqs 32 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

输入格式与生产流程一致：先用 `jevnovel3 0.8B` 逐句打分并按【分数】标记，再将本仓库自带的 `INSTRUCTION.txt` 全文直接拼接在带标记原文之前（中间不加额外分隔）送入模型；模型输出为 `改写思维链 </think> 改写正文`。

## 全部版本

| 格式 | 定位 | 权重 | Hugging Face |
|:--|:--|--:|:--|
| **BF16** | 质量基准 / 后续二次量化母本 | 54.7 GB | [rewrite4-medium-bf16](https://huggingface.co/beileng/rewrite4-medium-bf16) |
| **FP8**（本仓库） | 高显存主力推荐（48G / 72G 卡，线上同款） | 30.4 GB | [rewrite4-medium-fp8](https://huggingface.co/beileng/rewrite4-medium-fp8) |
| **NVFP4** | vLLM 专用（需 Blackwell，配方 v3 + BF16 MTP） | 19.7 GB | [rewrite4-medium-nvfp4](https://huggingface.co/beileng/rewrite4-medium-nvfp4) |
| **GGUF · Q8_0** | GGUF 高精度档（32G+ 显存或大内存本地部署） | 29.0 GB | [rewrite4-medium-q8_0](https://huggingface.co/beileng/rewrite4-medium-q8_0) |
| **GGUF · IQ4_XS** | 大众主力推荐（16G 显存可跑，v15 四域 imatrix v2） | 14.4 GB | [rewrite4-medium-iq4xs](https://huggingface.co/beileng/rewrite4-medium-iq4xs) |
| **GGUF · Q4_K_M** | 常规 4-bit 档（24G 卡可跑；16G 卡建议优先 IQ4_XS） | 17.0 GB | [rewrite4-medium-q4km](https://huggingface.co/beileng/rewrite4-medium-q4km) |
| **GGUF · Q3_K_M** | 16G 卡大上下文余量档 | 13.7 GB | [rewrite4-medium-q3km](https://huggingface.co/beileng/rewrite4-medium-q3km) |
| **GGUF · IQ3_XS** | 极限小显存档（12G 卡可尝试，v2 配方） | 12.2 GB | [rewrite4-medium-iq3xs](https://huggingface.co/beileng/rewrite4-medium-iq3xs) |
| **DFlash2 Draft** | 可选投机草稿模型（性能提升一般般，仅 c≤4 略快于自带 MTP） | 3.8 GB | [rewrite4-medium-dflash2](https://huggingface.co/beileng/rewrite4-medium-dflash2) |

> **关于 DFlash2**：同步发布的 `rewrite4-medium-dflash2` 为可选外置草稿模型，但**性能提升一般般**（FP8 实测仅在并发 `c≤4` 时比自带 MTP `k=2` 快约 `9%–12%`，并发到 `c=8` 反而慢于自带 MTP）。常规部署直接使用主权重内嵌的 MTP `k=2` 即可。

## 数据集构建（v15）

v15 数据集衍生自 v14 数据集。v14 是个相当原始的版本，不止覆盖面不够满足 rewrite 的工作区间，就连已有的数据也有大量问题，例如章节名泄露、target 字数不达标但 cot 硬说自己达标了等等问题。以及最重要的——rewrite3 的 NSFW 能力几乎为 0。它就是个纯洁的只学过网文 SFW 的模型，面对 NSFW 也只能硬着头皮改，导致在修改原文的过程中损失了大量性张力。

针对种种问题，迭代出了 v15 数据集。首先是对 v14 数据集的全面修复，删掉了一些不合适的条目。然后新增了 3 个组件：前两个是格式保持和语种保持，都是小功能；第三个就是 NSFW。我下载了大量十几二十年前台湾河图一派作家中的经典名作，最终留下了二十余本作为人类优秀范本，精确定位到肉戏场景，切分出了将近 3000 条样本。随后我用其他模型做大量劣化，然后使用 Gemini 4 Argon 构造思维链，对换位思考、NSFW 描写、如何写得更色情等所谓“淫商”进行思维链的专项强化，由此构建出了 NSFW 子数据集。

最终全部合并后，v15 数据集（总计 **21,043** 条：`19,997` train / `1,046` val）不仅覆盖了更多的边界条件、修复了 v14 数据集的冲突问题，还大幅强化了 NSFW 能力：

| 板块 | 训练集 | 验证集 | 合计 | 说明 |
|---|---:|---:|---:|---|
| 常规 SFW | 14,999 | 775 | 15,774 | v14 清洗修复后的网文主力语料 |
| NSFW 特化 | 2,723 | 146 | 2,869 | 台湾河图一派二十余本经典名作肉戏切片 + 多轮劣化 + Argon 思维链强化 |
| 前端格式保持 | 1,140 | 60 | 1,200 | 覆盖 `head / inline / middle / tail` 四类状态栏与前端标签位置 |
| 语种保持 | 1,135 | 65 | 1,200 | 覆盖粤语（380）、日语（370）、文言文（300）、英语（150） |

## 训练配方与工程细节

`rewrite4-medium` 其实训练了两遍。第一次训练时，根据 rewrite3 的经验，我觉得 `rank=32` 不足以覆盖 NSFW 如此丰富的表达，所以第一次使用了全局统一的 `rank=64`，同时配合 WSD 调度器进一步加速训练。但后来测试时发现，模型出现了严重的老花眼、胡言乱语、发狂等迹象，写出来的东西漏洞百出。唯一值得欣慰的是文风确实很不错，而且 NSFW 确实写得很棒，`v15` 数据集的神力生效了。

后来 debug 的时候，我对第一次 R64 权重做了**奇异值分解（SVD）和能量谱分析**，发现了如下表的有趣迹象：

| 模块 | 层数 | R64 有效秩 | 二训 Rank | 对应档位保留能量 |
|---|---:|---:|---:|---:|
| `in_proj_z` | 48 | 4.3 | **16** | 94.7% |
| `gate_proj` | 64 | 4.5 | **16** | 95.0% |
| `q_proj` | 16 | 6.3 | **16** | 93.2% |
| `in_proj_qkv` | 48 | 7.1 | **16** | 91.4% |
| `up_proj` | 64 | 13.8 | **32** | 93.1% |
| `v_proj` | 16 | 17.0 | **32** | 93.8% |
| `k_proj` | 16 | 18.4 | **32** | 91.9% |
| `down_proj` | 64 | 18.9 | **32** | 91.3% |
| `o_proj` | 16 | 23.3 | **32** | 90.8% |
| `out_proj` | 48 | 32.0 | **48** | 94.4% |

可以看到：输入相关的门控等模块，有效 rank 很低，连十位数都没到；KV 相关的 proj 有效维度也就十几的水平；只有 `out_proj` 有效 rank 极高，到达了 32 的水平。也就是说第一次训练用的统一 R64，绝大部分 rank 到最后都仅仅是在引入高维噪声，巨大的噪声直接把模型的注意力和智力炼爆了。而 `o_proj` 和 `out_proj` 如此高，说明文风改写高度依赖输出层，训练信号在这里吸收得最多——这也印证了文学改写任务对模型的前级模块真的是个低秩任务，仅在部分输出模块高秩。

于是第二次训练时引入了**分层精准 Rank**：低秩模块用 16，中等模块用 32，只有最后的 `out_proj` 用了 `rank=48`，量身定制它的有效维度：

- **分层 LoRA 配方**（全层保持 `α / r = 2.0`，总可训练参数 `178.26M`）：
  - `r=16, α=32`：`in_proj_z`、`gate_proj`、`q_proj`、`in_proj_qkv`
  - `r=32, α=64`：`up_proj`、`v_proj`、`k_proj`、`down_proj`、`o_proj`
  - `r=48, α=96`：`out_proj`
- **骨干训练超参**：基座 `Qwen/Qwen3.8-27B`，在 `v15`（`19,997` train / `1,046` val）上训练 `2500` 步，最大上下文 `10240`，`grad_accum=8`，标准 FP32 AdamW，`lr=3e-5`，WSD 调度（`branch=2250`）。

经过这套配方训练的模型，不仅保持了极其优秀的文风水平，而且有效保护了原模型的注意力和智力。虽然它还是有概率出小问题，但我认为 `rewrite4-medium` 已经到达了速度-性能的最佳平衡点——为了一点随机性出的小毛病去引入更雷霆的思考，我觉得很不值当。后续的 `rewrite4-large` 有着更先进的基模、更大的参数量和更准确的直觉，应该会在“不犯错”上表现得更加出色。

### 二训最终版 SVD 复查与下一代配方展望

对本次发布的 `R16/32/48` 最终权重同样做了 SVD 复查（与前表同口径）：

| 模块 | 二训 Rank | 实测有效秩 | Top-8 能量 | 95% 能量秩 | `\|\|ΔW\|\|_F` 变化 *(vs R64)* |
|---|---:|---:|---:|---:|---:|
| `in_proj_z` | 16 | **1.7** | 98.6% | 2.2 | `-39%` |
| `gate_proj` | 16 | **1.6** | 99.1% | 2.5 | `-33%` |
| `q_proj` | 16 | **2.0** | 98.7% | 3.0 | `-42%` |
| `in_proj_qkv` | 16 | **2.2** | 97.9% | 4.1 | `-42%` |
| `up_proj` | 32 | **4.2** | 93.2% | 10.5 | `-15%` |
| `v_proj` | 32 | **7.2** | 87.3% | 14.8 | `-34%` |
| `k_proj` | 32 | **9.7** | 83.0% | 18.7 | `-20%` |
| `down_proj` | 32 | **8.9** | 84.5% | 17.9 | `-22%` |
| `o_proj` | 32 | **9.5** | 84.1% | 18.2 | `-24%` |
| `out_proj` | 48 | **18.1** | 69.1% | 33.2 | **`-6%`** |

可以看到，前级 4 个输入/门控模块的有效秩已收敛到 `1.6～2.2`、扰动范数大幅下降 `33%～42%`，高维尾噪基本被剃净；而承载文风与张力的 `out_proj` 更新幅度几乎无损（仅 `-6%`）。基于这份复查数据，下一代 `rewrite4-large` 计划进一步尝试四档配方：**前级 4 模块下探至 `r=8`**（保留任务路由开关但进一步降噪）、**`up_proj` 降至 `r=16`**、**`v / k / down / o_proj` 保持 `r=32`**、**`out_proj` 继续给足 `r=48`**。

### MTP 蒸馏与量化配方

- **MTP 投机头蒸馏**：使用新骨干 FP8 自身在 `temp=1.0 / top_p=0.95` 下采样生成 `1,600 train + 128 val` 的 on-policy 数据，做纯 **Top-128 Forward-KL 蒸馏**（`ce_alpha=0`，`lr=3e-5`，1 epoch / 200 步）并重新注入 BF16 / FP8 / NVFP4 与全部 GGUF 权重。实测 FP8 + MTP `k=2`（`temp=1.0`）：单路 `59.4 tok/s`（平均接受长度 `2.16`），8 并发总吞吐 `318.6 tok/s`（`k=2` 综合效率优于 `k=3`）。
- **量化配方**：
  - **FP8**：ModelOpt W8A8 per-token FP8（MTP 保持 BF16）。
  - **NVFP4**：沿用 rewrite3 修复版 v3 配方（修复 GDN 层 fused global-scale 打包，MTP 保持 BF16）。
  - **GGUF**：基于 `v15` 四域校准集生成 `imatrix`，`IQ4_XS` / `IQ3_XS` 采用 v2 混合精度配方，全部 5 档均完整保留内嵌 MTP 头（`blk.64.nextn.*`）。

## 使用案例

以下是 `deepseek-flash` 直出的大学校园夜间操场擦边暧昧片段，及其经 `jevnovel3 0.8B` 打分后由 `rewrite4-medium`（FP8，注：下方示例系早期 `0.85 / p=0.90 / k=20` 旧参数下录制，现实际使用请改用上方最新的 `T=0.90, min_p=0.08, top_p=1.0, top_k=-1` 配方）改写的效果对比：

<div style="display: flex; gap: 16px; flex-wrap: wrap; margin: 12px 0 8px 0;">
  <div style="flex: 1 1 360px; background: #fef2f2; border: 1px solid #fecaca; border-radius: 12px; padding: 16px;">
    <p style="margin: 0 0 10px 0; font-size: 12px; font-weight: 700; color: #b91c1c; letter-spacing: 0.3px;">deepseek-flash 原文（全文 1684 字 · JEV 均值 0.2556，≥0.3 占 41.0%）</p>
    <p style="margin: 0; font-size: 12.5px; color: #7f1d1d; line-height: 1.9;">夏末的晚风裹着塑胶跑道微微发烫的气味，操场主灯“啪”地一声灭了，只剩跑道边几盏昏黄路灯还撑着场面。林舟攥着许知意的手腕，脚步没停，一路把她从主席台侧面的台阶拽进看台背后的阴影里。<br><br>“林舟你疯了吧——”许知意压低声音，另一只手还抱着学生会刚收上来的签到表，文件夹边角抵在他胸口，“我九点半才开完会，你十点把我往这儿拉？”<br><br>“谁让你开完会还端着。”他把她按在台阶拐角的暗处，后背抵着粗糙的水泥墙，低头就笑，“微信里叫我‘快走别让人看见’的是谁？”<br><br>许知意瞪他，耳根先红了。她今天穿了条浅色半身裙，上衣是薄薄的短袖针织，被林舟圈在墙角和自己的胸膛之间，连呼吸都显得拥挤。十点多的操场还有零散夜跑的人，塑胶跑道上一圈一圈的脚步声忽远忽近，偶尔有人咳嗽一声，手电筒的白光就从看台缝隙里扫过来。<br><br>林舟低头要亲她，许知意偏头躲开，压着嗓子说：“有人——”<br><br>“哪儿有人。”他一只手撑在她耳侧的台阶上，另一只手已经顺着她裙腰的薄布料边缘蹭了一下，“你看那边，都在跑道外圈。”<br><br>“你手别乱动……”她声音更低了，文件夹抵在他肩头推了一下，却没真用力。林舟就趁这个空档凑上去，嘴唇贴上她唇角，先是轻轻碰了两下，像试探，又像故意磨她。许知意呼吸顿了顿，手里的签到表滑下去一点，被他另一只手稳稳扶住腰侧。<br><br>远处忽然两道手电光晃过来，脚步声顺着看台背后的消防通道往上走，还伴着男生女生说笑的声音。许知意整个人一僵，本能地往林舟怀里缩，脸埋进他颈窝，手指攥紧了他T恤下摆。<br><br>“别动。”林舟也压低了声音，侧过身把她整个挡在阴影里。他心跳快得厉害，隔着胸腔都能感觉到，偏偏嘴上还不老实，贴着她耳尖气声说：“你抱这么紧，人家以为我拐卖学生干部呢。”<br><br>许知意气得在他腰上掐了一把，没敢出声。手电光从他们斜上方扫过去，又慢慢远了，最后只剩跑道上一圈圈橡胶鞋底摩擦地面的闷响。<br><br>“走了。”林舟松开一点劲儿，低头看她，路灯从看台顶棚边缘漏下来一线，正照在她泛红的眼尾和微微张开的嘴唇上。他没再问，直接吻下去。<br><br>这次许知意没躲。她手里文件夹彻底掉了，落在他俩脚边的台阶上，啪的一声轻响，两张签到表散出来。林舟一只手扣着她后脑，另一只手从她腰侧慢慢滑到裙腰边缘，隔着那层薄薄的布料轻轻摩挲。夏末的料子太薄了，他指尖的温度清清楚楚透过来，许知意腰身一颤，仰头喘了口气，又被他追着吻住。<br><br>“你……手别往那儿放。”她含含糊糊地说，声音全闷在两个人唇间。<br><br>“哪儿？”林舟故意装傻，手指停在裙腰边缘不动，只用拇指蹭了蹭那截细软的腰线，“这儿？”<br><br>“林舟你烦死了——”<br><br>她嘴上骂着，膝盖却不由自主地往他腿侧靠了靠，整个人被他卡在台阶拐角，背后是墙，前面是他，左右都封死。跑道那边又传来脚步声，这次更近，有人边跑边喊“你等等我”，还有手电筒不太稳的光柱乱晃。许知意条件反射地把脸埋进他肩窝，林舟也下意识收拢手臂，把她往阴影更深处带了一步。<br><br>两个人就这么贴着不动，直到那阵脚步声拐上跑道另一侧。许知意憋着气抬头，正好撞上林舟低头看她的视线。他眼睛在暗处亮得过分，嘴角还压着笑，她恼得伸手推他：“你笑什么笑。”<br><br>“笑你刚才签完退把表一合，跟副部长说‘辛苦了，早点回宿舍’，转头就被我拽这儿来。”他学她刚才的语气，学得惟妙惟肖。<br><br>许知意被他气笑了，抬手要打，手腕半路被截住，林舟低头又亲了一下她指尖，声音放软：“行了，不闹你，再待五分钟就走。”<br><br>“现在就走。”她说得斩钉截铁，人却没动。<br><br>“行，现在就走。”林舟应得也快，手臂却还圈着她的腰，拇指有一搭没一搭地在那截薄衫下摆蹭。远处路灯底下又晃过来两个夜跑的人影，许知意耳朵动了动，条件反射似的把脸往他胸口一埋，过了两秒才反应过来自己这动作有多不打自招，气得闷声骂他：“都怪你。”<br><br>“嗯，都怪我。”林舟低头亲她发顶，声音里带着明显的笑意，“那再待三分钟？”<br><br>她没说话，手指却慢慢攥紧了他背后的T恤布料。跑道边的昏黄路灯照着空荡荡的看台，台阶拐角的阴影里，两个人贴得严严实实，谁也没真动。远处又一道手电光晃过来，许知意闭了闭眼，把脸埋得更深了一点。</p>
  </div>
  <div style="flex: 1 1 360px; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 12px; padding: 16px;">
    <p style="margin: 0 0 10px 0; font-size: 12px; font-weight: 700; color: #15803d; letter-spacing: 0.3px;">rewrite4-medium 改写（全文 1689 字 · JEV 均值 0.1241，≥0.3 占 12.0%）</p>
    <p style="margin: 0; font-size: 12.5px; color: #14532d; line-height: 1.9;">夏末的夜风裹着操场特有的汗味和潮气，看台的主灯已经熄灭，只剩下跑道边几盏路灯还亮着。林舟拉着许知意的手腕一路小跑，拐过主席台侧面，熟练地钻进看台底下，还不忘回头瞄一眼，确定没人跟着，才松开手。<br><br>“林舟你干嘛啊……”许知意被他拽着往前跑，衬衫领口被风吹得翻起来，她气得抬手去拍他的手背，“我刚开完学生会，现在都十点多了，你拉我来操场干什么？”<br><br>“你刚开完会不是还有十分钟？”<br><br>“谁让你等十分钟的，明明说好一起走。”<br><br>许知意瞪他，脸颊在路灯余光里慢慢红透。她今天穿的是浅色短裙，上衣是薄薄的短袖，此刻被林舟按在台阶拐角的墙边，后背抵着粗糙的水泥墙，前面是他的胸膛。<br><br>林舟低下头，想亲她。许知意往旁边偏了偏脑袋，躲开了，小声说：“有人。”<br><br>“哪里有人，你看，都在跑道上。”林舟笑着，一只手撑在她耳边的墙上。<br><br>“你干嘛……”<br><br>林舟趁她不备，飞快地在她嘴角亲了一下，一下没亲够，又凑上去在她唇上蹭了蹭。<br><br>这丫头嘴硬，刚才嘴上说“有人”，身体倒是一点没往后退。<br><br>许知意被他撩得心跳漏了一拍，干脆不躲了，抬手按住他的肩头，眼睛却忍不住往跑道那边瞟。<br><br>许知意心里暗骂他，又忍不住想，刚才他一路拉着她跑，手心里全是汗，也不知道是不是紧张。<br><br>远处两道手电筒的光晃了过来，脚步声由远及近，还有男生女生笑闹的声音。许知意一下子紧张起来，往他怀里缩了缩，下意识攥住他的衣角。<br><br>“别动。”林舟也慌了，赶紧把她往更暗的地方带了带，侧身用后背挡在两人之间。<br><br>他心跳得厉害，连自己的声音都有点发颤，但还是忍不住小声说：“你这样躲，别人还以为我欺负你呢。”<br><br>许知意气呼呼地掐了他腰上一把，没敢出声，心里却在骂他，偏偏这时候心跳又漏了一拍，不知道是气的还是别的什么。<br><br>手电筒的光从看台上方扫过，脚步声渐渐远去，只留下跑道上一阵一阵的脚步声。<br><br>许知意这才松开手，胸口起伏着，瞪他一眼，又忍不住低下头去，耳朵尖红得发烫。<br><br>“走了。”<br><br>林舟看她一眼，见她还僵着，干脆又吻了上去。<br><br>这次许知意没有躲，手还按在他肩上，却没有推他。<br><br>林舟一只手扣着她的后脑，把她往自己这边按了按，另一只手从她腰侧慢慢摸到她裙子的边上，隔着那薄薄的布料轻轻摩挲。<br><br>夏末的布料实在太薄了，他指尖的温度清清楚楚地透过来，许知意腰身一颤，仰头喘了口气，被他追着又吻住。<br><br>“你……”<br><br>“哪里？”<br><br>林舟故意问，手指停在裙子边上，拇指在那截细软的腰线上蹭了蹭，“这里？”<br><br>“你讨厌……”<br><br>许知意骂着，脸却往他胸口埋得更深了，声音闷闷的，听不出是生气还是别的什么。<br><br>她骂他，膝盖却往他腿边靠了靠，整个人被他夹在台阶拐角，背靠着墙，前面是他。<br><br>远处又有人跑过，脚步声比刚才更近，有人边跑边喊“你等等我”，手电筒的光晃晃悠悠地乱扫。<br><br>许知意条件反射地往他怀里一缩，林舟也下意识搂紧她，把她往暗处带了一步。<br><br>看台底下安静得只剩下两个人压着的心跳，水泥墙上的凉意透过薄薄的短袖，一点一点渗进她的后背，她却一点也不想挪开。<br><br>两个人就这样紧贴着，一动不动，直到那阵脚步声拐过看台另一侧，渐渐远了。<br><br>许知意憋着气抬头，正好对上林舟低头看她的目光。他眼睛亮亮的，嘴角还压着笑，一副等着她开口的样子，看得她心里发虚。她恼了，伸手推他：“你笑什么。”<br><br>“笑你刚才还在装正经呢。”<br><br>许知意被他气得笑出声，抬手要打他，手腕却半路被他截住。林舟低头又亲了一下她指尖，说：“行了，不闹你了，再待五分钟就走。”<br><br>“现在就走。”<br><br>她嘴上说得干脆，身子却纹丝不动，手指还勾着他的衣角不放。<br><br>“好，现在就走。”<br><br>林舟应得也快，手臂却还圈着她的腰，拇指在那截薄薄的衣料上蹭着。<br><br>远处路灯底下又晃过来两个跑过的人影，许知意耳朵动了动，条件反射地往他怀里一缩，过了两秒才反应过来自己这动作有多不打自招，气得闷声骂他：“都怪你……”<br><br>林舟低头亲了亲她的发顶，心想，其实她哪里是躲，分明是想让他多抱一会儿。他忍不住低笑出声，声音里带着压不住的笑意：“嗯，都怪我。那再待三分钟？”<br><br>许知意没吭声，心里却想，三分钟？你骗谁呢。</p>
  </div>
</div>

<p style="font-size: 12px; color: #64748b; margin: 0 0 8px 0;">输入按生产流程处理：jevnovel3 0.8B 逐句打分 → 拼上 <code>INSTRUCTION.txt</code> → 送进 rewrite4-medium。示例里省掉了【分数】标记，方便阅读。</p>

> **关于案例效果的补充说明**：上方案例录制于早期 `top_p / top_k` 保守参数时期；后续实测证实，**彻底关掉 `top_p / top_k` 并切换至 `temperature=0.90, min_p=0.08`** 后，既能在更高温度下把八股杀得更干净，又大幅消除了核采样带来的语病。此外，由于 `v15` 数据集尚未包含 `v16+` 新增的「人称与说话人切换锚点」，在多人密集对话场景仍偶有指代小瑕疵——追求更高推理速度与最新人称锚点/现代日轻优化的朋友，可同步关注基于 `Qwen4-35B-A3B` 的 [`rewrite4-flash`](https://huggingface.co/collections/beileng/rewrite4-flash-6b1d6649badee1f4161b53bb)。

## 使用建议与限制

- 本模型面向中文小说/网文改写与润色场景，不建议用于公文、法律文书、广告文案等非小说体裁。
- 实测 `800～3000` 字区间表现稳定；超长文本建议分段送入，并确保 `max_tokens ≥ 10240` 以免长 CoT 挤压正文。
- `jevnovel3 0.8B` 为独立判别器模型，不包含在本仓库中；没有打分器时也可以在句尾填 `【NA】` 直接喂入纯文本，但去八股针对性会略弱。
- 低比特格式（特别是 3-bit GGUF）在长上下文下仍可能轻微放大偶发复读或细节偏移，正式使用前建议先拿自己的文本抽测几条。
- 模型继承基座模型的局限性与输入文本倾向，**仅用作研究需求，请勿用于任何违法违纪内容生成**。本仓库权重遵循 Apache-2.0 协议，具体许可条款以 Qwen 官方规定为准。

## 提示词结构与拼接方式

本模型训练与生产均采用**单条 `user` 消息**（不使用 `system` 角色），将本仓库自带的 `INSTRUCTION.txt` 全文与带句级打分标记的原文**直接字符串拼接**（`INSTRUCTION.txt` 末尾已自带 `原文：\n\n`，中间无需再加额外分隔符）：

```text
<INSTRUCTION.txt 全文（以 "原文：\n\n" 结尾）><带【分数】标记的小说正文>
```

### 1. 输入正文标记格式示例

每句（或每个切分单元）末尾紧跟 `【0.000】`～`【1.000】` 的 `jevnovel3 0.8B` 劣质概率；如果没有部署打分器，直接在句尾或段尾填 `【NA】` 即可：

```text
（有 jevnovel 打分器）
雨下大了，敲在窗玻璃上噼啪作响。【0.042】
他的眼神中闪过一丝不易察觉的复杂情绪，仿佛压抑着某种深沉的悸动。【0.785】
“进来吧，别淋湿了。”【0.018】

（无打分器时的降级写法）
雨下大了，敲在窗玻璃上噼啪作响。【NA】
他的眼神中闪过一丝不易察觉的复杂情绪，仿佛压抑着某种深沉的悸动。【NA】
“进来吧，别淋湿了。”【NA】
```

### 2. Python / OpenAI 兼容 API 拼接与切分示例

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8893/v1", api_key="EMPTY")
instruction = Path("INSTRUCTION.txt").read_text(encoding="utf-8")
marked_text = "雨下大了，敲在窗玻璃上噼啪作响。【0.042】\n……"

resp = client.chat.completions.create(
    model="rewrite4-medium",
    messages=[{"role": "user", "content": instruction + marked_text}],
    temperature=0.90,
    top_p=1.0,
    extra_body={
        "min_p": 0.08,
        "top_k": -1,
        "repetition_penalty": 1.0,
    },
    max_tokens=10240,
)

raw = resp.choices[0].message.content
cot, rewritten_body = raw.split("</think>", 1) if "</think>" in raw else ("", raw)
print(rewritten_body.strip())
```

> 再次提醒：请务必使用**本仓库自带的最新版 `INSTRUCTION.txt`**，不要混用 `rewrite3` 的旧提示词，也不要将 `INSTRUCTION.txt` 拆到 `system` 角色里。

## 文件清单

本仓库（FP8 W8A8，ModelOpt per-token FP8）包含 `model-00001-of-00003.safetensors` … `model-00003-of-00003.safetensors`、内嵌 BF16 MTP 权重 `mtp.safetensors`、`MTP_EMBED_INFO.json`、`hf_quant_config.json`、`quantization.json`、`config.json`、`generation_config.json`、`model.safetensors.index.json`、`tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`、`INSTRUCTION.txt`。
