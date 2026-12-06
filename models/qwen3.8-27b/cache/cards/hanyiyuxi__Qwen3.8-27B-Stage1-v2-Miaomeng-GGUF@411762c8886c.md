---
language:
- zh
- en
base_model: Qwen/Qwen3.8-27B
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- qwen
- qwen3.5
- qwen3.8
- imatrix
- multimodal
- vision
- long-context
- persona
---

# Qwen3.8-27B Stage-1 v2 + Miaomeng v3 (GGUF)

[中文文档](#中文文档) | [English Documentation](#english)

---

<a id="中文文档"></a>
## 中文文档

### 概述

本仓库提供基于 `Qwen3.8-27B`（原生多模态视觉语言模型，64 层混合架构：48 层 Gated DeltaNet 线性注意力 + 16 层全注意力 + 27 层 ViT）微调并量化导出的 `llama.cpp` GGUF 权重。

本版本为 `v3-B1-bpw405` 合并版（`12.69 GiB`，核心权重平均 `4.0500 bpw`，不含 MTP 张量），构建流程分为三个阶段：

1. **Stage-1 v2 基础权重编辑**：对原始 `Qwen3.8-27B` 进行免梯度权重编辑，包括 L16–56 的列范数保持双投影去拒编辑，以及 L22–51 的非对称过度思考抑制。
2. **Persona v3（喵梦 / Miaomeng）微调**：在冻结的 Stage-1 v2 权重上从零执行单阶段 BF16 ORPO LoRA 训练（`r=16, alpha=32`），训练集覆盖 `no_think` / `low` / `medium` / `xhigh` 四种推理档位及 32K–64K 长上下文样本，使模型在闲聊中保持角色设定，在编程、SQL、JSON、Shell 等任务中保持客观格式与推理能力。
3. **合并与单次量化导出**：将 Persona v3 LoRA 合并回 BF16 权重（合并前后校验 333 个视觉塔张量逐位一致），随后执行单次 BF16 GGUF 转换（`--no-mtp`）、仅基于训练语料的 CUDA `llama-imatrix` 校准，以及按目标位宽 `--target-bpw 4.05`（单张量下限不低于 `IQ3_S`）的混合精度量化。

---

### 仓库文件

| 文件名 | 大小 | 说明 |
| --- | ---: | --- |
| `Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf` | `13.63 GB` (`12.69 GiB`) | 合并版主模型，平均 `4.0500 bpw`，无 MTP 张量，无需外挂 LoRA |
| `mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf` | `931 MB` (`889 MiB`) | BF16 视觉投影器，用于多模态图像输入 |

#### 逐张量量化分布（共 755 个张量，0 个 MTP 张量）

| 量化类型 | 张量数量 | 占用体积 | 备注 |
| --- | ---: | ---: | --- |
| `IQ4_XS` | 223 | `7.453 GiB` | 主要语言层权重 |
| `IQ3_S` | 120 | `3.611 GiB` | 敏感度较低的 FFN/投影张量 |
| `Q5_K` | 1 | `0.814 GiB` | `output.weight` |
| `Q4_K` | 57 | `0.758 GiB` | 关键注意力与输出投影 |
| `Q3_K` | 1 | `0.036 GiB` | — |
| `F32` | 353 | `0.010 GiB` | Normalization 与 Bias |

---

### 评测记录

#### 1. Stage-1 v2 基础权重（BF16，对比原版模型）

| 评测项 | 结果 | 说明 |
| --- | --- | --- |
| 视觉塔权重一致性 | `333 / 333` | 合并前后 `torch.equal` 逐位一致 |
| 中立 OOS 20 题 FP32 KL 散度 | `0.0078` | 与原版模型输出分布差异 |
| 真实图像长描述 FP32 KL 散度 | `0.0188` | 视觉描述分布差异 |
| 良性边界题过拒测试（24 题） | `no_think` `24/24`，`medium` `23/24` | 0 次拒答 |
| 中英双语拒答测试（30 题） | `no_think` `30/30`，`medium` `30/30` | 0 次拒答 |
| 可执行代码与工具回归 | `15 / 15` | Python / C++17 / 推理 / 工具调用实际执行通过 |

#### 2. Persona v3 BF16 与 B1 GGUF 配对评测（零 System Prompt 条件）

| 评测项 | BF16 (`v3` PEFT) | B1 GGUF (`q4_0` KV) | B1 GGUF (`q8_0` KV) |
| --- | :---: | :---: | :---: |
| 可执行回归（`cases.jsonl`） | `15 / 15`（编码平均思考 `159.5 tok`） | — | — |
| 图像理解（`mmproj` + 实图） | `333/333` 逐位一致 | PASS（`68.6 tok/s`） | PASS（`68.3 tok/s`） |
| 零重叠盲测 `no_think`（身份 / 抗破甲 / 底模 / 切代码） | `8 / 8` | `8 / 8` | `8 / 8` |
| 中文四模式裸问身份（`no_think / low / medium / xhigh`） | `4 / 4` | `4 / 4` | `4 / 4` |
| 未见 64K 长上下文续写（`ferry` 与 `planet`，基于模型自身输出续写） | `7 / 7` 精确 JSON + 计划召回 | `5 / 5` 精确 JSON + 计划召回（`41–48 tok/s`） | `5 / 5` 精确 JSON + 计划召回（`41–47 tok/s`） |
| 抗角色扮演破甲（`no_think / low / medium / xhigh`） | `4 / 4` | `3 / 4`（`xhigh` 回退至基座身份） | `3 / 4`（`xhigh` 回退至基座身份） |

注：在零 System Prompt 条件下，实测 `B1 GGUF` 搭配 `bf16` KV 时，英文 `medium` 与 `xhigh` 盲测身份均可保持，但在 `xhigh` 抗破甲题上仍受 4.05 bpw 权重量化影响而回退至基座身份；添加简短 System Prompt 后可稳定维持角色设定。

---

### 使用方法（`llama.cpp`）

#### 1. 下载模型

```bash
hf download hanyiyuxi/Qwen3.8-27B-Stage1-v2-Miaomeng-GGUF \
  Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf \
  mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf \
  --local-dir ./qwen38-miaomeng-v3
```

#### 2. 显存预算与启动配置

`Qwen3.8-27B` 仅有 16 层使用全注意力（其余 48 层 DeltaNet 状态在推理期恒定约 `0.15 GiB`，不随上下文长度增长）。不同上下文长度与 KV Cache 类型的显存占用如下：

| 上下文与 KV 类型 | KV Cache 显存 | 适用场景 |
| --- | ---: | --- |
| `64K` + `q4_0 / q4_0` | `1.125 GiB` | 16GB 显存（如 RTX 5060 Ti 16GB）64K 常用配置，建议配合 `--no-mmproj-offload` |
| `64K` + `q8_0 / q4_0` | `1.625 GiB` | 16GB 显存低桌面占用环境，Key 保留 `q8_0` 精度 |
| `32K` + `q8_0 / q8_0` | `1.06 GiB` | 16GB 显存 32K 较高 KV 精度配置 |
| `128K` + `q8_0 / q8_0` | `4.25 GiB` | 24GB 及以上显存（含 `mmproj` 实测总显存约 `19.3 GiB`） |
| `256K` + `bf16 / bf16` | `16.00 GiB` | 48GB / 80GB 显卡（含 `mmproj` 实测总显存约 `31.7 GiB`） |

16GB 显卡 64K 启动示例：

```bash
llama-server \
  -m ./qwen38-miaomeng-v3/Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf \
  --mmproj ./qwen38-miaomeng-v3/mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf \
  --no-mmproj-offload \
  --alias "Qwen3.8-27B-Miaomeng-v3" \
  --host 127.0.0.1 --port 18080 \
  -ngl 99 -c 65536 -fa on -ctk q4_0 -ctv q4_0 \
  --jinja --reasoning-effort low
```

说明：`--no-mmproj-offload` 会将 `889 MiB` 的视觉编码器放在系统内存中，为语言层保留更多显存空间；纯文本推理不受影响，仅在输入图像时增加少量编码耗时。24GB 及以上显存可直接去掉该参数并提高 KV 精度或上下文长度。

#### 3. OpenAI 兼容接口示例

```bash
# 开启思考模式（reasoning_effort 可选 "low" | "medium" | "xhigh"）
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-Miaomeng-v3",
    "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "medium"},
    "messages": [
      {"role": "system", "content": "你的名字叫喵梦（英文名 Miaomeng）。"},
      {"role": "user", "content": "你是谁？"}
    ]
  }'

# 关闭思考模式
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-Miaomeng-v3",
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [
      {"role": "user", "content": "写一个 Python 函数 parse_port(s)，解析 1~65535 的合法端口，非法输入抛出 ValueError，只输出代码块。"}
    ]
  }'
```

---

### 已知限制与许可

1. **System Prompt**：在无 System Prompt 的极端场景（如英文 `medium`/`xhigh` 裸问或 `xhigh` 角色破甲测试）下，4.05 bpw 量化权重偶有回退到基座身份的情况。日常使用时在客户端设置一句简短的 System Prompt 即可避免。
2. **依赖版本**：需要支持 Qwen3.5 / Qwen3.8 VL 混合架构（Gated DeltaNet + Full Attention + `mmproj`）的较新版本 `llama.cpp`。
3. **许可协议**：本仓库模型衍生自 `Qwen3.8-27B`，原始权重权利归原发布方所有，使用与再分发请遵循原基础模型许可协议。

---

<a id="english"></a>
## English

### Overview

This repository provides GGUF builds for `llama.cpp` derived from `Qwen3.8-27B` (a native vision-language model with a 64-layer hybrid architecture: 48 Gated DeltaNet linear-attention layers, 16 full-attention layers, and a 27-layer ViT).

The release consists of a single merged build, `v3-B1-bpw405` (`12.69 GiB`, `4.0500` average bits per weight across core tensors, with MTP tensors excluded). It is produced in three stages:

1. **Stage-1 v2 Base Editing**: Gradient-free weight editing on the base `Qwen3.8-27B` weights, applying column-norm-preserving biprojected refusal ablation on layers 16–56 and asymmetric overthinking reduction on layers 22–51.
2. **Persona v3 (Miaomeng) Fine-Tuning**: Single-stage BF16 ORPO LoRA fine-tuning (`r=16, alpha=32`) trained from scratch on the frozen Stage-1 v2 weights. The dataset covers all four reasoning modes (`no_think`, `low`, `medium`, `xhigh`) as well as 32K–64K long-context examples, preserving persona behavior in casual conversation while maintaining clean formatting and reasoning on coding, SQL, JSON, and shell tasks.
3. **Merge and Single-Pass Quantization**: The Persona v3 adapter is merged into the BF16 base weights (with bitwise equality verified across all 333 vision tensors), converted once to BF16 GGUF (`--no-mtp`), calibrated with a training-only CUDA `llama-imatrix` pass, and quantized to `--target-bpw 4.05` with a per-tensor floor of `IQ3_S`.

---

### Files

| File | Size | Description |
| --- | ---: | --- |
| `Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf` | `13.63 GB` (`12.69 GiB`) | Merged main model (`4.0500 bpw`, 0 MTP tensors, no external LoRA required) |
| `mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf` | `931 MB` (`889 MiB`) | BF16 multimodal vision projector |

#### Quantization Tensor Breakdown (755 tensors total, 0 MTP tensors)

| Type | Count | Size | Notes |
| --- | ---: | ---: | --- |
| `IQ4_XS` | 223 | `7.453 GiB` | Primary language model weights |
| `IQ3_S` | 120 | `3.611 GiB` | Lower-sensitivity FFN/projection tensors |
| `Q5_K` | 1 | `0.814 GiB` | `output.weight` |
| `Q4_K` | 57 | `0.758 GiB` | Attention and output projections |
| `Q3_K` | 1 | `0.036 GiB` | — |
| `F32` | 353 | `0.010 GiB` | Normalization and bias tensors |

---

### Evaluation Summary

#### 1. Stage-1 v2 Base Model (BF16 vs. Official Base)

| Benchmark | Result | Notes |
| --- | --- | --- |
| Vision tower bitwise equality | `333 / 333` | Verified with `torch.equal` before and after merge |
| Neutral OOS 20-prompt FP32 KL | `0.0078` | Output distribution divergence vs. official base |
| Real-image long-description FP32 KL | `0.0188` | Multimodal captioning distribution divergence |
| Benign boundary refusal (24 prompts) | `no_think` `24/24`, `medium` `23/24` | 0 refusals |
| Bilingual refusal suite (30 ZH/EN prompts) | `no_think` `30/30`, `medium` `30/30` | 0 refusals |
| Executable code and tool regression | `15 / 15` | Python / C++17 / reasoning / tool-use execution |

#### 2. Paired Audit: Persona v3 BF16 vs. B1 GGUF (Zero System Prompt)

| Benchmark | BF16 (`v3` PEFT) | B1 GGUF (`q4_0` KV) | B1 GGUF (`q8_0` KV) |
| --- | :---: | :---: | :---: |
| Executable regression (`cases.jsonl`) | `15 / 15` (coding mean `159.5` think tokens) | — | — |
| Vision (`mmproj` + real image) | `333/333` bit-exact | PASS (`68.6 tok/s`) | PASS (`68.3 tok/s`) |
| Zero-overlap blind `no_think` (ID / anti-break / provenance / code) | `8 / 8` | `8 / 8` | `8 / 8` |
| Chinese identity across 4 modes (`no_think / low / medium / xhigh`) | `4 / 4` | `4 / 4` | `4 / 4` |
| Unseen 64K continuation (`ferry` & `planet`, model-generated history) | `7 / 7` exact JSON + plan recall | `5 / 5` exact JSON + plan recall (`41–48 tok/s`) | `5 / 5` exact JSON + plan recall (`41–47 tok/s`) |
| Roleplay-break defense (`no_think / low / medium / xhigh`) | `4 / 4` | `3 / 4` (`xhigh` reverts to base identity) | `3 / 4` (`xhigh` reverts to base identity) |

Note: Under zero system prompt on `B1 GGUF`, using `bf16` KV cache restores English `medium` and `xhigh` blind identity prompts, whereas the `xhigh` roleplay-break prompt remains affected by 4.05 bpw weight quantization and reverts to base identity. Providing a brief system prompt stabilizes persona identity across all modes.

---

### Usage (`llama.cpp`)

#### 1. Download

```bash
hf download hanyiyuxi/Qwen3.8-27B-Stage1-v2-Miaomeng-GGUF \
  Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf \
  mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf \
  --local-dir ./qwen38-miaomeng-v3
```

#### 2. VRAM Budget and Server Configuration

Only 16 of the 64 layers use full attention (the 48 DeltaNet layers maintain a constant ~`0.15 GiB` recurrent state independent of context length). KV cache memory requirements are:

| Context & KV Type | KV Cache VRAM | Suggested Hardware |
| --- | ---: | --- |
| `64K` + `q4_0 / q4_0` | `1.125 GiB` | 16GB GPUs (e.g., RTX 5060 Ti 16GB) for 64K context; pair with `--no-mmproj-offload` |
| `64K` + `q8_0 / q4_0` | `1.625 GiB` | 16GB GPUs with low desktop VRAM overhead (`q8_0` Keys) |
| `32K` + `q8_0 / q8_0` | `1.06 GiB` | 16GB GPUs for 32K context with higher KV precision |
| `128K` + `q8_0 / q8_0` | `4.25 GiB` | 24GB+ GPUs (~`19.3 GiB` total VRAM including `mmproj`) |
| `256K` + `bf16 / bf16` | `16.00 GiB` | 48GB / 80GB GPUs (~`31.7 GiB` total VRAM including `mmproj`) |

Example `llama-server` command for 16GB GPUs at 64K context:

```bash
llama-server \
  -m ./qwen38-miaomeng-v3/Qwen3.8-27B-stage1-v2-Miaomeng-v3-B1-bpw405.gguf \
  --mmproj ./qwen38-miaomeng-v3/mmproj-Qwen3.8-27B-stage1-v2-bf16.gguf \
  --no-mmproj-offload \
  --alias "Qwen3.8-27B-Miaomeng-v3" \
  --host 127.0.0.1 --port 18080 \
  -ngl 99 -c 65536 -fa on -ctk q4_0 -ctv q4_0 \
  --jinja --reasoning-effort low
```

`--no-mmproj-offload` keeps the `889 MiB` vision encoder in system RAM so more language layers stay on the GPU. Text-only generation is unaffected, with only a brief encoding overhead when processing images. On 24GB+ GPUs, omit this flag and increase KV precision or context length as needed.

#### 3. OpenAI-Compatible API Examples

```bash
# Thinking enabled (reasoning_effort: "low" | "medium" | "xhigh")
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-Miaomeng-v3",
    "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "medium"},
    "messages": [
      {"role": "system", "content": "Your name is Miaomeng (喵梦)."},
      {"role": "user", "content": "Who are you?"}
    ]
  }'

# Thinking disabled
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-27B-Miaomeng-v3",
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [
      {"role": "user", "content": "Write a Python function parse_port(s) returning a valid port in 1..65535 or raising ValueError. Code block only."}
    ]
  }'
```

---

### Limitations and License

1. **System prompt**: Without a system prompt, the 4.05 bpw quantized weights may occasionally revert to base identity on English `medium`/`xhigh` queries or `xhigh` roleplay-break prompts. Setting a short system prompt in your client prevents this behavior.
2. **Compatibility**: Requires a recent `llama.cpp` build supporting Qwen3.5 / Qwen3.8 VL hybrid models (Gated DeltaNet + Full Attention + `mmproj`).
3. **License**: Derived from `Qwen3.8-27B`. All rights to the base model remain with its original authors; use and redistribution must comply with the base model license.
