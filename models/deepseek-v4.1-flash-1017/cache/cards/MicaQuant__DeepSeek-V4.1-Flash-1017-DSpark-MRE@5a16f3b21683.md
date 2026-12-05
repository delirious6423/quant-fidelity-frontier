---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
tags:
  - deepseek-v4.1-flash
  - deepseek-v4.1-flash-1017
  - dspark
  - dflash
  - speculative-decoding
  - drafter
  - gguf
  - iq2_xxs
  - mica
  - mre
  - project-maya
---

# DeepSeek-V4.1-Flash-1017 — DSpark MRE (`IQ2_XXS`, 2.39 bpw)

**Mica Routed-Expert (`MRE`)** selective hybrid-precision quantization of the 3-block **DSpark (`dflash`)** speculative-decoding drafter for [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).

- **File**: `DSpark-MRE-IQ2_XXS.gguf`
- **Size**: **4.26 GB** (`3.96 GiB`) — down from **7.98 GB** (`7.43 GiB`, `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` with native `MXFP4` routed experts), saving **3.72 GB (-46.6%)**
- **Parameters**: `14.225 B` (3 DFlash drafter blocks, 128 routed experts/block, Markov head)
- **Effective Precision**: **`2.393 bpw`** (routed experts at `IQ2_XXS` `2.0625 bpw`; all attention, shared experts, Markov heads, routers, and norms kept at full source precision)
- **Compatibility**: Standalone drafter module — works with **any** `DeepSeek-V4.1-Flash-1017` GGUF trunk (`UD-IQ1_S`, `UD-IQ1_M`, `UD-Q2_K_XL`, `UD-Q4_K_XL`, `UD-Q8_K_XL`, etc.) in [Project Maya](https://github.com/mw00/project-maya) and compatible `dflash` engines.

> **Speculative decoding note**: Because every drafted token is verified by the target trunk model, compressing the drafter changes only draft acceptance rate and latency — it does **not** degrade the verified output distribution of the main model.

---

## Method: Mica Routed-Expert (`MRE`)

Instead of uniformly quantizing every tensor in the drafter to 2-bit, **MRE** applies **Routed-Expert-Only Quantization**:

- **Only the 9 MoE routed-expert tensors** (`blk.{0..2}.ffn_{gate,up,down}_exps.weight`, **95.53%** of parameters) are re-quantized from native `MXFP4` (`4.25 bpw`, ~7.22 GB) to `ggml` `IQ2_XXS` (`2.0625 bpw`, ~3.50 GB).
- **All 69 non-routed backbone tensors** remain untouched at their original high precision (`Q8_0`, `BF16`, `F32`), spending only `+0.33 bpw` (~750 MB) to preserve draft acceptance quality on attention, shared experts, Markov prediction heads, hyper-connections, and confidence heads.

### Exact Tensor Breakdown

| Component | Tensors | Quant Type | Params | Param Share | Size | Effective bpw |
|---|---:|---|---:|---:|---:|---:|
| **Routed Experts (`ffn_*_exps`)** | 9 | `IQ2_XXS` | 13.590 B | 95.53% | 3,503.55 MB (82.33%) | `2.0625` |
| **Attention Matrices (`attn_*`)** | 24 | `Q8_0` (+ `F32` norms/sinks) | 0.381 B | 2.68% | 409.49 MB (9.62%) | `8.591` |
| **Shared Experts (`ffn_*_shexp`)** | 9 | `Q8_0` | 0.106 B | 0.75% | 112.80 MB (2.65%) | `8.500` |
| **Markov Heads (`markov_w1/w2`)** | 2 | `BF16` | 0.066 B | 0.47% | 132.38 MB (3.11%) | `16.000` |
| **Routers / HC / Conf / Norms / `fc`** | 34 | `F32` / `Q8_0` | 0.082 B | 0.58% | 97.53 MB (2.29%) | `9.499` |
| **Total** | **78** | **Hybrid `MRE-IQ2_XXS`** | **14.225 B** | **100%** | **4,255.75 MB** | **`2.393`** |

---

## Usage (Project Maya)

1. Download any `DeepSeek-V4.1-Flash-1017` main GGUF trunk (for example, [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)) and Engram tables.
2. Download `DSpark-MRE-IQ2_XXS.gguf` from this repository:
   ```bash
   hf download MicaQuant/DeepSeek-V4.1-Flash-1017-DSpark-MRE DSpark-MRE-IQ2_XXS.gguf --local-dir ./dspark
   ```
3. Include `DSpark-MRE-IQ2_XXS.gguf` as the drafter file when packing or configuring your `maya-ds4` pack, then launch with `--dspark on`:
   ```bash
   maya-ds4 --pack /path/to/your-ds4-pack --dspark on --dspark-conf 0.12 --suffix-draft 3
   ```
   Optional memory tip for single consumer GPUs (16–32 GB VRAM): set `DS4_MARKOV_Q8=1` and `DS4_DRAFT_VRAM=32,24,16` (adjust per VRAM budget) to keep the hottest drafter experts in VRAM and the rest on the CPU lane.

---

## 中文说明

本仓库提供 [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) 的 **DSpark（`dflash` 架构）3 层推测解码草稿模块**轻量化版本，采用 **Mica Routed-Expert (`MRE`) 路由专家定向量化**策略：

- **仅压缩 9 个 MoE 路由专家张量**（占总参数 95.53%），从原版 `MXFP4`（`4.25 bpw`，约 7.22 GB）定向量化至 `IQ2_XXS`（`2.0625 bpw`，约 3.50 GB）；
- **其余 69 个骨干张量 100% 保持原精度**（Attention / 共享专家保留 `Q8_0`，Markov 预测头保留 `BF16`，路由门控 / Hyper-Connection / Confidence Head / Norm 保留 `F32`）；
- 体积由原版 **7.98 GB（`7.43 GiB`）** 压缩至 **4.26 GB（`3.96 GiB`）**，立省 **3.72 GB（-46.6%）**，全模型有效精度 **`2.393 bpw`**；
- **通用外挂模块**：不绑定特定主干量化，可搭配任意 `DeepSeek-V4.1-Flash-1017` GGUF 主模型使用（如 Unsloth `UD-IQ1_S` / `UD-IQ1_M` / `UD-Q4_K_XL` 等），且推测解码由主模型严格校验，不改变主模型输出分布。

---

## Credits & License

- **Base Model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek (MIT License)
- **Source GGUF**: Re-quantized from [`dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (7.98 GB; native `MXFP4` routed experts + `Q8_0` attention/shared + `BF16` Markov heads, MIT License) by [Unsloth](https://huggingface.co/unsloth)
- **Quantization**: MicaQuant (`MRE` — Mica Routed-Expert), released under the **MIT License** (see [LICENSE](LICENSE)).
