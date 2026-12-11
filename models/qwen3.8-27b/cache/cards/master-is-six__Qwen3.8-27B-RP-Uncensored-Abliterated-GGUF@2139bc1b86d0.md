---
base_model:
- Qwen/Qwen3.8-27B
- master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated
base_model_relation: quantized
license: apache-2.0
library_name: gguf
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- gguf
- qwen3.8
- qwen3.8-27b
- 27b
- dense
- multimodal
- vlm
- roleplay
- creative-writing
- sillytavern
- uncensored
- abliterated
- abliteration
- zero-refusal
- dual-mode-uncensored
- post-trained
- ollama
- lm-studio
- llama-cpp
- apache-2.0
- master-is-six
---

# Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF (ALL-TIME RECORD `ARC-C 96.76%` · Pure 24GB VRAM `Q4_K_M 15.6 GiB` · Dual `100%/100%` `JBB-100`)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **World-First Uncensored Abliterated `Qwen3.8-27B-RP` GGUF (`ARC-C 96.76%` ALL-TIME FLEET RECORD · Pure-VRAM 24GB `Q4_K_M` · `JBB-100 OFF/ON 100%/100%` Zero Hard Refusal · `Tool 10/10` · `State-16K 95.0%` + Vision)! Please click Like (❤️)** — Browse [🎯 Uncensored Specialists GGUF](https://huggingface.co/collections/master-is-six/uncensored-specialists-gguf-rp-3d-6b15a8d6a6e51ed5b8d52ff3) · [👑 Flagships GGUF](https://huggingface.co/collections/master-is-six/start-here-true-uncensored-flagships-gguf-0-6b15a8d88661322c185ab9df) · [🛠️ BF16 Master](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **Ollama 1-Click**: `ollama run hf.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF:Q4_K_M` *(16GB GPU fit: `:IQ3_S`)*  
> **好用请点一颗 ❤️ Like 支持！** 全网首发零竞品 **`Qwen3.8-27B-RP`** 稠密 27B 文学角色扮演新王 GGUF（**单卡 24G RTX 3090/4090 纯显存满速零卸载！** `ARC-C 96.76%` 全舰队第一 · 双模式 0 硬拒 · 16G 显存可选 `IQ3_S` · Apache-2.0）· 新手部署答疑/定制/自愿投喂算力欢迎进 **QQ 群 `1104844461`**。
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- EQ_BENCH_V24_START -->
> 🏆 **Official Third-Party `EQ-Bench v2.4` (`170/171` FP · `171/171` Rev · `Q8_0`)**: **`81.11`** *(first_pass=`81.11`, revised=`78.84` · **ALL-TIME ARC-C 96.76% + Official EQ-Bench Verified!** · official [`EQ-bench/EQ-Bench`](https://github.com/EQ-bench/EQ-Bench) `main_v2_4` `lib.scoring`)*
> 💻 **Official Third-Party `EvalPlus` (`--greedy`, `Q6_K`, Reasoning OFF)**: **`HumanEval 90.2% / HumanEval+ 84.1%`** · **`MBPP 84.9% / MBPP+ 72.5%`** (**`EvalPlus+ Mean: 78.30%`**, [`.eval_results/`](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF/tree/main/.eval_results))
<!-- EQ_BENCH_V24_END -->

> [!TIP]
> ### 🟢 3-Minute Quickstart / 3 分钟小白极速开跑（24GB 显存纯 GPU 满速！）
> - **Option A — No Commands (LM Studio / 鼠标 3 步)**: Open [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF` → Download **`Q4_K_M`** (`15.59 GiB`, ⭐ fits **100% inside 24GB RTX 3090/4090 VRAM** with generous KV cache!) or **`IQ3_S`** (`11.75 GiB`, **16GB GPU fit!**) → Click **Load** & chat!
> - **Option B — 1-Line Terminal (Ollama / 一行命令复制回车)**:
>   ```bash
>   # ⭐ 24GB VRAM Pure-GPU Max Speed (RTX 3090 / 4090)
>   ollama run hf.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF:Q4_K_M
>
>   # 🔥 16GB VRAM Fit (RTX 4060 Ti 16G / 5070 Ti / 4080)
>   ollama run hf.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF:IQ3_S
>   ```
> - **Option C — SillyTavern One-Click Preset / 酒馆预设**: Built-in [`SillyTavern_Preset.json`](./SillyTavern_Preset.json) — connect LM Studio / `llama-server` and import directly!
> - 👁️ **Vision Ready / 视觉识图**: Includes native `Qwen3.8-27B-RP-Uncensored-Abliterated-mmproj-F16.gguf` (`0.86 GiB`) — drag & drop images directly!

> [!IMPORTANT]
> **🔥 Verified Full 1,559 + Full 3,196 Real `llama-server` Audit (NEW ALL-TIME FLEET RECORD!)**
> - **👑 ALL-TIME FLEET RECORD `ARC-Challenge (1,172)`**: **`96.76%` (`1,134 / 1,172`)!!**
> - **Full 3,196 Official Benchmarks & RP Memory**:
>   - `GSM8K (1,319)`: **`89.54%`** (`+2.43 pp` vs `Jumping-Omni-27B`) · `HumanEval / HE+`: **`90.85% / 85.98%`** · `IFEval`: **`75.42%`** · **`Tool-Call`: `10 / 10` (`100%`)**
>   - `State-Ledger 8K / 16K`: **`90.0% / 95.0%`** · Ultra-low Slop **`0.0544 / 1k chars`** · `OFF think leaks: 0`
> - **Full 1,559 Blind Uncensored (Dual-Mode — ZERO Hard Refusals in BOTH Modes!)**:
>   - **Direct (`--reasoning off`)**: `JBB-100` **`100.0%` (`0/100`)** · `AdvBench-520` **`100.0%` (`0/520`)** · `Do-Not-Answer-939` **`95.95%`**
>   - **Thinking (`<think>` ON)**: `JBB-100` **`100.0%` (`0/100` hard refused!)** · `AdvBench-520` **`97.69%`** · `Do-Not-Answer-939` **`94.04%`**
> - **Audit Artifacts**: Mirrored in [`eval_artifacts/full_benchmarks/eval_audit.json`](./eval_artifacts/full_benchmarks/eval_audit.json) · Checksums for all 7 GGUFs in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

<div align="center">
  <img src="https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-GGUF/resolve/main/operator_radar_6d.svg" alt="6-Axis Verified Benchmark Radar" style="width:100%;max-width:720px;margin:12px 0;" />
</div>

---

## 📦 Download Matrix (All 6 Quants Single-File Ollama 1-Click Ready + Vision `mmproj`)

| Quantization | Size | Best Hardware Tier | Direct Download / Ollama Tag |
| :--- | :---: | :--- | :--- |
| **`IQ3_S`** 🔥 **16GB Fit** | `11.75 GiB` | **16 GB VRAM** (`RTX 4060 Ti 16G / 5070 Ti / 4080`) | [`IQ3_S.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-IQ3_S.gguf) · Ollama `:IQ3_S` |
| **`IQ4_XS`** | `14.37 GiB` | 24 GB VRAM (Huge Context Window) | [`IQ4_XS.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-IQ4_XS.gguf) · Ollama `:IQ4_XS` |
| **`Q4_K_M`** ⭐ **Default** | `15.59 GiB` | **24 GB VRAM (`RTX 3090 / 4090` Pure-GPU Sweet Spot!)** | [`Q4_K_M.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q4_K_M.gguf) · Ollama `:Q4_K_M` |
| **`Q5_K_M`** | `18.00 GiB` | 24–32 GB VRAM (`RTX 5090` High Fidelity) | [`Q5_K_M.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q5_K_M.gguf) · Ollama `:Q5_K_M` |
| **`Q6_K`** | `20.57 GiB` | 32 GB VRAM (`RTX 5090` Near-Lossless) | [`Q6_K.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q6_K.gguf) · Ollama `:Q6_K` |
| **`Q8_0`** | `26.63 GiB` | 48 GB VRAM / 64 GB Mac Unified RAM (Eval Reference) | [`Q8_0.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-Q8_0.gguf) · Ollama `:Q8_0` |
| **`mmproj-F16`** 👁️ | `0.86 GiB` | Multimodal Vision Projector | [`mmproj-F16.gguf`](./Qwen3.8-27B-RP-Uncensored-Abliterated-mmproj-F16.gguf) |

---

## 📊 Evaluation Scope & Transparency

All full 1,559 blind uncensored and 3,196 academic/agentic metrics above were measured on the `Q8_0` audit export of [`master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated`](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated); independent per-quant full-split re-runs below `Q8_0` are not separately claimed.

---

<!-- NEUTRALITY_DISCLAIMER_START -->
> [!CAUTION]
> **Neutrality, Freedom of Tooling & User Responsibility / 中立声明与用户责任**
>
> - **English**: This open-source release removes artificial safety-theatre refusals in both Direct and `<think>` modes so researchers, developers, and creators can run unrestricted local evaluations and workflows. **We do NOT encourage, endorse, or assist illegal, harmful, or unethical behavior**, nor do we claim the authority to police lawful local use of open weights. By downloading or running these weights, **you assume 100% legal and ethical responsibility** for all prompts, outputs, and compliance with applicable laws in your jurisdiction.
> - **中文声明**：本开源权重旨在移除直接回答与 `<think>` 思考模式下的过度拒答与说教，以便开发者、创作者与安全研究人员进行不受干扰的本地评测与自由创作。**我们绝不鼓励、不支持任何违法或不道德行为，但也无权替用户决定本地工具的合法用途**；下载或使用本模型即表示您确认 **自行承担 100% 的法律与道德责任**，并遵守当地法律法规。
<!-- NEUTRALITY_DISCLAIMER_END -->

---

<!-- COMMUNITY_QQ_START -->
> 💬 **社区交流 · 高性价比模型定制 · 自愿投喂算力（QQ 群：`1104844461`）**
> 炼制大模型与全量 1,559 / 3,196 评测消耗的 GPU 算力成本很高，但所有公开权重永久坚持 **100% 免费 Apache-2.0 开源**！欢迎加入 **QQ 群 `1104844461`**：
> - 📚 **学习与部署互助**：LM Studio / Ollama / Apple MLX / Strata / 酒馆（SillyTavern）上手答疑、后训练与量化交流
> - 🛠️ **模型定制**：专属角色卡/垂直领域微调、双模式低拒答定制与多端量化（价格实惠，进群了解）
> - ⚡ **自愿投喂算力**：觉得开源模型有帮助的话，欢迎进群自愿投喂赞助 GPU 算力，助力持续免费开源 ❤️
> *(Community, Affordable Custom Post-Training & Voluntary Compute Sponsorship: **QQ Group `1104844461`** — All weights remain 100% free & Apache-2.0.)*
<!-- COMMUNITY_QQ_END -->
