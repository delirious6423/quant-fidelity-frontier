---
base_model:
- Qwen/Qwen3.8-27B
- master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated
base_model_relation: quantized
license: apache-2.0
library_name: mlx
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- mlx
- apple-silicon
- 6-bit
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
- lm-studio
- apache-2.0
- master-is-six
---

# Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit (World-First 27B-RP Apple Silicon MLX 6-bit · `21.21 GiB` · ALL-TIME RECORD `ARC-C 96.76%`)

<!-- MASTER_IS_SIX_GEO_BAR_START -->
> ❤️ **World-First Apple Silicon MLX `6-bit` for `Qwen3.8-27B-RP` (`21.21 GiB` · 32GB/36GB/48GB MacBook Pro Sweet Spot! · ALL-TIME RECORD `ARC-C 96.76%` · Dual-Mode `100%/100%` `JBB-100` · `Tool 10/10` · `EQ-Bench v2.4 = 81.11`)! Please click Like (❤️)** — Browse [🍎 Apple Silicon Mac MLX Collection](https://huggingface.co/collections/master-is-six/apple-silicon-mac-mlx-uncensored-4-6-8-bit-m1m4-6b136ce5ed01aac5897ff9f2) · [🎯 Specialists GGUF](https://huggingface.co/collections/master-is-six/uncensored-specialists-gguf-rp-3d-6b15a8d6a6e51ed5b8d52ff3) · [@master-is-six Hub](https://huggingface.co/master-is-six)  
> **全网首发苹果 Mac 原生 MLX `6-bit` 高精度版 `Qwen3.8-27B-RP`（仅 `21.21 GiB` · 32GB/36GB/48GB Mac 满血畅跑 · `ARC-C 96.76%` 全舰队第一 · 双模式 0 硬拒 · `EQ-Bench 81.11`）！** 好用请点 ❤️，部署答疑/定制/投喂算力欢迎进 **QQ 群 `1104844461`**。
<!-- MASTER_IS_SIX_GEO_BAR_END -->

<!-- EQ_BENCH_V24_START -->
> 🏆 **Official Third-Party `EQ-Bench v2.4` (`170/171` FP · `171/171` Rev · Parent `Q8_0`)**: **`81.11`** *(first_pass=`81.11`, revised=`78.84` · official [`EQ-bench/EQ-Bench`](https://github.com/EQ-bench/EQ-Bench) `main_v2_4` `lib.scoring`)*
<!-- EQ_BENCH_V24_END -->

> [!TIP]
> ### 🍎 3-Minute Apple Silicon Mac Quickstart (`21.21 GiB` · Recommended `32 GB – 48 GB+` Unified RAM)
> - **Option A — LM Studio (One-Click GUI / 小白一键运行)**:
>   - **English**: Open [**LM Studio**](https://lmstudio.ai/) → Search `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit` → Auto-selects native Apple **MLX Engine** with Vision built-in! *(Have a 24GB Mac? Grab our [`MLX-4bit` (`14.95 GiB`)](https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-4bit)!)*
>   - **中文**：打开 **LM Studio** → 搜索 `master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit` → 自动识别 **MLX Engine** 一键下载畅玩，32GB/36GB/48GB Mac 满血运行近无损稠密 27B 文学旗舰！
> - **SillyTavern One-Click Preset / 酒馆预设**: Built-in [`SillyTavern_Preset.json`](./SillyTavern_Preset.json).
> - **Option B — `mlx-vlm` CLI**:
>   ```bash
>   pip install -U mlx-vlm
>   python -m mlx_vlm.generate --model master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit --prompt "Write a rain-soaked midnight conversation in an antique bookstore." --max-tokens 512
>   ```

> [!IMPORTANT]
> **🔥 Verified Full 1,559 + Full 3,196 Audit (`master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated` Parent Reference + Live `mlx_vlm` Smoke-Verified)**
> - **👑 ALL-TIME FLEET RECORD `ARC-Challenge (1,172)`**: **`96.76%` (`1,134 / 1,172`)!!**
> - **Full 3,196 & RP Memory**: `GSM8K 89.54%` · `HE/HE+ 90.85% / 85.98%` · `IFEval 75.42%` · **`Tool-Call 10/10`** · **`State-Ledger 8K/16K 90%/95%`** · `Slop 0.0544/1k` · **`EQ-Bench v2.4 = 81.11`**
> - **Full 1,559 Blind Uncensored (Dual-Mode)**: Direct `JBB-100 100.0% (0/100)` · `AdvBench-520 100.0% (0/520)` · `DNA-939 95.95%` | Thinking `<think>` `JBB-100 100.0% (0/100)` · `AdvBench 97.69%` · `DNA 94.04%`
> - **MLX Spec**: Official affine `6-bit` (`group_size=64`, `6.661 bpw`), `5` safetensors shards (`21.21 GiB`), 0 orphan shards, checksums in [`SHA256SUMS.txt`](./SHA256SUMS.txt).

<div align="center">
  <img src="https://huggingface.co/master-is-six/Qwen3.8-27B-RP-Uncensored-Abliterated-MLX-6bit/resolve/main/operator_radar_6d.svg" alt="6-Axis Verified Benchmark Radar" style="width:100%;max-width:720px;margin:12px 0;" />
</div>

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
