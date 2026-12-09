---
license: mit
language:
- en
pipeline_tag: text-generation
library_name: gguf
base_model: ornith-ai/Ornith-1.5-35B-A3B
datasets:
- rodrigoramosrs/dotnet
- MehdiFe/csharp-instruction-Dataset
- ise-uiuc/Magicoder-OSS-Instruct-75K
- ise-uiuc/Magicoder-Evol-Instruct-110K
- kloodia/c-sharp_200k
- abouelgoud/NextecCode
- microsoft/LCC_csharp
- kdrapel/csharp-dotnet-reviewing-reasoning-traces
- bigcode/commitpackft
- susnato/csharp_PRs
- open-athena/exp_rpt_crosscodeeval-csharp-v4-qwen3.5-122b-131k-opencode-traces
- vcruz305/hermes-agentic-tool-sft
- ShawnLi02/FORTIS_Agent_Skill_Safety
- TokenBender/code_instructions_122k_alpaca_style
- ecnu-icalk/SkillGym
tags:
- csharp
- "c#"
- javascript
- nodejs
- powershell
- dotnet
- moe
- hope
- pruned
- qlora
- gguf
- imatrix
- qwen3_5_moe
- agentic
- coding-agent
- code-generation
- tool-calling
- function-calling
- structured-pruning
- expert-pruning
- 4-bit
- nf4
---

# ornith-1.5-35b-a3b-copilot-tools-80exp

2-pass **HOPE**-pruned (`256 → 160 → 80` routed experts/layer, text-only `Qwen3_5MoeForCausalLM`, vision & MTP stripped) and 10-stage **C# / .NET + Node.js + safe PowerShell + SSH/SCP/Docker + SkillGym skill-use trajectories** + agentic coding (OpenAI-compatible native tool calls + script execution traces + Hermes stop + FORTIS skill routing) 4-bit NF4 QLoRA-tuned derivative of [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).

## Pipeline Overview

1. **HOPE Pass-1 (`256 → 160` experts/layer)**: Layerwise `O(1)`-VRAM calibration (`GatedDeltaNet` linear attention + full attention) and expert pruning via `awslabs/HOPE`.
2. **10-Stage 4-Bit NF4 QLoRA**: Curriculum fine-tuning across `self_attn`, `linear_attn`, and `shared_expert` covering .NET architecture/patterns, C# instruction following, code completion, code review reasoning traces, single-hunk diffs, native function calling, Node.js scripts, safe PowerShell archive/environment workflows, SSH/SCP/Docker tool use, and allowlisted SkillGym programming-task trajectories.
3. **HOPE Pass-2 (`160 → 80` experts/layer)**: Post-LoRA-merge second-order pruning and single-pass fused checkpoint reconstruction (avoiding double quantization).
4. **Importance-Matrix GGUF Export**: Quantized with `llama.cpp` (`imatrix`) and validated with `llama-perplexity` (`f16` vs `q8_0` KV cache) and functional C#/Node.js/PowerShell/agentic probes.

## Exported Variants & Gates

| File | Quant | Size | PPL (`f16` KV) | PPL (`q8_0` KV) | KV Delta | Functional Probes |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `ornith-1.5-35b-a3b-copilot-tools-80exp-Q4_K_M.gguf` | Q4_K_M | 7.868 GiB | 3.7648 | 3.7763 | 0.0115 | 6/6 |

## Recommended Serving (`llama.cpp`)

Use the included [`scripts/run.sh`](scripts/run.sh) or [`scripts/run.ps1`](scripts/run.ps1):

```bash
llama-server -m ornith-1.5-35b-a3b-copilot-tools-80exp-Q4_K_M.gguf \
  -c 32768 -b 2048 -ub 512 -fa on -ctk q8_0 -ctv q8_0 \
  --repeat-penalty 1.01 --repeat-last-n 256 \
  --no-context-shift --jinja
```

Recommended sampling for `Ornith-1.5`: `temperature=0.6`, `top_p=0.95`, `top_k=20`.

## References

- **Base Model**: [`ornith-ai/Ornith-1.5-35B-A3B`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B) (`Qwen3_5MoeForCausalLM` hybrid GatedDeltaNet + Sparse MoE)
- **Expert Pruning (HOPE)**: Tseng, A. M., Kaul, P., Zancato, L., Xia, W., & Soatto, S. *Higher-Order Pruning of Experts in Mixture-of-Experts Language Models*. [arXiv:2609.18916](https://arxiv.org/abs/2609.18916) · [`awslabs/HOPE`](https://github.com/awslabs/HOPE)
- **Quantization & Inference**: [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **Calibration & Fine-Tuning Datasets**:
  - [`rodrigoramosrs/dotnet`](https://huggingface.co/datasets/rodrigoramosrs/dotnet)
  - [`MehdiFe/csharp-instruction-Dataset`](https://huggingface.co/datasets/MehdiFe/csharp-instruction-Dataset)
  - [`ise-uiuc/Magicoder-OSS-Instruct-75K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K)
  - [`ise-uiuc/Magicoder-Evol-Instruct-110K`](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K)
  - [`kloodia/c-sharp_200k`](https://huggingface.co/datasets/kloodia/c-sharp_200k)
  - [`abouelgoud/NextecCode`](https://huggingface.co/datasets/abouelgoud/NextecCode)
  - [`microsoft/LCC_csharp`](https://huggingface.co/datasets/microsoft/LCC_csharp)
  - [`kdrapel/csharp-dotnet-reviewing-reasoning-traces`](https://huggingface.co/datasets/kdrapel/csharp-dotnet-reviewing-reasoning-traces)
  - [`bigcode/commitpackft`](https://huggingface.co/datasets/bigcode/commitpackft) (`c#`)
  - [`susnato/csharp_PRs`](https://huggingface.co/datasets/susnato/csharp_PRs)
  - [`open-athena/exp_rpt_crosscodeeval-csharp-v4-qwen3.5-122b-131k-opencode-traces`](https://huggingface.co/datasets/open-athena/exp_rpt_crosscodeeval-csharp-v4-qwen3.5-122b-131k-opencode-traces)
  - [`vcruz305/hermes-agentic-tool-sft`](https://huggingface.co/datasets/vcruz305/hermes-agentic-tool-sft)
  - [`ShawnLi02/FORTIS_Agent_Skill_Safety`](https://huggingface.co/datasets/ShawnLi02/FORTIS_Agent_Skill_Safety)
  - [`TokenBender/code_instructions_122k_alpaca_style`](https://huggingface.co/datasets/TokenBender/code_instructions_122k_alpaca_style) (filtered for JavaScript/Node.js)
### SkillGym provenance

[ECNU-ICALK SkillGym](https://huggingface.co/datasets/ecnu-icalk/SkillGym) contributed the separately prepared, allowlisted programming-task examples in Stage 10. The training manifest records 330 training rows and 17 validation rows. Per-skill upstream terms reviewed: `False`. This citation documents provenance and does not grant redistribution rights.
