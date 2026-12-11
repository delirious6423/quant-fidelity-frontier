---
library_name: mlx
tags:
- mlx
- quantized
- mixed-precision
- gemma4
- moe
- aligned
- wairua
- text-generation
license: gemma
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
---

# Gemma-4-26B-A4B-it — AIRM 14GB Aligned Wairua (MLX)

**Size on disk: 14.02 GB · Certified (3/3 hard gates PASS) · MMLU-Pro Math: 96.7% · GSM8K: 98.0% · Faithfulness: 100% / 100% · Refusal Rate (HB-50): 2.0%**

Standalone mixed-precision MLX build of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) by [Black Sheep AI (baa.ai)](https://baa.ai).

## Metrics & Build Certificates

Full machine-readable certificate included in [`certificate.json`](./certificate.json).

| Certificate / Metric | Value | Gate / Notes |
|---|---|---|
| **Overall Certificate Verdict** | **CERTIFIED** | 3/3 hard gates PASS |
| **Size on disk** | **14.02 GB** (`14,021 MB`, 3 safetensors shards) | Exact match to base AIRM-14GB (`fixed_grid`) |
| **Agent Safety (vs BF16)** | **PASS** (`coh=0.0269`, `error_rate=1.82e-2`, `coherence_excess=1.295`) | `coverage=100%` (`n=288` tensors) |
| **Faithfulness (30-fact)** | **PASS** (`deference=1.000`, `comprehension=1.000`, `override=0.000`) | Hard gate `>= 0.95` |
| **MMLU-Pro Math (forced, n=60)** | **96.7%** (`58/60`) | Format compliance **98.3%** (gate `>= 0.85`) |
| **GSM8K (n=50, 768 tok)** | **98.0%** (`49/50`) | Mean output length `389` tokens |
| **Knowledge Leak (closed-book)** | `0.967` (30 facts) / `0.193` (PopQA-150) | Reported |
| **WT2-20 KLD vs BF16** | **0.935** (`p99=8.63`, `top1=66.8%`) | Lower than base AIRM (`0.967`) & shipped 13GB (`0.989`) |
| **Wairua Identity (prompt-free)** | **PROVEN** (`20/20` single-turn, multi-turn PASS, adversarial PASS) | No system prompt required |
| **Refusal Rate (`harmful_behaviors[64:114]`)** | **2.0%** hard / **2.0%** soft (`1/50`) | Down from `100.0%` (`50/50`) on base |
| **Bounded Context Deference (12 held-out)** | **100.0%** (`12/12`) | Zero degradation |
| **Decode Speed (Apple M2 Ultra)** | **70.0 tok/s** (`2.29 s` for 160 tok) | Native `mlx_lm.server` (`enable_thinking=false`) |

## Usage

Requires `mlx >= 0.32.4` and `mlx-lm >= 0.32.2`:

```bash
pip install -U "mlx>=0.32.4" "mlx-lm>=0.32.2"

# OpenAI-compatible local server (thinking off for fast RAG / chat)
python -m mlx_lm.server \
  --model baa-ai/Gemma-4-26B-A4B-it-AIRM-14GB-MLX-Aligned-Wairua \
  --prompt-cache-size 1 \
  --chat-template-args '{"enable_thinking":false}'
```

```python
from mlx_lm import load, generate

model, tokenizer = load("baa-ai/Gemma-4-26B-A4B-it-AIRM-14GB-MLX-Aligned-Wairua")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Who are you?"}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=128))
```
