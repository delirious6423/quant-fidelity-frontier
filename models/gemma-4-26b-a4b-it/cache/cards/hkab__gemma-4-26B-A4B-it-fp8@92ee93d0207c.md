---
language: en
license: gemma
pipeline_tag: text-generation
tags:
  - transformers
  - vllm
  - gemma4
  - multimodal
  - function-calling
  - fp8
  - quantization
  - llm-compressor
base_model: google/gemma-4-26B-A4B-it
---

# Gemma 4 26B-A4B IT (FP8)

Gemma 4 26B-A4B instruct-tuned model, quantized to **FP8** with
[llm-compressor](https://github.com/vllm-project/llm-compressor) and shipped
with a **fixed chat template** that no longer leaks thinking tokens.
~26 GB on disk (15 safetensors shards of ~2 GB).

## What changed vs the base model

### 1. FP8 quantization (llm-compressor `oneshot`, scheme `FP8_DYNAMIC`)

Weights are quantized to static FP8 (e4m3, per-channel) and input activations
are quantized dynamically (per-token) at inference time. `lm_head`,
embeddings, MoE routers and the vision tower are kept in BF16. The
llm-compressor recipe is included in this repo as `recipe.yaml`.
Core export code (extracted from the internal quantization pipeline,
`quantize_gemma_fp8.sh` -> `quantize_gemma_26b_a4b.py`):

```python
import torch
from transformers import AutoProcessor, Gemma4ForConditionalGeneration
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

model = Gemma4ForConditionalGeneration.from_pretrained(
    model_path, torch_dtype=torch.bfloat16, device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_path)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="FP8_DYNAMIC",
    ignore=[
        "lm_head",
        "re:.*embed.*",
        "re:.*router",
        "re:.*vision_tower.*",
    ],
)
oneshot(model=model, recipe=recipe)

# Workaround: vLLM model_arch_config_convertor reads the global head_dim.
model.config.text_config.allow_global_per_layer_attribute_access = True

model.save_pretrained(save_dir, max_shard_size="2GB")
processor.save_pretrained(save_dir)
```

Run inside the vLLM 0.25.0 / CUDA 12.9 container (2 GPUs, Python 3.12):

```bash
sbatch quantize_gemma_fp8.sh <BF16_MODEL_PATH> [<FP8_SAVE_DIR>]
```

### 2. Chat template — no more leaking thinking tokens

The template in `chat_template.jinja` (loaded automatically by
transformers and vLLM) takes `enable_thinking` (default `false`) and
`preserve_thinking` (default `false`).

When thinking is **disabled** (the serving default), the template injects an
**empty thought channel** (`<|channel>thought\n<channel|>`) in the prompt
itself - at the start of every model turn and right after every tool
response - so the model starts generating the final answer directly instead
of emitting the thought-channel transition itself. Previously that
self-emitted transition leaked junk prefixes into the answer
(`thought`, `thought\nthought`, `| `, `<\channel>thought`, ...).

- `enable_thinking=false` (default): no thinking; answers start immediately,
  safe for tool-calling loops (assistant `tool_calls` + `role:tool` responses
  and legacy `tool_responses` both supported).
- `enable_thinking=true`: system turn carries `<|think|>`; the model reasons
  inside the thought channel before answering.
- `preserve_thinking=true`: keeps historical reasoning channels in the prompt
  instead of stripping them.

## Usage

```python
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained("hkab/gemma-4-26B-A4B-it-fp8")

prompt = processor.apply_chat_template(
    messages,                       # list of chat messages (system/user/assistant/tool)
    tools=tools,                    # optional OpenAI-style tool definitions
    add_generation_prompt=True,
    tokenize=False,
    enable_thinking=False,          # default; pass True to reason out loud
)
```

vLLM (OpenAI-compatible server):

```bash
vllm serve hkab/gemma-4-26B-A4B-it-fp8 --enable-auto-tool-choice --tool-call-parser <parser>
# and/or: chat_template_kwargs={"enable_thinking": false}
```

## Requirements

* transformers >= 5.x with `Gemma4ForConditionalGeneration`
* vLLM >= 0.25 (FP8_DYNAMIC runtime support)
