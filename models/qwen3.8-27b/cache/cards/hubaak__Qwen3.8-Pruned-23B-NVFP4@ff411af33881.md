---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen3.8-27B
tags:
- qwen3_8
- experimental
- pruned
- nvfp4
- custom_code
- vllm
---

# Qwen3.8-Pruned-23B-NVFP4

**Qwen3.8-Pruned-23B-NVFP4** is an experimental, structurally pruned version of
[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for text generation.
It retains all 64 decoder layers and uses a mix of NVFP4 and FP8 weights.

| Property | Value |
| --- | --- |
| Text parameters | 22.62 billion, including the output head |
| Weight files | 3 Safetensors shards totaling 19.51 GB (18.17 GiB) |
| Precision | NVFP4 for the MLPs and output head, FP8 for the main attention projections |
| Tested use | Text generation with Transformers and local chat serving with vLLM |

The 23B label rounds the text parameter count. It excludes the vision encoder and auxiliary
prediction weights. The download includes those weights. Only text inference has been tested.

## Did the pelican survive pruning?

We gave both **FP8** models the same prompt in Chinese.

> 画一个尽可能精美的自行车骑鹈鹕html动画

In English, that’s “Create an HTML animation of a bicycle riding a pelican.
Make it as beautiful as possible.”

Here’s a frame from each animation. The [PPL comparison](#evaluation-and-limitations)
below uses NVFP4.

| Original 27B · FP8 | Pruned 23B · FP8 |
| :---: | :---: |
| ![Pelican in daylight](./assets/27b-day.png) | ![Pelican at night](./assets/23b-night.png) |

The pruned model’s take is a little abstract, but hey, at least it’s still watchable.
I haven’t tested this model much on other tasks yet, but judging by that pelican,
I bet it writes some pretty "creative" code, too.

## Quick start

The examples below use CUDA kernels for NVFP4 and FP8. We tested them on Linux with
Python 3.12, PyTorch `2.14.0+cu130` and a CUDA 13-compatible driver.
The first run may take longer while the kernels compile.

```bash
python -m pip install 'torch==2.14.0' 'transformers==5.25.1' 'flashinfer-python[cu13]==0.7.6.post1'
```

Download the complete repository with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/download).
Keep the tokenizer, weights and Python files together.

```bash
hf download hubaak/Qwen3.8-Pruned-23B-NVFP4 --local-dir ./Qwen3.8-Pruned-23B-NVFP4
cd ./Qwen3.8-Pruned-23B-NVFP4
```

Run the remaining examples from the downloaded directory. **Review the bundled code before
running it.** The layers have different widths, so Transformers uses the custom loader in
[modeling_pruned.py](./modeling_pruned.py). A standard loader that assumes a single width
can fail with a tensor shape mismatch.

```bash
python example.py "Why does the Moon have phases? Answer in two sentences."
```

[example.py](./example.py) accepts a quoted prompt or runs a default example with no arguments.
It uses greedy decoding with thinking disabled.

## Transformers

This example reads the local files. `trust_remote_code=True` allows Transformers to run the
bundled Python loader. Move the model to CUDA without casting the packed weights or applying
another quantizer.

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = str(Path.cwd())
tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    path,
    local_files_only=True,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).to("cuda").eval()

messages = [{"role": "user", "content": "Why does the Moon have phases? Answer in two sentences."}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
answer = output[0, inputs.input_ids.shape[1] :]
print(tokenizer.decode(answer, skip_special_tokens=True))
```

## Local chat API with vLLM

Stop the Transformers process first to free GPU memory. Use [serve.sh](./serve.sh) to start
vLLM with the [worker extension](./qwen38_widths.py) that reads each layer's width from
[config.json](./config.json). The extension runs inside the worker process and depends on
vLLM 0.35.0 internals. Other versions may require changes.

```bash
python -m pip install 'vllm==0.35.0'
bash serve.sh
```

The server listens on `127.0.0.1:8000` and handles one sequence at a time. The default
8,192-token limit includes the prompt and the reply. The script defaults to using 50% of
GPU memory. Adjust this fraction to fit the weights, KV cache and runtime. For example,
`bash serve.sh --gpu-memory-utilization 0.80` raises the budget to 80%.

Once the server is ready, send a request from another terminal.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "Qwen3.8-Pruned-23B-NVFP4",
        "messages": [{"role": "user", "content": "Explain a lunar eclipse in one sentence."}],
        "chat_template_kwargs": {"enable_thinking": false},
        "temperature": 0,
        "max_tokens": 128
    }'
```

Use `curl -sS http://127.0.0.1:8000/v1/models` to check the served model ID.
Press Ctrl+C in the server terminal to stop it.

## Evaluation and limitations

We compared this 23B checkpoint with the original
[Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) using the same
reference decoder and the same held-out token positions. Lower perplexity (PPL) is better.
Change is relative to the original 27B model, calculated before rounding.

| Evaluation set | Scored text | Tokens | Original 27B PPL | Pruned 23B PPL | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| Drafter | Full text | 221,065 | 2.00373 | 2.19275 | +9.43% |
| WikiText-2 | Full text | 21,300 | 5.90951 | 6.37645 | +7.90% |
| SmolTalk2 | Full text | 22,282 | 3.13414 | 3.23557 | +3.24% |
| WebDev | Full text | 21,250 | 63.79480 | 76.70532 | +20.24% |
| Drafter | Response | 189,218 | 1.29995 | 1.43939 | +10.73% |
| SmolTalk2 | Response | 7,890 | 1.97857 | 2.00603 | +1.39% |

The full-text scores cover 285,897 next-token predictions per model. The response rows
use a subset of those positions. For SmolTalk2, response PPL covers only the final reply
in each conversation. The WebDev sample contains only Chinese prompts.

See [validation.json](./validation.json) for the 23B export checks. Inference engines
can produce different numerical results.

This checkpoint is intended for experimentation. It can produce incorrect answers or code
and may lose capabilities present in the original model. Test it on your own workload before
relying on it. Image inputs, video inputs and long-context quality remain unverified.

## Credits and license

This release builds on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and
[NVIDIA's NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4).
See [upstream credits](./UPSTREAM.md) and the [Apache 2.0 license](./LICENSE).
