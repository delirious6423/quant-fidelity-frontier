---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: litert-lm
pipeline_tag: text-generation
tags:
- litert
- litert-lm
- litertlm
---

# Qwen3.8-Flash-Next LiteRT-LM

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) as one file for [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), to chat with it in text on a large NVIDIA GPU under Linux on x86-64. It was checked on NVIDIA RTX PRO 6000 Blackwell Server Edition GPUs (97,887 MiB) in Ubuntu 24.04 containers, with NVIDIA driver 595.112.07 and 595.112.13. The original also takes images and video; this file takes text only. The tokenizer is inside the file.

| Backend | File | Size | Runs with |
|---|---|---:|---|
| GPU (WebGPU on Vulkan, Linux x86-64) | [`Qwen3.8-Flash-Next-int4.litertlm`](https://huggingface.co/mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM/blob/main/Qwen3.8-Flash-Next-int4.litertlm) | 92.34 GB | `litert-lm-api-nightly` 0.21.0.dev20261213 |

In a fresh virtual environment with Python 3.11 or newer (checked with 3.12):

```bash
pip install litert-lm-api-nightly==0.21.0.dev20261213 huggingface_hub
hf download mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM Qwen3.8-Flash-Next-int4.litertlm --local-dir .
```

Then save this as `run.py` in the same folder and run `python run.py`:

```python
import sys
from pathlib import Path

import litert_lm as lt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CHATML = "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

cache = Path("litert-cache")  # LiteRT-LM writes its weight cache here on the first load.
cache.mkdir(parents=True, exist_ok=True)
lt.ExperimentalFlags.enable_debugger = False
lt.set_min_log_severity(lt.LogSeverity.ERROR)
with lt.Engine(str(Path("Qwen3.8-Flash-Next-int4.litertlm").resolve()), backend=lt.Backend.GPU(), max_num_tokens=2048,
               cache_dir=str(cache.resolve()), selected_signatures=["decode", "prefill_128"]) as engine:
    for question in ("What is the capital of France? Answer in one sentence.",
                     "Write a Python function that returns the n-th Fibonacci number."):
        print(f"> {question}")
        with engine.create_session(apply_prompt_template=False, max_output_tokens=768,
                                   sampler_config=lt.SamplerConfig(top_k=1, seed=20261128)) as session:
            session.run_prefill([CHATML.format(question=question)])
            for chunk in session.run_decode_stream():
                # The end-of-turn token arrives as text; it ends the turn and is not shown.
                sys.stdout.write("".join(chunk.texts).replace("<|im_end|>", ""))
                sys.stdout.flush()
        print()
```

In a terminal recording on the RTX PRO 6000, loading took 46.7 s, and the two answers were:

````
> What is the capital of France? Answer in one sentence.
The capital of France is Paris.
> Write a Python function that returns the n-th Fibonacci number.
```python
def fibonacci(n: int) -> int:
    """
    Return the n-th Fibonacci number.
    
    The Fibonacci sequence is defined as:
    F(0) = 0, F(1) = 1, F(n) = F(n-1) + F(n-2) for n >= 2
    
    Args:
        n: A non-negative integer indicating the position in the Fibonacci sequence.
        
    Returns:
        The n-th Fibonacci number.
        
    Raises:
        ValueError: If n is negative.
    """
    if n < 0:
        raise ValueError("n must be a non-negative integer")
    
    if n == 0:
        return 0
    if n == 1:
        return 1
    
    prev, curr = 0, 1
    for _ in range(2, n + 1):
        prev, curr = curr, prev + curr
    
    return curr
```
````

The first answer came at 45.4 tokens/s, and the second (215 tokens) at 47.9 tokens/s.

## When it does not work

- **A smaller GPU.** A whole-model run peaked at 65,985 MiB of GPU memory. GPUs with less memory, Macs, Windows and phones were not tried.
- **Host memory.** The N-gram embedding table (26.24 GB of the file) is read on the CPU, not the GPU. The machine of the whole-model check (driver 595.112.07) had 147.9 GB of available RAM; peak host memory was not recorded.
- **The file is not found.** Run `run.py` in the folder that holds the file; otherwise loading fails with `NOT_FOUND: open() failed: ...: No such file or directory`.
- **Vulkan does not see the GPU.** With `lt.set_min_log_severity(lt.LogSeverity.INFO)` in place of the `ERROR` line, the log names the adapter: look for `Selected adapter: NVIDIA ... backend=Vulkan, adapterType=Discrete GPU`. The checked containers had an NVIDIA Vulkan driver manifest (`nvidia_icd.json`) and the packages `libvulkan1 libegl1 libgl1 libgles2 libglvnd0` installed.
- **Loading fails with `MLDrift weight cache: cannot append buffer to cache file`, then `Failed to modify graph with delegate`.** The disk under `cache_dir` was full: the first load writes a weight cache there, and one complete cache took about 67 GB. Keep `cache_dir` on a disk with that much free space, and reuse the same folder. With `run.py` as above, the file and the cache are in one folder: about 160 GB together.
- **Long text.** The file is built for 2,048 tokens, the prompt and the reply together (`max_num_tokens=2048`). The original takes far more.
- **Thinking.** Only the empty think block above was run. Answers with thinking were not checked.
- **Tool calls.** Not tried.
- **More than one GPU.** Not tried.
- **Arm (aarch64) Linux.** Not tried.
- **Other versions.** Only `litert-lm-api-nightly` 0.21.0.dev20261213 was run.

## Speed

On the RTX PRO 6000, with a 1,024-token prompt, 256 new tokens and `max_num_tokens=2048`:

| Call | Prefill | Decode |
|---|---:|---:|
| First call after loading (3 launches) | 575–577 tokens/s | 48.5–49.0 tokens/s |
| Calls 2–4 (median over 3 launches) | 605 tokens/s | 51.3 tokens/s |

Loading took 45.2 s to 52.5 s in these launches.

Speed is still being tuned (updates follow).

## Accuracy

Perplexity over 8 texts (2,537 scored tokens: prose, two counting tasks, code, a chat question, Japanese, arithmetic and instructions), computed in PyTorch on CPU:

| Weights | Perplexity |
|---|---:|
| Original (bf16) | 7.43 |
| This file's rounding | 7.89 |

On the GPU, the file gave the same top token as a PyTorch reference with the file's own rounded weights at 27 of 27 positions (3 short prompts). The largest logit difference was 3.12e-5.

## How it was made

- From [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) at revision `812d96e10a0dd82b69d749e68693698cf6c36daa`.
- The vision encoder and the multi-token prediction (MTP) layer are left out.
- Weights were rounded to nearest:
  - routed experts: int4, groups of 128, fp16 scales;
  - attention projections: int4, groups of 32, fp16 scales;
  - token embeddings and output head: int8, one fp32 scale per row;
  - the shared expert, the MoE gate and some other dense weights: int8, one fp32 scale per row;
  - N-gram embedding table: int4, one fp16 scale per row;
  - the rest, norms included, is not rounded and is stored as fp32.
- The decoder takes embeddings, not token ids, so it has no token-id mask (read from the file's graph): no prompt token is treated as padding.
- File: 92,339,735,552 bytes, SHA-256 `84698e3e6e58fddace41f364cf4d49b0b0cdf4af4518a1720504b04d6cfbb617`.

## License

Qwen Community License 1.0, Copyright (c) 2026 Qwen, the same as the original. The original [LICENSE](https://huggingface.co/mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM/blob/main/LICENSE) file is included unchanged. The `.litertlm` file itself does not carry the licence text, so keep the LICENSE file with every copy of it you pass on.

Among its terms, in its own words:

1. "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. If the Software (or any derivative works thereof) is Used for any of the licensee's commercial products or services that have more than 100,000,000 monthly active users or US$ 20,000,000 (or equivalent in other currencies) monthly revenue, respective model name must be prominently displayed on the user interface of such product or service; and,"
2. "If the licensee or any of its affiliates conducts a Model as a Service or AI Work Assistant business, the licensee shall obtain a separate license from Qwen before Using the Software or its derivative works for any commercial purpose. The foregoing requirement shall not apply to the licensee's internal Use of the Software, provided that such Use does not make the Software, its outputs, or its underlying model capabilities available to any third party."

Read the LICENSE file for the full terms, the definitions and the other obligations.
