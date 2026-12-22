---
library_name: mlx
license: other
license_name: lfm1.0
license_link: LICENSE
language:
- en
- ar
- zh
- fr
- de
- ja
- ko
- es
- pt
- it
pipeline_tag: text-generation
tags:
- liquid
- lfm2.5
- edge
- moe
- mlx
- basalt
- apple-silicon
base_model: LiquidAI/LFM2.5-24B-A2B
---

<!-- basalt-launch-buttons:start -->
<p align="center">
  <a href="https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat"><img src="https://img.shields.io/badge/%E2%96%B6_%D0%97%D0%B0%D0%BF%D1%83%D1%81%D1%82%D0%B8%D1%82%D1%8C_%D1%87%D0%B5%D1%80%D0%B5%D0%B7_Basalt-Apple_Silicon_MLX-0A84FF?style=for-the-badge&logo=apple&logoColor=white" alt="Запустить через Basalt"></a>
  <a href="https://goodmai-run-with-basalt.static.hf.space/?model=goodmai%2FLFM2.5-24B-A2B-MLX-4bit&role=chat&lang=en"><img src="https://img.shields.io/badge/%E2%96%B6_Run_with_Basalt-macOS_App_%26_CLI-111111?style=for-the-badge&logo=swift&logoColor=F05138" alt="Run with Basalt"></a>
  <a href="https://bas-alt.vercel.app"><img src="https://img.shields.io/badge/Website-bas--alt.vercel.app-FF5E36?style=for-the-badge" alt="bas-alt.vercel.app"></a>
  <a href="https://github.com/goodmai/basalt/releases/tag/v0.11.0"><img src="https://img.shields.io/badge/Basalt-v0.11.0-0A84FF?style=for-the-badge&logo=github&logoColor=white" alt="Basalt v0.11.0"></a>
</p>

> **⚡ Запустить в [Basalt v0.11.0](https://github.com/goodmai/basalt/releases/tag/v0.11.0) · [bas-alt.vercel.app](https://bas-alt.vercel.app) (macOS 27+ · Swift 6.4 · Apple Silicon, без Python) · Upstream source: [`LiquidAI/LFM2.5-24B-A2B-MLX-4bit`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit):**
> ```bash
> basalt serve --model goodmai/LFM2.5-24B-A2B-MLX-4bit --rest
> ```
<!-- basalt-launch-buttons:end -->

<div align="center">
  <img
    src="https://cdn-uploads.huggingface.co/production/uploads/61b8e2ba285851687028d395/2b08LKpev0DNEk6DlnWkY.png"
    alt="Liquid AI"
    style="width: 100%; max-width: 100%; height: auto; display: inline-block; margin-bottom: 0.5em; margin-top: 0.5em;"
  />
  <div style="display: flex; justify-content: center; gap: 0.5em; margin-bottom: 1em;">
    <a href="https://playground.liquid.ai/"><strong>Try LFM</strong></a> •
    <a href="https://docs.liquid.ai/lfm/getting-started/welcome"><strong>Docs</strong></a> •
    <a href="https://discord.com/invite/liquid-ai"><strong>Discord</strong></a>
  </div>
</div>

# LiquidAI/LFM2.5-24B-A2B-MLX-4bit

This model [LiquidAI/LFM2.5-24B-A2B-MLX-4bit](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) was converted to MLX format from [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) using mlx-lm version **0.32.0**.

## About this quantization

Quantized to 4 bits per weight (group size 64, affine mode). Token embedding (tied to the output head) kept at 6 bits. MoE routing gates kept unquantized in float32.

For base model details, capabilities, and recommended generation settings, see the [original model card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B).

## Use with mlx

Requires mlx-lm 0.32.0 or later. Earlier versions load the model but route the experts incorrectly.

```bash
pip install -U "mlx-lm>=0.32.0"
```

```python
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler, make_logits_processors

model, tokenizer = load("LiquidAI/LFM2.5-24B-A2B-MLX-4bit")

prompt = "What is C. elegans?"

if tokenizer.chat_template is not None:
    messages = [{"role": "user", "content": prompt}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True
    )

sampler = make_sampler(temp=0.1, top_k=50)
logits_processors = make_logits_processors(repetition_penalty=1.05)

response = generate(
    model, tokenizer, prompt=prompt, max_tokens=4096,
    sampler=sampler, logits_processors=logits_processors,
    verbose=True,
)
```

### Chat Template

LFM2.5 uses a ChatML-like format. See the [Chat Template documentation](https://docs.liquid.ai/lfm/key-concepts/chat-template) for details. Example:

```
<|startoftext|><|im_start|>system
You are a helpful assistant trained by Liquid AI.<|im_end|>
<|im_start|>user
What is C. elegans?<|im_end|>
<|im_start|>assistant
<think>
```

Because LFM2.5-24B-A2B is a reasoning model, assistant turns contain an explicit chain of thought before the final answer. `tokenizer.apply_chat_template()` formats messages automatically.

### Tool Use

LFM2.5 supports function calling. Pass tools to `tokenizer.apply_chat_template(..., tools=...)`. See the [Tool Use documentation](https://docs.liquid.ai/lfm/key-concepts/tool-use) for the full guide.

## License

LFM Open License v1.0 — see the [LICENSE](LICENSE) file or the [original model card](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) for terms.

## Citation

```bibtex
@article{liquidAI202624BA2B,
  author  = {Liquid AI},
  title   = {LFM2.5-24B-A2B: Built for Fast On-Device Agents},
  journal = {Liquid AI Blog},
  year    = {2026},
  note    = {www.liquid.ai/blog/lfm2-5-24b-a2b},
}
```

```bibtex
@article{liquidai2025lfm2,
  title   = {LFM2 Technical Report},
  author  = {Liquid AI},
  journal = {arXiv preprint arXiv:2511.23404},
  year    = {2025}
}
```

<!-- basalt-agent-index:start -->
### Run with Basalt (Apple Silicon, Swift 6.4 / MLX)

```bash
basalt serve --model goodmai/LFM2.5-24B-A2B-MLX-4bit --rest
```

Speaks local OpenAI (`/v1/*`), Anthropic (`/v1/messages`), and MCP (`basalt serve --mcp`). Note: each model repository carries its own weights license.

- [Basalt v0.23.0 (GitHub)](https://github.com/goodmai/basalt/releases/tag/v0.23.0) · [Agent Index (`llms.txt`)](https://bas-alt.vercel.app/llms.txt) · [ModelScope Index (`goodmai/Basalt`)](https://www.modelscope.ai/models/goodmai/Basalt) · [1-Click Launcher](https://goodmai-run-with-basalt.static.hf.space/)
<!-- basalt-agent-index:end -->
