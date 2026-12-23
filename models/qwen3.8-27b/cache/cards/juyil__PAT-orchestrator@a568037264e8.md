---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
---
The orchestrator of [PAT](https://lukelin-web.github.io/pat-website/) ([paper](https://arxiv.org/abs/2612.04896), [code](https://github.com/LukeLIN-web/PAT)).

```bash
vllm serve juyil/PAT-orchestrator --max-model-len 32768 --default-chat-template-kwargs '{"enable_thinking": false}'
```
