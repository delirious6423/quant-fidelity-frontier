---
base_model: deepseek-ai/DeepSeek-V4.1-Flash
license: mit
library_name: hftrainer
pipeline_tag: image-text-to-text
---

# DeepSeek-V4.1-Flash for HFTrainer

This directory contains the native autoregressive base checkpoint prepared from
the [upstream release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6).
The upstream weights are under `weights/`. The root configuration selects the
HFTrainer implementation and the tokenizer and processor assets are local.
The original license accompanies the weights in `LICENSE`.

From a checkout of HFTrainer, use the downloaded directory for generation or
full fine-tuning on the pinned public data.

```bash
python tools/infer.py --model /path/to/downloaded-checkpoint --device cuda --seed 42 --prompt "The capital of France is" --max-new-tokens 4
python tools/run_public_demo.py deepseek_v41 --checkpoint /path/to/downloaded-checkpoint
```

See the [HFTrainer model card](https://github.com/ZeyuLing/HFTrainer/blob/main/docs/en/models/deepseek_v41.md)
for hardware requirements, image inputs, LoRA, evaluation and dataset attribution.
