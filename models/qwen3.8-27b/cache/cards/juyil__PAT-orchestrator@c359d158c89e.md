---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
---
The orchestrator of [PAT](https://lukelin-web.github.io/pat-website/) ([paper](https://arxiv.org/abs/2612.04896), [code](https://github.com/LukeLIN-web/PAT)).

```bash
vllm serve juyil/PAT-orchestrator --max-model-len 32768 --default-chat-template-kwargs '{"enable_thinking": false}'
```

## Citation

```bibtex
@misc{lin2026pat,
  title         = {{PAT}: A Local Physical Agent That Teaches Its Own {VLA}},
  author        = {Lin, Juyi and Ma, Siyuan and Qi, Yu and Luo, Jingwu and Yang, Xiaomeng and
                   Yang, Chence and Fang, Sen and Yuan, Geng and Wang, Yanzhi},
  year          = {2026},
  eprint        = {2612.04896},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.04896}
}
```
