---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
---
# PAT orchestrator · 27B FP8

A Moxin robotics release by [Juyi Lin and collaborators](https://huggingface.co/juyil/PAT-orchestrator). Moxin updated the serving instructions and companion links in this card. See the [source revision and checksums](https://huggingface.co/moxin-org/PAT-orchestrator/blob/main/MOXIN_RELEASE.md) and [Apache 2.0 license](https://huggingface.co/moxin-org/PAT-orchestrator/blob/main/LICENSE).

This vision-language planner breaks a task into subtasks for the separate π0.5 executor. It is the orchestrator of [PAT](https://lukelin-web.github.io/pat-website/) ([paper](https://arxiv.org/abs/2612.04896), [code](https://github.com/LukeLIN-web/PAT)).

## Serve the planner with vLLM

```bash
vllm serve moxin-org/PAT-orchestrator --max-model-len 32768 --default-chat-template-kwargs '{"enable_thinking": false}'
```

## Companion releases

- [GGUF planner](https://huggingface.co/juyil/PAT-orchestrator-GGUF)
- [π0.5 executor](https://huggingface.co/juyil/PAT-pi05)
- [Executor training data](https://huggingface.co/datasets/juyil/PAT-pi05-data)

Check each companion repository for its terms of use.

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
