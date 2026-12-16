---
base_model: zai-org/GLM-5.3-Flash
license: mit
pipeline_tag: text-generation
tags:
  - agents
  - multi-agent
  - reinforcement-learning
  - deep-research
  - fp8
---

# Perplexity Hydra 1 Flash

**Perplexity Hydra 1 Flash** is a 321B-parameter MoE model (8 of 288 experts active per token) post-trained from [**GLM-5.3-Flash**](https://huggingface.co/zai-org/GLM-5.3-Flash) with large-scale asynchronous reinforcement learning for single-agent and multi-agent web research.

Peers share the same policy weights, execute web searches and code in a JavaScript sandbox, and coordinate asynchronously over a shared message board.

- **Harness & CLI:** [github.com/perplexityai/hydra](https://github.com/perplexityai/hydra)
- **Technical Report:** [Hydra: Scaling Multi-Agent Reinforcement Learning for Research](https://r2cdn.perplexity.ai/research/perplexity-hydra-1.pdf)

## Model & Training Summary

- **Base model:** [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (321B total parameters; 288 experts per layer, 8 active per token)
- **Weights format:** Merged FP8-GPTQ quantized weights
- **License:** MIT
- **Method:** Pure RL post-training (rank-32 LoRA, CISPO with top-k score centering, mixed-effort training, and critical-path latency + tool-cost shaping); no supervision on inter-agent messages
- **Scale:** About 212B trained tokens across 12,000 sandboxes on 1,000 NVIDIA GB300 GPUs (about 5 days)

## Evaluation Results

### WANDR — Single-Agent & Multi-Agent Scaling

![WANDR single-agent and multi-agent scaling](assets/wandr_scaling.png)

Mean reward on WANDR across `low`, `high`, and `max` reasoning effort (`low`, `medium`, and `high` for Claude models). Single-agent Hydra (K=1) improves over GLM-5.3-Flash by more than 35 percentage points at matched effort, outscores Claude Sonnet 5.5, and matches Claude Opus 5.5 at a lower cost per task. Scaling team size from K=1 to K=4 at `high` effort raises mean reward from 65.5% to 80.6% while reducing modeled latency from 97 to 69.3 minutes, and generalizes zero-shot to K=8 and K=16 peers.

### Out-of-Distribution Generalization (Vals AI)

![Vals AI Legal Research Bench v2 and Finance Agent v2.1 Pareto frontiers](assets/vals_ood_frontiers.png)

Independent evaluations by Vals AI under external harnesses and retrieval tools, comparing Hydra (K=1), GLM-5.3-Flash (base), GPT-6.2 Sol, and public cost-accuracy Pareto-frontier models. On [**Legal Research Bench v2**](https://www.vals.ai/benchmarks/legal_research) (left), Hydra is the **#1 open-weight model** (as of December 16, 2026) and reaches the public cost-accuracy Pareto frontier (55.77% at $0.09 vs. 47.60% at $0.23 for GLM-5.3-Flash). On [**Finance Agent v2.1**](https://www.vals.ai/benchmarks/fabv2-1) (right), Hydra improves over the base model (63.52% at $0.06 vs. 60.59% at $0.07) and sits near the frontier.

## Quickstart

Hydra is designed to run with the standalone Rust harness and CLI ([perplexityai/hydra](https://github.com/perplexityai/hydra)), which provides JavaScript Code Mode, a shared message board, and OpenAI-compatible Chat Completions inference:

```sh
cargo install --locked --git https://github.com/perplexityai/hydra.git hydra-harness

# Interactive 4-peer research session
hydra chat --model perplexity/hydra-1-flash --peers 4 --allow-shell
```

You can also serve the FP8-GPTQ weights locally with an OpenAI-compatible inference engine (such as vLLM or SGLang) and point the Hydra CLI at your endpoint.
