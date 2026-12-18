---
language:
- en
- zh
library_name: transformers
pipeline_tag: image-text-to-text
tags:
- nvfp4
- fp4
- vllm
- llm-compressor
- compressed-tensors
- glm5_next
base_model: zai-org/GLM-5.3-Flash
license: mit
license_link: https://choosealicense.com/licenses/mit/
provider: GLM (Z-AI)
name: RedHatAI/GLM-5.3-Flash-NVFP4
readme: https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4/blob/main/README.md
---

# GLM-5.3-Flash-NVFP4

## Model Overview
- **Model Architecture:** Glm5NextForConditionalGeneration
  - **Input:** Text / Image
  - **Output:** Text
- **Model Optimizations:**
  - **Weight quantization:** FP4
  - **Activation quantization:** FP4
- **Release Date:** 2026-08-27
- **Version:** 1.0
- **Model Developers:** RedHatAI

This model is a quantized version of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash).
It was evaluated on several tasks to assess its quality.

### Model Optimizations

This model was obtained by quantizing the MoE expert weights and activations of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) to FP4 (NVFP4) data type, ready for inference with vLLM. The MTP layers are kept in FP8, matching the source checkpoint.

This optimization reduces the number of bits per parameter in the quantized layers from 8 to 4, reducing the disk size and GPU memory requirements by approximately 50% of the quantized weights.

Only the weights and activations of the MoE expert linear operators are quantized using [LLM Compressor](https://github.com/vllm-project/llm-compressor).

## Deployment

### vLLM Serving

```bash
docker run --gpus all \
  --privileged --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  vllm/vllm-openai:glm53-flash RedHatAI/GLM-5.3-Flash-NVFP4 \
  --tensor-parallel-size 4 \
  --no-enable-flashinfer-autotune \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45
```

### Enable Speculative Decoding

```
docker run --gpus all \
  --privileged --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm/vllm-openai:glm53-flash RedHatAI/GLM-5.3-Flash-NVFP4 \
  --tensor-parallel-size 4 \
  --no-enable-flashinfer-autotune \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm45 \
  --gpu-memory-utilization 0.85 \
  --disable-custom-all-reduce \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
```

## Creation

This model was created by applying [LLM Compressor](https://github.com/vllm-project/llm-compressor) with the NVFP4 scheme, exported in compressed-tensors format.

## Evaluation

This model was evaluated on GSM8K Platinum, MATH-500, AIME 2025, and GPQA Diamond using [lm-evaluation-harness](https://github.com/neuralmagic/lm-evaluation-harness) and [lighteval](https://github.com/neuralmagic/lighteval), all served with vLLM (OpenAI-compatible API). Each benchmark was run with 3 seeds (8 seeds for AIME 2025) and the results averaged.

### Accuracy

<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>Benchmark</th>
      <th>RedHatAI/GLM-5.3-Flash-NVFP4</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4"><b>Reasoning</b></td>
      <td>GSM8K Platinum (strict-match)</td>
      <td>97.74%</td>
    </tr>
    <tr>
      <td>MATH-500 (pass@1)</td>
      <td>94.87%</td>
    </tr>
    <tr>
      <td>AIME 2025 (pass@1)</td>
      <td>86.67%</td>
    </tr>
    <tr>
      <td>GPQA Diamond (pass@1)</td>
      <td>90.57%</td>
    </tr>
  </tbody>
</table>

## Evaluation with Inspect AI

This model was evaluated on GPQA Diamond, MMLU-Pro, Terminal-Bench 2.1 and SWE-bench Verified using [Inspect AI](https://inspect.aisi.org.uk/) ([inspect_evals](https://github.com/UKGovernmentBEIS/inspect_evals) and [inspect_harbor](https://github.com/meridianlabs-ai/inspect_harbor)), served with vLLM 0.32.0 pre-release builds (OpenAI-compatible API); the agentic benchmarks use Inspect's ReAct agent. The original FP8 checkpoint [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) was evaluated with the same harness, task packages, agent scaffold and sampling settings; its results, originally published on the [RedHatAI/GLM-5.3-Flash-MXFP4xFP8](https://huggingface.co/RedHatAI/GLM-5.3-Flash-MXFP4xFP8) card, are the baseline column below. That baseline ran on 8x H200 GPUs with a BF16 KV cache, while this model's NVFP4 weights require Blackwell GPUs and ran on B200 with an FP8 KV cache, so the two columns differ in serving hardware and KV-cache precision. These numbers come from an open-source evaluation stack (Inspect AI's ReAct agent) and are **not directly comparable** to the figures on the GLM-5.3-Flash model card, which uses different agent harnesses (e.g. Claude Code for Terminal-Bench), sampling settings and timeouts.

### Accuracy

<table>
  <thead>
    <tr>
      <th>Category</th>
      <th>Benchmark</th>
      <th>zai-org/GLM-5.3-Flash (FP8)</th>
      <th>RedHatAI/GLM-5.3-Flash-NVFP4</th>
      <th>Recovery</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Reasoning</b></td>
      <td>GPQA Diamond</td>
      <td>89.4 ± 2.0 (avg@3)</td>
      <td>91.4 ± 2.0 (pass@1)</td>
      <td>102.2%</td>
    </tr>
    <tr>
      <td><b>Knowledge</b></td>
      <td>MMLU-Pro (pass@1)</td>
      <td>87.6 ± 0.3</td>
      <td>86.9 ± 0.3</td>
      <td>99.2%</td>
    </tr>
    <tr>
      <td rowspan="2"><b>Agentic Coding</b></td>
      <td>Terminal-Bench 2.1 (pass@1)</td>
      <td>80.9 ± 4.2 (72/89)</td>
      <td>77.5 ± 4.4 (69/89)</td>
      <td>95.8%</td>
    </tr>
    <tr>
      <td>SWE-bench Verified (pass@1)</td>
      <td>75.6 ± 1.9 (378/500)</td>
      <td>77.2 ± 1.9 (386/500)</td>
      <td>102.1%</td>
    </tr>
  </tbody>
</table>

Scores are percentages, and ± is the standard error. All results are a single pass (pass@1), except the FP8 baseline's GPQA Diamond, which is the mean over 3 epochs (avg@3); the two GPQA cells therefore use different estimators, and the recovery for that row is computed on the reported values.

On Terminal-Bench 2.1, the tasks give the agent internet access by design. All trajectories were audited, and any sample that fetched its task's published solution or tests is counted as a failure; no such sample occurred in this model's run (the FP8 baseline figures above include that correction for 2 tasks, as published).

### Reproduction

All benchmarks were run with [Inspect AI](https://inspect.aisi.org.uk/) against a vLLM server, with thinking at maximum effort (`--reasoning-effort max`) and the sampling parameters from the base model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k unset; sent per request, since this checkpoint's own `generation_config.json` carries only the temperature). Every benchmark is a single epoch (pass@1). The single-turn benchmarks allow 65,536 (GPQA Diamond) and 32,768 (MMLU-Pro) output tokens. The agentic benchmarks allow 65,536 tokens per turn, with per-sample time limits of 4 hours (2 hours for Terminal-Bench 2.1) and a 200-message limit for SWE-bench Verified.

<details>

#### Serving

```
vllm serve RedHatAI/GLM-5.3-Flash-NVFP4 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --disable-flashinfer-autotune \
  --disable-custom-all-reduce \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5}' \
  --reasoning-parser glm47 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --default-chat-template-kwargs '{"reasoning_effort": "max"}' \
  --language-model-only
```

`--tensor-parallel-size` was 2 for the single-turn benchmarks and 4-8 for the agentic ones; all other flags were identical. `--max-model-len` is capped at 262144 because the checkpoint's native 1M window exhausts GPU memory during the sparse-indexer warm-up.

```
export VLLM_BASE_URL=http://localhost:8000/v1
export VLLM_API_KEY=local
```

#### GPQA Diamond, MMLU-Pro (inspect_evals)

```
inspect eval inspect_evals/gpqa_diamond --model vllm/RedHatAI/GLM-5.3-Flash-NVFP4 \
  --temperature 1.0 --top-p 0.95 --reasoning-effort max \
  --max-tokens 65536 --max-connections 128 \
  -M client_timeout=7200

inspect eval inspect_evals/mmlu_pro --model vllm/RedHatAI/GLM-5.3-Flash-NVFP4 \
  --temperature 1.0 --top-p 0.95 --reasoning-effort max \
  --max-tokens 32768 --max-connections 128 \
  -M client_timeout=7200
```

#### Terminal-Bench 2.1 (inspect_harbor)

```
inspect eval inspect_harbor/terminal_bench_2_1 \
  -T ref=sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a \
  -T override_cpus=0 \
  --model vllm/RedHatAI/GLM-5.3-Flash-NVFP4 \
  --temperature 1.0 --top-p 0.95 --reasoning-effort max \
  --max-tokens 65536 --time-limit 7200 \
  --max-connections 89 --max-sandboxes 89 \
  -M client_timeout=7200
```

#### SWE-bench Verified (inspect_evals)

The official SWE-bench images are used instead of the package's default images, which keep later release tags of each project and so expose the reference fix.

```
inspect eval inspect_evals/swe_bench \
  -T image_name_template='swebench/sweb.eval.{arch}.{org}_1776_{repo}-{issue}:latest' \
  --model vllm/RedHatAI/GLM-5.3-Flash-NVFP4 \
  --temperature 1.0 --top-p 0.95 --reasoning-effort max \
  --max-tokens 65536 --message-limit 200 --time-limit 14400 \
  --max-connections 48 --max-sandboxes 48 \
  --fail-on-error 0.1 \
  -M client_timeout=7200
```

</details>
