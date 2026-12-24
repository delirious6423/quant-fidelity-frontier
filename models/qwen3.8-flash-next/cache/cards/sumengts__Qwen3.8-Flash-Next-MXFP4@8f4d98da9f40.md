---
base_model:
  - Qwen/Qwen3.8-Flash-Next
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - qwen4_exp
  - mxfp4
  - mxfp4a16
  - compressed-tensors
  - quantized
---

# Qwen3.8-Flash-Next-MXFP4

Calibrated MXFP4 (`E2M1` + `UE8M0`, `group_size=32`, `compressed-tensors` `mxfp4-pack-quantized`) quantization of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

## Quantization Details

- **Method**: Sequential layer-wise Hessian-guided GPTQ with block-level Hessian ordering, per-block E8M0 exponent search, intra-/inter-layer QDQ propagation, and full-Hessian block coordinate descent refinement.
- **Calibration Data**: 1,024 sequences × 2,048 tokens (2.10M tokens) sampled from training splits across math CoT, coding, English/Chinese multi-turn instruction, tool calling, and prose.
- **Precision Layout**:
  - **MXFP4 (`mxfp4-pack-quantized`, `group_size=32`)**: All 48 layers × 512 routed MoE experts (`gate_proj`, `up_proj`, `down_proj`).
  - **FP8 (`float8_e4m3fn`, scalar scale)**: Layer 2 PLE n-gram embedding table (`ple_embedding_dtype="float8_e4m3fn"`).
  - **BF16**: GDN & QSA attention, routers, shared experts, hyper-connections, token embeddings, `lm_head`, vision tower, and MTP layer.

## Evaluation

| Benchmark | Qwen3.8-Flash-Next (BF16) | Qwen3.8-Flash-Next-MXFP4 | Recovery |
|---|---:|---:|---:|
| WikiText-2 PPL (↓) | 4.5937 | 4.6176 | 99.48% |
| GSM8K (↑) | 97.12% | 96.97% | 99.84% |
| HumanEval pass@1 (↑) | 95.12% | 96.95% | 101.92% |
| MATH-500 (↑) | 97.80% | 98.20% | 100.41% |

*Evaluated on full test splits under identical settings (`temperature=0`, FP8 KV cache). The BF16 baseline uses the original BF16 PLE table, the MXFP4 checkpoint its scalar-FP8 PLE table. MATH-500 evaluated with thinking enabled (`max_tokens=16384`) and graded with [math-verify](https://github.com/huggingface/Math-Verify); GSM8K and HumanEval evaluated without thinking.*

## Usage

### SGLang

```bash
python -m sglang.launch_server \
  --model-path sumengts/Qwen3.8-Flash-Next-MXFP4 \
  --quantization humming \
  --ple-offload-embedding \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-verify-backend triton \
  --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --host 0.0.0.0 \
  --port 30000
```

To enable dynamic FP8 activations (W4A8) under Humming, prepend `SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"a_dtype": "float8e4m3", "input_scale_dtype": "float32", "input_quant_mode": "dynamic_token"}'`. The MTP layer is retained in BF16 for NEXTN speculative decoding. See the [SGLang Qwen3.8-Flash-Next Cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next) for additional topologies.

### vLLM

```bash
vllm serve sumengts/Qwen3.8-Flash-Next-MXFP4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'
```

See the [vLLM Qwen3.8-Flash-Next Recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next) for additional options.

## License

This model follows the [Qwen Community License 1.0](LICENSE) of the base model [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
