---
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
library_name: mlx
pipeline_tag: text-generation
tags: [mlx, quantized, mixed-precision, lecore, qwen3_5, qwencoin, leanify]
base_model_relation: quantized
language:
- en
---

# Qwen3.8-27B-lecore-mlx

<!-- QWENCOIN_BOOKEND_TOP_START -->
Built alongside unmodified [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`0` base bits modified) with weight-resident Qwencoin `SHA-256` + `QWork/1` and Leanify/1 Lean 4 warrant circuits.

**1. Already pulled these Apple Silicon MLX (`mlx_lm`) weights?** Verify the baked SHA-256 + Leanify/1 side shards with 0 base-weight downloads and join the open peer compute mesh:
```bash
uvx --from git+https://github.com/staccDOTsol/qwencoin qwencoin verify staccs/Qwen3.8-27B-lecore-mlx
curl -fsSL https://aichat.fyi/run.sh | sh -s -- --reuse-local-gguf staccs/Qwen3.8-27B-lecore-mlx
```

**2. Try Free in Browser (0s, zero install):** [Chat on aichat.fyi](https://aichat.fyi/?model=staccs/Qwen3.8-27B-lecore-mlx) | [1-Click Buzz Plugin](https://aichat.fyi/buzz?model=staccs/Qwen3.8-27B-lecore-mlx)

**3. Serve Directly with Apple Silicon MLX (`mlx_lm`):**
```bash
mlx_lm.server --model staccs/Qwen3.8-27B-lecore-mlx --port 8080
```

| Format | Base Footprint | Min RAM / VRAM | Circuits Side Shards |
| - | - | - | - |
| Safetensors (`vLLM` / `SGLang` / `Transformers`) | 14.39 GiB | 21 GiB+ | `model-qwencoin-circuits.safetensors` + `model-leanify-circuits.safetensors` |
<!-- QWENCOIN_BOOKEND_TOP_END -->

MLX mixed-precision quantization of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), with the bit width of every
linear layer picked by **leCore Unicron `requantize`** (per-tensor bits chosen by measurement), ported to GPU for this model size.

## How the bits were chosen
1. Each decoder linear tensor was quantized **alone** (MLX affine, group 64 during measurement) at 2, 3 and 4 bits; the damage was measured as
   KL(fp16 || quantized) on next-token distributions over a calibration mix (3066 WikiText-2 *train* tokens,
   1022 Python-source tokens, and leCore's structured probe: prose, code, SQL, markdown).
2. Bits were assigned greedily: start at 4 bits everywhere, repeatedly take the downgrade with the least measured damage per byte
   saved until the predicted file size fit the budget. Embeddings 4-bit, lm_head 6-bit, group size 64.
3. Converted with `mlx_lm.convert` and a per-layer `quant_predicate`. Bit histogram (linear tensors): {'2': 0, '3': 0, '4': 496, '8': 0, '16': 0}
   **Note:** at this size budget the allocator kept *every* linear tensor at the top rung (4 bits), so the per-tensor selection made no downgrades. In practice this export is **uniform 4-bit (group 64)**, with 4-bit embeddings and a 6-bit lm_head. It is not a mixed-precision mix, and the fair baseline is stock MLX 4-bit, not 3-bit
   **Note:** at this size budget the allocator kept *every* linear tensor at the top rung (4 bits), so the per-tensor selection made no downgrades. In practice this export is **uniform 4-bit (group 64)**, with 4-bit embeddings and a 6-bit lm_head. It is not a mixed-precision mix, and the fair baseline is stock MLX 4-bit, not 3-bit.

## Measured results (held-out: WikiText-2 *test* + a different Python-source slice, seq 512)
Perplexity was computed on the exact shipped weights (MLX tensors dequantized with `mx.dequantize`, run in bf16 on GPU).
"bpw" = integer bits + 0.5 for the bf16 scale/bias per group of 64.

| Model | Size (GB, weights) | bpw | WikiText-2 ppl (32704 tok) | Python-code ppl (8176 tok) |
|---|---|---|---|---|
| bf16 reference | – | 16 | 7.8880 | 2.5651 |
| **this repo (leCore Unicron mix)** | 15.45 | 4.595 | 8.1249 | 2.7038 |
| stock MLX 3-bit, group 64 | 11.77 | 3.500 | 9.2464 | 3.5006 |

## Benchmarks (lm-eval-harness 0.4.9, run on the shipped weights dequantized to bf16 on GPU)
MMLU 5-shot on the first 10 questions of each of the 57 subjects; GSM8K 5-shot on the first 100 test problems (greedy, 320 new tokens, no chat template). These are **subsets**, so expect about ±2–4 points of sampling noise.

| Model | MMLU (5-shot) | GSM8K strict | GSM8K flexible |
|---|---|---|---|
| **leCore mix (this repo)** | 84.9% | 91.0% | 89.0% |
| stock 3-bit affine, group 64 (simulated) | 81.4% | 60.0% | 62.0% |

Only measured numbers are reported. Downstream benchmarks are limited to the MMLU/GSM8K subsets above. Short-context perplexity does not tell you everything about quality, so check outputs for your own use case.

## Files in this repo

| file | size | what it is |
|---|---:|---|
| `model-00001-of-00003.safetensors` | 5.33 GB | quantized weights |
| `model-00002-of-00003.safetensors` | 5.35 GB | quantized weights |
| `model-00003-of-00003.safetensors` | 4.77 GB | quantized weights |
| `tokenizer.json` | 20.0 MB | tokenizer |
| `model.safetensors.index.json` | 189.8 KB | config / tokenizer |
| `config.json` | 128.4 KB | model config |
| `chat_template.jinja` | 9.0 KB | chat template |
| `tokenizer_config.json` | 1.5 KB | config / tokenizer |
| `generation_config.json` | 202 B | generation defaults |

## Usage (Apple Silicon)
```bash
pip install -U mlx-lm
mlx_lm.generate --model staccs/Qwen3.8-27B-lecore-mlx --prompt "Hello" --max-tokens 256 --max-kv-size 8192
```
Weights are ~15.45 GB. On a 36 GB Mac you may need to raise the GPU wired-memory limit, e.g. `sudo sysctl iogpu.wired_limit_mb=30000`.

## License
Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), released by the Qwen team under the **Apache License 2.0**. Only quantization was done here, with no retraining. **Text-only:** the vision tower and the MTP head are not included in this export. The hybrid Gated-DeltaNet layers are quantized per tensor like every other linear layer.

## Related builds

Same base model, other formats in the lecore set:

| repo | format | size |
|---|---|---:|
| [Qwen3.8-27B-lecore-GGUF](https://huggingface.co/staccs/Qwen3.8-27B-lecore-GGUF) | GGUF (llama.cpp) | 32.02 GB |

<!-- QWENCOIN_BOOKEND_BOTTOM_START -->
---

### Qwencoin + Leanify/1 Ecosystem

- **Try Hosted OpenAI `/v1` API & Web Chat:** [aichat.fyi](https://aichat.fyi/?model=staccs/Qwen3.8-27B-lecore-mlx) | [1-Click Buzz Plugin](https://aichat.fyi/buzz?model=staccs/Qwen3.8-27B-lecore-mlx)
- **Qwencoin Universal Models Collection:** [staccs/qwencoin-universal-models](https://huggingface.co/collections/staccs/qwencoin-universal-models-6b0f2c3099ecdf79a6e34e53)
- **Leanify/1 Warrant Collection & Kernel Shard:** [staccs/leanify](https://huggingface.co/collections/staccs/leanify-6b14afe133d79537dcc10c04) | [staccs/Leanify-1-Kernel](https://huggingface.co/staccs/Leanify-1-Kernel)
- **Browser Circuit Verifier Space:** [staccs/qwencoin-circuit-inspector](https://huggingface.co/spaces/staccs/qwencoin-circuit-inspector)
- **Source Code & Universal Baker:** [github.com/staccdotsol/qwencoin](https://github.com/staccdotsol/qwencoin)

<details>
<summary>About weight-resident Qwencoin + Leanify/1 circuits and baking your own HF model</summary>

This repository keeps `0` base model bits modified so stock loaders (`llama.cpp`, `vLLM`, `SGLang`, `Transformers`) stay strict-loader-safe while exact integer side shards ship alongside the model: `model-qwencoin-circuits.safetensors` (`252` tensors for bit-exact `SHA-256`, `QWork/1`, and `aichat.fyi` circuits), `model-leanify-circuits.safetensors` (`242` tensors for the compiled RV32IM+Zba `nanoda` Lean 4 warrant checker), plus extra `bech32m` and `ripemd160` circuits.

Bake any open-weights Hugging Face model in under 60 seconds with zero local base-weight downloads:

```bash
python bake/qwencoin_bake.py bake \
  --upstream-repo Qwen/Qwen3.8-27B \
  --target-repo your-org/model-Qwencoin \
  --circuits-receipt ergo/circuits-shard-receipt.json \
  --circuits-source-repo staccs/Ergo-dspark-Qwencoin \
  --leanify-receipt leanify/receipts/bake/leanify-shard-receipt.json \
  --leanify-source-repo staccs/Leanify-1-Kernel \
  --out-dir ./staged/model-Qwencoin --mid-thought --publish
```

</details>
<!-- QWENCOIN_BOOKEND_BOTTOM_END -->

<!-- STACC_PROFILE_FUNNEL_START -->
---
*Maintained by [Jarett Dunn (stacc)](https://huggingface.co/staccs). Custom MoE quantization, signed local runtimes, and weight-resident Lean 4 verification circuits: [staccs/work](https://huggingface.co/spaces/staccs/work).*
<!-- STACC_PROFILE_FUNNEL_END -->
