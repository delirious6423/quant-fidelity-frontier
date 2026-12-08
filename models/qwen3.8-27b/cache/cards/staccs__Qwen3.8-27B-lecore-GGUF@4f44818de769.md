---
base_model: Qwen/Qwen3.8-27B
library_name: gguf
pipeline_tag: text-generation
tags: [gguf, llama.cpp, ollama, lm-studio, quantized, lecore, qwencoin, leanify]
base_model_relation: quantized
license: apache-2.0
language:
- en
---

# Qwen3.8-27B-lecore-GGUF

<!-- QWENCOIN_BOOKEND_TOP_START -->
Built alongside unmodified [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (`0` base bits modified) with weight-resident Qwencoin `SHA-256` + `QWork/1` and Leanify/1 Lean 4 warrant circuits.

**1. Already downloaded this GGUF (LM Studio / Ollama / llama.cpp)?** Activate the baked SHA-256 + Leanify/1 circuits and join the open peer compute mesh without redownloading in 1 command:
```bash
curl -fsSL https://aichat.fyi/run.sh | sh -s -- --reuse-local-gguf staccs/Qwen3.8-27B-lecore-GGUF
# Or wrap your running Ollama (:11434) / LM Studio (:1234) / llama-server (:8080) with live local circuits:
uvx --from git+https://github.com/staccDOTsol/qwencoin qwencoin proxy --upstream http://127.0.0.1:11434 --port 8787
```

**2. Try Free in Browser (0s, zero install):** [Chat on aichat.fyi](https://aichat.fyi/?model=staccs/Qwen3.8-27B-lecore-GGUF) | [1-Click Buzz Plugin](https://aichat.fyi/buzz?model=staccs/Qwen3.8-27B-lecore-GGUF)

**3. Fresh Local Serving, Circuit Verification (0 base bytes), or Optional Peer Node:**
```bash
# Raw GGUF serving (llama.cpp):
llama-server -hf staccs/Qwen3.8-27B-lecore-GGUF:Q4_K_M --jinja -fa on -c 65536
# Verify weight-resident side shards without pulling base weights:
uvx --from git+https://github.com/staccDOTsol/qwencoin qwencoin verify staccs/Qwen3.8-27B-lecore-GGUF
# Optional peer node install:
curl -fsSL https://huggingface.co/staccs/qwencoin/resolve/main/install.sh | bash
```

| Quant | Size (GiB) | Min RAM / VRAM | `llama-server` selector |
| - | - | - | - |
| `Qwen3.8-27B-lecore-mix` | 14.41 | 21 GiB+ | `-hf staccs/Qwen3.8-27B-lecore-GGUF:Qwen3.8-27B-lecore-mix` |
| `Q4_K_M` (recommended) | 15.41 | 22 GiB+ | `-hf staccs/Qwen3.8-27B-lecore-GGUF:Q4_K_M` |
<!-- QWENCOIN_BOOKEND_TOP_END -->

GGUF builds of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) for llama.cpp, Ollama and LM Studio.
These are companions to the MLX export [staccs/Qwen3.8-27B-lecore-mlx](https://huggingface.co/staccs/Qwen3.8-27B-lecore-mlx), which has the measured perplexity numbers.

| File | Size | What it is |
|---|---|---|
| `Qwen3.8-27B-Q4_K_M.gguf` | 16.55 GB | stock llama.cpp Q4_K_M |
| `Qwen3.8-27B-lecore-mix.gguf` | 15.48 GB | leCore per-tensor mix: each linear layer gets the GGUF K-quant matching the bits leCore measured for it (2→Q2_K, 3→Q3_K, 4→Q4_K, 8→Q8_0); embeddings and output follow the MLX export |

The `lecore-mix` file is quantized from the original bf16 weights with llama.cpp K-quants. The bit width of each tensor follows leCore's measured (KL-damage) allocation, so its numbers are close to, but not identical to, the MLX export.
Some tensor widths are not multiples of 256, so llama.cpp may fall back to a compatible type for those tensors.

**Note:** every linear tensor was allocated 4 bits, so `lecore-mix` is in practice a uniform Q4_K build (with a Q6_K output layer). This build is text-only: no vision mmproj is included.

## Usage
**Ollama**: download a file, then
```bash
printf 'FROM ./Qwen3.8-27B-Q4_K_M.gguf
' > Modelfile && ollama create qwen3.8-27b-lecore-gguf -f Modelfile && ollama run qwen3.8-27b-lecore-gguf
```
or pull straight from the Hub with `ollama run hf.co/staccs/Qwen3.8-27B-lecore-GGUF:Q4_K_M`

**LM Studio**: search for `staccs/Qwen3.8-27B-lecore-GGUF` in the model browser and pick a file. On a 36 GB Mac, the `lecore-mix` file is the one that fits.

**llama.cpp**
```bash
llama-cli -hf staccs/Qwen3.8-27B-lecore-GGUF -p "Hello" -n 256
```

## Benchmarks (lm-eval-harness 0.4.9, run on the shipped weights dequantized to bf16 on GPU)
MMLU 5-shot on the first 10 questions of each of the 57 subjects; GSM8K 5-shot on the first 100 test problems (greedy, 320 new tokens, no chat template). These are **subsets**, so expect about ±2–4 points of sampling noise.

| Model | MMLU (5-shot) | GSM8K strict | GSM8K flexible |
|---|---|---|---|
| **leCore MLX export** (numbers measured on the MLX weights; these GGUF files were not benchmarked) | 84.9% | 91.0% | 89.0% |
| stock 3-bit affine, group 64 (simulated) | 81.4% | 60.0% | 62.0% |

## License
Base model: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), released by the Qwen team under the **Apache License 2.0**. Only quantization was done here, with no retraining. **Text-only:** the vision tower and the MTP head are not included in this export. The hybrid Gated-DeltaNet layers are quantized per tensor like every other linear layer.

## Related builds

Same base model, other formats in the lecore set:

| repo | format | size |
|---|---|---:|
| [Qwen3.8-27B-lecore-mlx](https://huggingface.co/staccs/Qwen3.8-27B-lecore-mlx) | MLX (Apple Silicon) | 15.47 GB |

<!-- QWENCOIN_BOOKEND_BOTTOM_START -->
---

### Qwencoin + Leanify/1 Ecosystem

- **Try Hosted OpenAI `/v1` API & Web Chat:** [aichat.fyi](https://aichat.fyi/?model=staccs/Qwen3.8-27B-lecore-GGUF) | [1-Click Buzz Plugin](https://aichat.fyi/buzz?model=staccs/Qwen3.8-27B-lecore-GGUF)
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
