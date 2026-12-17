---
library_name: mlx
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
pipeline_tag: text-generation
language:
- en
tags:
- open-bake
---

[![FullStacc Radio — Night Shift 24/7. Listen live.](https://fullstacc.fun/hero.svg)](https://fullstacc.fun)

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---


# staccs/Qwen3.8-27B-lecore-mlx (open bake)

Open bake for [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). **Not Qwencoin. Not Leanify.**

**Bake status: OPEN.** The circuit is not proven in the weights that run on this commit, so this repository carries neither name. The work list is the artifact until the gate is green.

## Repository facts

| | |
|---|---|
| Base model | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) |
| Abliterated | no (stock base) |
| Status | quantized |
| Quant types | MLX 3-bit affine, lecore |
| Sizes | safetensors (3-bit) 14.39 GiB in 3 files |
| Circuits mode | `pending bake`. No `qwencoin-circuits.json` manifest in this repo. The repo ships a separate `model-qwencoin-circuits.safetensors` file that no manifest covers. |
| Runs on now | mlx-lm on Apple Silicon (MLX safetensors). Not run by the fleet index. |
| TensorFold (ROCm, MLX, MPS) | coming. The loaders are in open PRs ([#4](https://github.com/staccDOTsol/TensorFold/pull/4), [#5](https://github.com/staccDOTsol/TensorFold/pull/5), [#6](https://github.com/staccDOTsol/TensorFold/pull/6)); no token has been generated from any checkpoint yet. |
| Quant | Weights GiB | Total GiB | 24 GB | 36 GB | 128 GB Strix Halo |
|---|---:|---:|:-:|:-:|:-:|
| `safetensors 3-bit` | 14.39 | 14.89 | yes | yes | yes |

## Model usage and measurements

Sections retained from the previous card where they describe the model, not the circuit.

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

## Status of prior claims

The previous card's fleet bookends, generated circuit sections, and the claim that a SHA-256, QWork/1 or Leanify/1 circuit was in the weights are withdrawn for this commit. The gate below is the only status. A card does not make a bake; the forward pass does.

## Gate

| Row | Status | Evidence |
|---|---|---|
| `stock-loader` | fail | config declares ['Qwen3_5ForConditionalGeneration'], recipe names Qwen3_5ForCausalLM |
| `base-identity` | pending | upstream checkpoint is remote metadata only; no local bytes to compare |
| `forward-reads-circuit` | fail | staged checkpoint has no weight map; a construction that produced no tensors is not a bake |
| `sha256-trace` | pending | SHA256-CONFORMANCE.json not present |
| `leanify-trace` | pending | LEANIFY-CONFORMANCE.json not present |
| `node-invariant` | pending | NODE-CONFORMANCE.json not present |
| `card` | pass | card carries all rows |

- **Upstream commit:** `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- **Bake commit:** `1c4279c9d8ef929ecbbd9ad8a85200394c9b4825d8dbbe28e76ea1688d3cb55a`
- **Family:** `Qwen3_5ForConditionalGeneration` (`model_type: qwen3_5`)
- **Format:** `safetensors`
- **Construction:** none: no conversion of this family has passed the gate
- **Chat template:** none upstream
- **Mode:** `card revision (no weights changed)`


## Work List (open)

| Item | Why it is blocking | What closes it |
|---|---|---|
| `host-forward` | the bake must target the bytes and the class that actually run, not the README | read config, layer classes, the stock loader, generate(), and the tool channel for Qwen3_5ForConditionalGeneration; record the exact forward entry point in the recipe |
| `circuit-site` | the circuit must sit where a stock forward of this family executes it | Gated DeltaNet + SwiGLU host: extra linear-attention layers are the executable site, but the existing rv1 merge widens and renames base tensors, so it cannot pass the base byte-identity row until revised to additive tensors. |
| `circuit-coverage` | SHA-256, QWork/1 and Leanify/1 are all in the bake; a shard for one component is not the rest | place or derive executable tensors for each component (sha256, qwork, leanify) and record their tensor-name ranges in the recipe |
| `tool-slot` | the model must emit sha256(hex) and leanify(fragment) in the family's native tool slot | wire both calls into detected qwen_hermes/qwen35_xml tool syntax '<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>'; do not add a second model or a host-side solver |
| `trace-return` | the kernel's execution is the token trace, returned inside the same generate() | carry IV, padding, rounds, digest for sha256 and kernel steps then derived[]/derived[S]/admitted[S]/reject(rule, idx) for leanify back through the tool response |
| `base-integrity` | the bake adds the circuit; it does not retarget, rename, widen or rescale the base | keep every upstream tensor name, dtype, shape and byte content; add new tensors only |
| `conformance-sha256` | sha256 is not proven by a shard hash | produce SHA256-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-leanify` | leanify is not proven by a shard hash | produce LEANIFY-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-node` | node is not proven by a shard hash | produce NODE-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `recipe-persist` | a family is not invented twice | save bake/recipes/qwen3_5forconditionalgeneration.json beside the baker once the construction passes the gate |

## Non-Claims

- Not a model that finds proofs it could not already propose. The base model proposes and stays untrusted; the baked layers are the kernel.
- Not a check of English and not a classifier of whether a sentence was philosophy.
- Not a decision procedure for which axioms are the right ones; `derived[S]` keeps `S` attached.
- Not Mathlib, tactics, or the elaborator compiled into weights.
- Not Solana, custody, consensus, or a new chain.
- Not "the model trusts itself more." It trusts itself on a narrower set: kernel-accepted terms, axioms still showing.

## License

Upstream license terms are preserved verbatim (preserved per upstream [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)). All rights and acceptable-use restrictions of the upstream model license apply.
