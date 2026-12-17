---
library_name: gguf
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
license: mit
pipeline_tag: text-generation
language:
- en
tags:
- gguf
- quantized
- vector-quantization
- deepseek
- moe
- open-bake
---

[![FullStacc Radio — Night Shift 24/7. Listen live.](https://fullstacc.fun/hero.svg)](https://fullstacc.fun)

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---


# staccs/DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF (open bake)

Open bake for [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). **Not Qwencoin. Not Leanify.**

**Bake status: OPEN.** The circuit is not proven in the weights that run on this commit, so this repository carries neither name. The work list is the artifact until the gate is green.

## Repository facts

| | |
|---|---|
| Base model | [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| Abliterated | not confirmed (card mentions it) |
| Status | quantized |
| Quant types | lecore-vq10sh12, lecore VQ |
| Sizes | lecore-vq10sh12 92.31 GiB |
| Circuits mode | `pending bake`. No `qwencoin-circuits.json` manifest in this repo. The repo ships a separate `model-qwencoin-circuits.safetensors` file that no manifest covers. |
| Runs on now | ds4-server (staccs/ds4-winhip) only; +~203 GB Engram shards; not stock llama.cpp. Not stock llama.cpp. |
| TensorFold (ROCm, MLX, MPS) | coming. The loaders are in open PRs ([#4](https://github.com/staccDOTsol/TensorFold/pull/4), [#5](https://github.com/staccDOTsol/TensorFold/pull/5), [#6](https://github.com/staccDOTsol/TensorFold/pull/6)); no token has been generated from any checkpoint yet. |
| Quant | Weights GiB | Total GiB | 24 GB | 36 GB | 128 GB Strix Halo |
|---|---:|---:|:-:|:-:|:-:|
| `lecore-vq10sh12` | 92.31 | 92.93 | no | no | yes |

## Model usage and measurements

Sections retained from the previous card where they describe the model, not the circuit.

## Runtime

Needs the patched **ds4 / ds4-server** runtime — llama.cpp, vLLM and Ollama cannot load the VQ
blobs. Source, Windows/HIP build scripts, the launcher and the supervisor:
[staccs/ds4-winhip](https://huggingface.co/staccs/ds4-winhip).

## Files in this repo

| file | size | what it is |
|---|---:|---|
| `DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-q4k-mtpnative.gguf` | 99.12 GB | model weights |
| `DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-q4k-mtpnative.gguf.sha256` | 141 B | support file |

One 99.12 GB (92.3 GiB) file of weights. A `DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-q4k-mtpnative.gguf.sha256` sidecar is included.

## Status of prior claims

The previous card's fleet bookends, generated circuit sections, and the claim that a SHA-256, QWork/1 or Leanify/1 circuit was in the weights are withdrawn for this commit. The gate below is the only status. A card does not make a bake; the forward pass does.

## Gate

| Row | Status | Evidence |
|---|---|---|
| `stock-loader` | fail | DeepseekV41ForCausalLM does not exist in transformers |
| `base-identity` | pending | upstream checkpoint is remote metadata only; no local bytes to compare |
| `forward-reads-circuit` | fail | staged checkpoint has no weight map; a construction that produced no tensors is not a bake |
| `sha256-trace` | pending | SHA256-CONFORMANCE.json not present |
| `leanify-trace` | pending | LEANIFY-CONFORMANCE.json not present |
| `node-invariant` | pending | NODE-CONFORMANCE.json not present |
| `card` | pass | card carries all rows |

- **Upstream commit:** `08c8657f02291e11b6f6b63e0e16014f8e748518`
- **Bake commit:** `3133df582795c3f5693bfa16967c6e119a3c0ae61cdf5473dacc1183d05d1eed`
- **Family:** `DeepseekV41ForCausalLM` (`model_type: deepseek_v41`)
- **Format:** `safetensors`
- **Construction:** none: no conversion of this family has passed the gate
- **Chat template:** none upstream
- **Mode:** `card revision (no weights changed)`


## Work List (open)

| Item | Why it is blocking | What closes it |
|---|---|---|
| `host-forward` | the bake must target the bytes and the class that actually run, not the README | read config, layer classes, the stock loader, generate(), and the tool channel for DeepseekV41ForCausalLM; record the exact forward entry point in the recipe |
| `circuit-site` | the circuit must sit where a stock forward of this family executes it | Mixture-of-experts host: a learned router cannot own the circuit. Put the tensors on a non-routed residual/shared path that the stock forward executes for every token. |
| `circuit-coverage` | SHA-256, QWork/1 and Leanify/1 are all in the bake; a shard for one component is not the rest | place or derive executable tensors for each component (sha256, qwork, leanify) and record their tensor-name ranges in the recipe |
| `tool-slot` | the model must emit sha256(hex) and leanify(fragment) in the family's native tool slot | wire both calls into detected generic_openai/deepseek_tools tool syntax 'openai_tools_jinja'; do not add a second model or a host-side solver |
| `trace-return` | the kernel's execution is the token trace, returned inside the same generate() | carry IV, padding, rounds, digest for sha256 and kernel steps then derived[]/derived[S]/admitted[S]/reject(rule, idx) for leanify back through the tool response |
| `quantization` | quantizing power-of-two and integer circuit tensors into low-bit formats breaks bit-exactness | keep circuit tensors unquantized in the runtime's dequant path, or execute them before the quantized layers and prove the integer pass survives the round trip |
| `base-integrity` | the bake adds the circuit; it does not retarget, rename, widen or rescale the base | keep every upstream tensor name, dtype, shape and byte content; add new tensors only |
| `conformance-sha256` | sha256 is not proven by a shard hash | produce SHA256-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-leanify` | leanify is not proven by a shard hash | produce LEANIFY-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-node` | node is not proven by a shard hash | produce NODE-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `recipe-persist` | a family is not invented twice | save bake/recipes/deepseekv41forcausallm.json beside the baker once the construction passes the gate |

## Non-Claims

- Not a model that finds proofs it could not already propose. The base model proposes and stays untrusted; the baked layers are the kernel.
- Not a check of English and not a classifier of whether a sentence was philosophy.
- Not a decision procedure for which axioms are the right ones; `derived[S]` keeps `S` attached.
- Not Mathlib, tactics, or the elaborator compiled into weights.
- Not Solana, custody, consensus, or a new chain.
- Not "the model trusts itself more." It trusts itself on a narrower set: kernel-accepted terms, axioms still showing.

## License

Upstream license terms are preserved verbatim (preserved per upstream [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)). All rights and acceptable-use restrictions of the upstream model license apply.
