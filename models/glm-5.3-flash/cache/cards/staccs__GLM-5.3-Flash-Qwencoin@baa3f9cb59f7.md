---
library_name: transformers
base_model: zai-org/GLM-5.3-Flash
license: mit
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- open-bake
---

[![FullStacc Radio — Night Shift 24/7. Listen live.](https://fullstacc.fun/hero.svg)](https://fullstacc.fun)

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---


# staccs/GLM-5.3-Flash-Qwencoin (open bake)

Open bake for [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash). **Not Qwencoin. Not Leanify.**

**Bake status: OPEN.** The circuit is not proven in the weights that run on this commit, so this repository carries neither name. The work list is the artifact until the gate is green.

## Repository facts

| | |
|---|---|
| Base model | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) |
| Abliterated | no (stock base) |
| Status | quantized |
| Quant types | FP8 (E4M3) |
| Sizes | safetensors (fp8) 305.8 GiB in 62 files |
| Circuits mode | `pending bake`. No `qwencoin-circuits.json` manifest in this repo. The repo ships a separate `model-qwencoin-circuits.safetensors` file that no manifest covers. |
| Runs on now | transformers / vLLM (safetensors). No quantized GGUF in this repo. |
| TensorFold (ROCm, MLX, MPS) | coming. The loaders are in open PRs ([#4](https://github.com/staccDOTsol/TensorFold/pull/4), [#5](https://github.com/staccDOTsol/TensorFold/pull/5), [#6](https://github.com/staccDOTsol/TensorFold/pull/6)); no token has been generated from any checkpoint yet. |
| Quant | Weights GiB | Total GiB | 24 GB | 36 GB | 128 GB Strix Halo |
|---|---:|---:|:-:|:-:|:-:|
| `safetensors fp8` | 305.8 | 305.8 | no | no | no |

## Status of prior claims

The previous card's fleet bookends, generated circuit sections, and the claim that a SHA-256, QWork/1 or Leanify/1 circuit was in the weights are withdrawn for this commit. The gate below is the only status. A card does not make a bake; the forward pass does.

## Gate

| Row | Status | Evidence |
|---|---|---|
| `stock-loader` | pending | Glm5NextForConditionalGeneration exists; full from_pretrained load not run (no STOCK-LOAD.json) |
| `base-identity` | pending | upstream checkpoint is remote metadata only; no local bytes to compare |
| `forward-reads-circuit` | fail | staged checkpoint has no weight map; a construction that produced no tensors is not a bake |
| `sha256-trace` | pending | SHA256-CONFORMANCE.json not present |
| `leanify-trace` | pending | LEANIFY-CONFORMANCE.json not present |
| `node-invariant` | pending | NODE-CONFORMANCE.json not present |
| `card` | pass | card carries all rows |

- **Upstream commit:** `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`
- **Bake commit:** `2a59a760501ad2296468388c2f70509115d16b1a07a06a88423fdff09716a01d`
- **Family:** `Glm5NextForConditionalGeneration` (`model_type: glm5_next`)
- **Format:** `safetensors`
- **Construction:** none: no conversion of this family has passed the gate
- **Chat template:** none upstream
- **Mode:** `card revision (no weights changed)`


## Work List (open)

| Item | Why it is blocking | What closes it |
|---|---|---|
| `host-forward` | the bake must target the bytes and the class that actually run, not the README | read config, layer classes, the stock loader, generate(), and the tool channel for Glm5NextForConditionalGeneration; record the exact forward entry point in the recipe |
| `circuit-site` | the circuit must sit where a stock forward of this family executes it | Mixture-of-experts host: a learned router cannot own the circuit. Put the tensors on a non-routed residual/shared path that the stock forward executes for every token. |
| `circuit-coverage` | SHA-256, QWork/1 and Leanify/1 are all in the bake; a shard for one component is not the rest | place or derive executable tensors for each component (sha256, qwork, leanify) and record their tensor-name ranges in the recipe |
| `tool-slot` | the model must emit sha256(hex) and leanify(fragment) in the family's native tool slot | wire both calls into detected qwen_hermes/qwen_hermes_json tool syntax '<tool_call>{"name":...,"arguments":...}</tool_call>'; do not add a second model or a host-side solver |
| `trace-return` | the kernel's execution is the token trace, returned inside the same generate() | carry IV, padding, rounds, digest for sha256 and kernel steps then derived[]/derived[S]/admitted[S]/reject(rule, idx) for leanify back through the tool response |
| `quantization` | quantizing power-of-two and integer circuit tensors into low-bit formats breaks bit-exactness | keep circuit tensors unquantized in the runtime's dequant path, or execute them before the quantized layers and prove the integer pass survives the round trip |
| `base-integrity` | the bake adds the circuit; it does not retarget, rename, widen or rescale the base | keep every upstream tensor name, dtype, shape and byte content; add new tensors only |
| `conformance-sha256` | sha256 is not proven by a shard hash | produce SHA256-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-leanify` | leanify is not proven by a shard hash | produce LEANIFY-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-node` | node is not proven by a shard hash | produce NODE-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `recipe-persist` | a family is not invented twice | save bake/recipes/glm5nextforconditionalgeneration.json beside the baker once the construction passes the gate |

## Non-Claims

- Not a model that finds proofs it could not already propose. The base model proposes and stays untrusted; the baked layers are the kernel.
- Not a check of English and not a classifier of whether a sentence was philosophy.
- Not a decision procedure for which axioms are the right ones; `derived[S]` keeps `S` attached.
- Not Mathlib, tactics, or the elaborator compiled into weights.
- Not Solana, custody, consensus, or a new chain.
- Not "the model trusts itself more." It trusts itself on a narrower set: kernel-accepted terms, axioms still showing.

## License

Upstream license terms are preserved verbatim (preserved per upstream [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)). All rights and acceptable-use restrictions of the upstream model license apply.
