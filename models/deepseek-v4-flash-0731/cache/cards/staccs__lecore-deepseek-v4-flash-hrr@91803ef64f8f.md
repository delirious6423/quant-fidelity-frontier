---
library_name: transformers
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
license: mit
pipeline_tag: text-generation
language:
- en
tags:
- lecore
- hrr
- holographic
- deepseek
- deepseek-v4-flash
- memory
- overlay
- sidecar
- open-bake
---

[![FullStacc Radio — Night Shift 24/7. Listen live.](https://fullstacc.fun/hero.svg)](https://fullstacc.fun)

▶ **[Listen live — FullStacc Radio 24/7](https://fullstacc.fun)** · [Embed the player](https://fullstacc.fun/embed) · [Stream URL](https://fullstacc.fun/stream)

---


# staccs/lecore-deepseek-v4-flash-hrr (open bake)

Open bake for [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731). **Not Qwencoin. Not Leanify.**

**Bake status: OPEN.** The circuit is not proven in the weights that run on this commit, so this repository carries neither name. The work list is the artifact until the gate is green.

## Repository facts

| | |
|---|---|
| Base model | [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) |
| Abliterated | no (stock base) |
| Status | no safetensors/GGUF weights |
| Quant types | HRR gates |
| Sizes | safetensors (fp8) 0.99 GiB in 1 file |
| Circuits mode | `pending bake`. No `qwencoin-circuits.json` manifest in this repo. The repo ships a separate `model-qwencoin-circuits.safetensors` file that no manifest covers. |
| Runs on now | no weights in this repo yet. |
| TensorFold (ROCm, MLX, MPS) | coming. The loaders are in open PRs ([#4](https://github.com/staccDOTsol/TensorFold/pull/4), [#5](https://github.com/staccDOTsol/TensorFold/pull/5), [#6](https://github.com/staccDOTsol/TensorFold/pull/6)); no token has been generated from any checkpoint yet. |
| Quant | Weights GiB | Total GiB | 24 GB | 36 GB | 128 GB Strix Halo |
|---|---:|---:|:-:|:-:|:-:|
| `safetensors fp8` | 0.99 | 1.66 | yes | yes | yes |

## Model usage and measurements

Sections retained from the previous card where they describe the model, not the circuit.

## How to use

**Product path (what we serve):** point any OpenAI client at `https://lecore-front.fly.dev/v1`, model `deepseek-v4-flash`, issued key. Cursor: Settings → Models → OpenAI API Key on, **Override OpenAI Base URL** = `https://lecore-front.fly.dev/v1`, add custom model `deepseek-v4-flash` (not a name that contains `gpt-`). First chat after idle can take minutes.

**Weights path (this repo):** overlay only. Do not serve these files as a full 48-shard model.

1. **Get stock Flash** (MIT, 48 shards) from [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731).
2. **Drop this overlay’s patched shard on top** (see below).
3. **Sit behind a leCore gateway** if you want spill / bind / sticky. Overlay rows alone do not retrieve 99M words.
4. Optional `X-HRR-Thread` isolates lab runs. `X-HRR-Sticky: off` is the amnesia control.

### Apply the overlay (do not download 48 shards twice)

```bash
# stock Flash
huggingface-cli download deepseek-ai/DeepSeek-V4-Flash-0731 \
  --local-dir ./DeepSeek-V4-Flash-0731

# this overlay (~1.0 GiB)
huggingface-cli download staccs/lecore-deepseek-v4-flash-hrr \
  --local-dir ./lecore-deepseek-v4-flash-hrr

# replace ONLY shard 00001 (embed.weight). keep the other 47.
cp ./lecore-deepseek-v4-flash-hrr/model-00001-of-00048.safetensors \
   ./DeepSeek-V4-Flash-0731/model-00001-of-00048.safetensors
cp ./lecore-deepseek-v4-flash-hrr/lecore.json ./DeepSeek-V4-Flash-0731/lecore.json

# serve the stock dir (now with patched embed)
vllm serve ./DeepSeek-V4-Flash-0731 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --enable-expert-parallel
```

Serve recipe that was live on Vast `47588973` (2×H200, Hopper-safe, `max_model_len` 32768): symlink the official tree, **copy only** the patched `model-00001-of-00048.safetensors` into the serve dir. Do not copy 156G.

Hopper note: official DeepGEMM MegaMoE / FP4 indexer flags are Blackwell. This overlay was served **without** `--moe-backend deep_gemm_mega_moe` and without `use_fp4_indexer_cache`.

## Provenance

- Base: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731
- Live door: https://lecore-front.fly.dev/v1 (Fly responder → RunPod `7kams7pp6wy6n9`, 2×H200 / 2×RTX PRO 6000 Blackwell, volume `1kah2lfyvc` CA-MTL-3)
- Overlay built + served: Vast instance `47588973` (`lecore-flash-serve`, 2×H200), 2026-08-12
- 99M-word Wikipedia BIND+ASK: context `ctx_01KZXPPMVRM2RAJJW2V9NX3C6X`, `gpu_tokens=938`, 2026-08-13
- SIG DIFF: `/workspace/tooling-post-api/flash-memory-sigdiff-20260812.md` (run `SIGD-6EF1FF5EAF`)
- Capability live runs: [PR #4](https://github.com/staccDOTsol/leCore/pull/4)
- KV spill prove: `/workspace/lecore/gateway/kv_spill_prove.json` (`needle_recalled=true`, `spill_tokens_est=6296298`, `prompt_tokens=2090`, `kv_spill=true`)
- WIP lock: `/workspace/tooling-post-api/flash-og-vs-ours-WIP.md`
- Operator: stacc / staccs (2026-08-12 / 2026-08-13)

## Status of prior claims

The previous card's fleet bookends, generated circuit sections, and the claim that a SHA-256, QWork/1 or Leanify/1 circuit was in the weights are withdrawn for this commit. The gate below is the only status. A card does not make a bake; the forward pass does.

## Gate

| Row | Status | Evidence |
|---|---|---|
| `stock-loader` | pending | DeepseekV4ForCausalLM exists; full from_pretrained load not run (no STOCK-LOAD.json) |
| `base-identity` | pending | upstream checkpoint is remote metadata only; no local bytes to compare |
| `forward-reads-circuit` | fail | staged checkpoint has no weight map; a construction that produced no tensors is not a bake |
| `sha256-trace` | pending | SHA256-CONFORMANCE.json not present |
| `leanify-trace` | pending | LEANIFY-CONFORMANCE.json not present |
| `node-invariant` | pending | NODE-CONFORMANCE.json not present |
| `card` | pass | card carries all rows |

- **Upstream commit:** `7872f01b1d1fe23eabc4c98b48bffcef5a386062`
- **Bake commit:** `d4bebccc7cf95a2cbcf4f67047ab3620969c3d22a2a58b9c7c054cc5858bb61c`
- **Family:** `DeepseekV4ForCausalLM` (`model_type: deepseek_v4`)
- **Format:** `safetensors`
- **Construction:** none: no conversion of this family has passed the gate
- **Chat template:** none upstream
- **Mode:** `card revision (no weights changed)`


## Work List (open)

| Item | Why it is blocking | What closes it |
|---|---|---|
| `host-forward` | the bake must target the bytes and the class that actually run, not the README | read config, layer classes, the stock loader, generate(), and the tool channel for DeepseekV4ForCausalLM; record the exact forward entry point in the recipe |
| `circuit-site` | the circuit must sit where a stock forward of this family executes it | Mixture-of-experts host: a learned router cannot own the circuit. Put the tensors on a non-routed residual/shared path that the stock forward executes for every token. |
| `circuit-coverage` | SHA-256, QWork/1 and Leanify/1 are all in the bake; a shard for one component is not the rest | place or derive executable tensors for each component (sha256, qwork, leanify) and record their tensor-name ranges in the recipe |
| `tool-slot` | the model must emit sha256(hex) and leanify(fragment) in the family's native tool slot | wire both calls into no chat template / no native tool slot detected upstream; do not add a second model or a host-side solver |
| `trace-return` | the kernel's execution is the token trace, returned inside the same generate() | carry IV, padding, rounds, digest for sha256 and kernel steps then derived[]/derived[S]/admitted[S]/reject(rule, idx) for leanify back through the tool response |
| `quantization` | quantizing power-of-two and integer circuit tensors into low-bit formats breaks bit-exactness | keep circuit tensors unquantized in the runtime's dequant path, or execute them before the quantized layers and prove the integer pass survives the round trip |
| `base-integrity` | the bake adds the circuit; it does not retarget, rename, widen or rescale the base | keep every upstream tensor name, dtype, shape and byte content; add new tensors only |
| `conformance-sha256` | sha256 is not proven by a shard hash | produce SHA256-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-leanify` | leanify is not proven by a shard hash | produce LEANIFY-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `conformance-node` | node is not proven by a shard hash | produce NODE-CONFORMANCE.json by running the fixed vectors on this exact commit; rows 4-6 fail closed without it |
| `recipe-persist` | a family is not invented twice | save bake/recipes/deepseekv4forcausallm.json beside the baker once the construction passes the gate |

## Non-Claims

- Not a model that finds proofs it could not already propose. The base model proposes and stays untrusted; the baked layers are the kernel.
- Not a check of English and not a classifier of whether a sentence was philosophy.
- Not a decision procedure for which axioms are the right ones; `derived[S]` keeps `S` attached.
- Not Mathlib, tactics, or the elaborator compiled into weights.
- Not Solana, custody, consensus, or a new chain.
- Not "the model trusts itself more." It trusts itself on a narrower set: kernel-accepted terms, axioms still showing.

## License

Upstream license terms are preserved verbatim (preserved per upstream [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731)). All rights and acceptable-use restrictions of the upstream model license apply.
