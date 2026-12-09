---
library_name: transformers
base_model: zai-org/GLM-5.3-Flash
license: mit
pipeline_tag: image-text-to-text
language:
- en
- zh
tags:
- qwencoin
- sha256
- qwork
- weight-resident-circuits
- leanify
- tensorfold
---

# staccs/GLM-5.3-Flash-Qwencoin

<!-- qwencoin:top -->
**GLM-5.3-Flash-Qwencoin** is part of the QwenCoin fleet, with [TensorFold](https://github.com/staccDOTsol/TensorFold) as the engine. Facts below come from this repo's file list, its `config.json` and the fleet index (2026-12-09).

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

Fit tier, weights only. The KV cache could not be sized: no usable attention config in this repo or its base. Budget is tier size minus 2 GiB; the 128 GB Strix Halo uses its measured 107.87 GiB HIP pool.

| Quant | Weights GiB | Total GiB | 24 GB | 36 GB | 128 GB Strix Halo |
|---|---:|---:|:-:|:-:|:-:|
| `safetensors fp8` | 305.8 | 305.8 | no | no | no |
<!-- /qwencoin:top -->

<!-- LEANIFY_4LAYERS_START -->
> **Beyond "Lean in models" ([specs `00`..`06`](https://github.com/staccDOTsol/qwencoin/tree/main/leanify/spec) | [14 live traces](https://huggingface.co/datasets/staccs/leanify-1-samples) | [kernel & receipts](https://huggingface.co/staccs/Leanify-1-Kernel)):** The base LLM stays an untrusted proposer. The Leanify/1 warrant shard checks all 4 layers of agent reasoning:
> 1. **Reasoning construction:** prose never earns trust; relied-upon sentences must match `canonical(type)` byte-for-byte on a resident SHA-256 verdict ledger, and `reject(rule, idx)` forces repair or withdrawal.
> 2. **Premise & axiom choice:** assumptions stay hash-pinned on `derived[S]` (`admitted[S]` is debt; dropping `S` breaks the trace); `select_axioms` tests fuel-bounded consistency, charter coverage, and minimality, returning `no_pick` (intersection only) on ties.
> 3. **Problem framing & judging assumptions:** acts require an explicit finite `Game G` (exact `Rat` payoffs, hidden info sets, off-path leaves, `(channel, collapse, intensity, enforceability)`). Assumptions about other actors or Nature are strategies inside `G`; changing payoffs or dropping branches breaks `SHA-256(encodeGame(G))`.
> 4. **Solution criteria & action gates:** compiled exact-rational `nash_step` (`BestReply(tau) < Dominant < PureNash < MixedNash(k)`) over `Hold` (`live`), `Endorse` (`closing`), and `Exercise` (`done`, only when exercise beats option value), plus custody (`BIP340` + `permitted(payload)`) and `valid_vote` gates.
<!-- LEANIFY_4LAYERS_END -->

Weight-resident **Qwencoin** consensus circuits baked alongside [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`) using `qwencoin-universal-baker`.

## Architecture & Packaging

| Field | Value |
|---|---|
| Target Repository | `staccs/GLM-5.3-Flash-Qwencoin` |
| Upstream Base Model | [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`) |
| Architecture / Model Type | `Glm5NextForConditionalGeneration` (`model_type: glm5_next`, `hidden_size: n/a`, `layers: n/a`, `vocab_size: n/a`) |
| Base Weight Precision | `fp8` |
| Base Model Weights | `76108` tensors across `62` shard(s) (328.33 GB, untouched — 0 bits modified) |
| Qwencoin Circuit Shard | `model-qwencoin-circuits.safetensors` (505.08 MiB (529,619,912 bytes), `252` unquantized tensors: `164` `sha256.*` F32/I32 + `72` `qwork.v1.*` I16 + `16` `qwencoin.aichat_fyi.*` U64/I32/U8) |
| Circuit Shard SHA-256 | `140d1f59087adc50e43c045aadcbe0b4801367c35b53dca33028fe2c03d2a4da` |
| Unified Tensor Count | `76360` tensors (`model.merged.safetensors.index.json`) |
| Loader Layout | `dual-index-strict-safe` (`model.safetensors.index.json` + `qwencoin-circuits.safetensors.index.json`) |
| Distribution Mode | `full` |
| Chat Template | Baked (`qwen_hermes` / `qwen_hermes_json`, `50` Qwencoin + aichat.fyi tools, active mid-thought grounding, syntax `<tool_call>{"name":...,"arguments":...}</tool_call>`, explicit `tools` 100% stock-identical) |
| Upstream License | [`LICENSE`](LICENSE) (`sha256:30b85b6b9659...`) |

## Loader-Safe Dual-Index Layout

Quantizing SHA-256 predicate-step weights or QWork/1 INT16 matrices into low-bit formats breaks bit-exact consensus. Instead, this repository keeps every upstream base tensor bit-identical and ships the unquantized circuit shard (`model-qwencoin-circuits.safetensors`) alongside a strict-loader-safe dual-index layout:

1. `model.safetensors.index.json` — strictly scoped to upstream base weights only, so stock **vLLM**, **SGLang**, and **Transformers** load the base model with zero unexpected-key errors.
2. `qwencoin-circuits.safetensors.index.json` — standard safetensors index mapping all `252` consensus circuit tensors (`164` `sha256.*` F32/I32 + `72` `qwork.v1.*` I16 + `16` `qwencoin.aichat_fyi.*` U64/I32/U8) to `model-qwencoin-circuits.safetensors`.
3. `model.merged.safetensors.index.json` — unified inspection index combining base + circuit weight maps (zero tensor name collisions).
4. `config.json` — preserves every upstream field verbatim and adds a top-level `"qwencoin"` descriptor block.

## Qualification Receipt

- **Circuit qualification verdict:** `PASS`
- **SHA-256 intact vectors:** `53` tested, `0` mismatches (121-byte rejected; 4/4 stage ablations verified)
- **QWork/1 golden vectors & round-trip:** `qwork_roundtrip_match=True` (`sha256:8f53884f7727e80b86f3ddf288d3c3f0f998f1c63b8cd4f0bdad182ddd3f2c03`)
- **Receipt file:** `QWENCOIN-BAKE-MANIFEST.json` + `circuits-shard-receipt.json`

## Verification Scope (Honesty Boundary)

- **Verified locally:** Canonical `model-qwencoin-circuits.safetensors` (`sha256:140d1f59087adc50e43c045aadcbe0b4801367c35b53dca33028fe2c03d2a4da`), exact byte-for-byte `qwork.bin` reconstruction (`sha256:8f53884f7727e80b86f3ddf288d3c3f0f998f1c63b8cd4f0bdad182ddd3f2c03`), canonical `sha256-plan.gguf` lineage (`sha256:0770b859b222be356fd8c9ebe830316165bec5b750ff83eabf1ef1cd91368c86`), dual-index tensor disjointness, chat template baking & explicit-`tools` stock parity, and verbatim upstream license preservation.
- **Unmodified upstream base weights:** All base model weights originate directly from [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) without weight modification or re-training; serving the base LLM requires hardware appropriate for the upstream model's architecture and precision.

## License

Upstream license terms are preserved verbatim in this repository ([`LICENSE`](LICENSE) (`sha256:30b85b6b9659...`)). All rights and acceptable-use restrictions of the upstream model license apply.

<!-- LEANIFY_WARRANT_SHARD_START -->

## Leanify/1 Warrant Shard (Enabled by Default)

This repository ships with the **Leanify/1** weight-resident Lean 4 kernel warrant shard ([`staccs/Leanify-1-Kernel`](https://huggingface.co/staccs/Leanify-1-Kernel)) baked alongside all existing model weights and Qwencoin circuits (zero bits of existing base weights, Qwencoin circuits, or GGUF files were modified).

| Field | Value |
|---|---|
| Warrant Shard | `model-leanify-circuits.safetensors` (`2,510,318,232` bytes, `242` tensors: `240` `leanify.chip.*` BF16 + `2` `leanify.fw.*` U32/U8) |
| Shard SHA-256 | `56f531b05524577305bededca4a66d190f861cc3c9c2da0a3f7db0b4fdbf7beb` |
| Tensor Index & Receipt | [`leanify-circuits.safetensors.index.json`](leanify-circuits.safetensors.index.json), [`leanify-shard-receipt.json`](leanify-shard-receipt.json) |
| RV32 Chip Circuit | `17` layers, `2679` dims, `195` heads, `42014` FFN units, `128` KB RAM (`RV32IM+Zba`, stock `Qwen3_5ForCausalLM`) |
| Kernel Firmware | `lk_dyn.elf` (`sha256:9cf9a1a875c4c0f7fb521396b29f540ceb678c72696c94b8a140d71528df464d`, `ROM=170,212` B, `drom_dynamic=True`) |
| Pinned References | Lean `v4.36.0` (`611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9`), `nanoda` `0.4.17`, LKB v`2` |
| Pins Table SHA-256 | `4ad67ee9b5ec41bd45aded3c6476bf3cc714803d1080fa89bbb99a864c3b7a6f` |
| Audited Chip Replays | `19,904,894` token positions checked across `17` RV32 chip replays (`fastir, check=True`), `0` wrong |
| Kernel & Samples | [`staccs/Leanify-1-Kernel`](https://huggingface.co/staccs/Leanify-1-Kernel) / [`staccs/leanify-1-samples`](https://huggingface.co/datasets/staccs/leanify-1-samples) |

`model.merged.safetensors.index.json` combines base weights (+ Qwencoin circuits if present) + Leanify tensors (collision-checked); `model.safetensors.index.json` remains strictly base-only. The default chat template includes the `leanify` tool alongside existing Qwencoin tools and the mandatory Leanify claim-channel preface, while preserving explicit `tools=[]` stock behavior character-for-character.

### Leanify/1 Non-Claims (`spec/00` §8, `spec/01`)

Leanify/1 is a **warrant shard**, not a fine-tune. The base model proposes; the compiled Lean 4 kernel shard disposes. Self-trust is not prose (`derived[]` / `derived[S]` only; `admitted[S]` is debt; `reject(rule, idx)` is never a premise).

- Not a model that finds proofs it could not already propose (except within the pinned fuel-bounded search fragment).
- Not a check of English, and not a neural classifier of whether a sentence was philosophy.
- Not a decision procedure for which philosophical axioms are the right ones; axioms stay printed on derived[S].
- Not Mathlib, tactics, or the C++ elaborator compiled into weights; Mathlib is warranted replay input.
- Not a Solana node or chain; only pinned pure slices are baked alongside equivalence theorems.
- Not custody keys, consensus replacement, or a new work function; QWork remains the work function.
- Not a model that trusts itself more by tone; self-trust grows strictly by kernel-checked theorems and shrinks by hashed rollback.

<!-- LEANIFY_WARRANT_SHARD_END -->

<!-- qwencoin:bottom -->
---

**QwenCoin**: [github.com/staccDOTsol/qwencoin](https://github.com/staccDOTsol/qwencoin) · **TensorFold**: [github.com/staccDOTsol/TensorFold](https://github.com/staccDOTsol/TensorFold) · pay-per-inference over x402 at [aichat.fyi](https://aichat.fyi) · [Hugging Face staccs](https://huggingface.co/staccs) · [GitHub staccDOTsol](https://github.com/staccDOTsol)

TensorFold port: covered (FP8 E4M3 covered). Provenance: base `zai-org/GLM-5.3-Flash`, published as `staccs/GLM-5.3-Flash-Qwencoin`, last modified 2026-12-08.

No throughput numbers are published for this checkpoint.
<!-- /qwencoin:bottom -->

<!-- STACC_PROFILE_FUNNEL_START -->
---
*Maintained by [Jarett Dunn (stacc)](https://huggingface.co/staccs). Custom MoE quantization, signed local runtimes, and weight-resident Lean 4 verification circuits: [staccs/work](https://huggingface.co/spaces/staccs/work).*
<!-- STACC_PROFILE_FUNNEL_END -->
