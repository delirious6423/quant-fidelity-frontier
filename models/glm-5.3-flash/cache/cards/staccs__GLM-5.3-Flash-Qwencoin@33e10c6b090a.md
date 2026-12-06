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
---

# staccs/GLM-5.3-Flash-Qwencoin

<!-- QWENCOIN_BOOKEND_TOP_START -->
> **A notary inside the forward pass, plus weight-resident SHA-256 and QWork/1 consensus.**
> **The model proposes. The shard disposes.**
> **Self-trust becomes a token, not a tone. The non-claims are the product.**

Built alongside unmodified [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (`0` base bits modified, strict-loader-safe for stock vLLM, SGLang, and Transformers). Qwencoin's consensus circuits (`SHA-256`, `QWork/1`) and the **Leanify/1** Lean 4 warrant shard ship by default in exact power-of-two / integer side shards: zero fine-tuning, zero learned verifier weights.

| Product Capability | What Ships in the Weights & Stream |
|---|---|
| **Quoted assistants** | A chat you can cite, because a citation is a kernel verdict (`derived[]` or `derived[S]`), never a fluent paragraph. Prose, however confident, is never a premise. |
| **Axiom packages** | Math, logic, policy, and philosophical theories enter as named, hashed axiom sets. `derived[S]` keeps `S` on the label; dropping `S` later in the stream is a broken trace. |
| **Actions with the judgment attached** | Spending, custody signing, vote gossip, and game-theoretic position acts require a matching prior `derived` warrant in the same stream. The shard holds no keys; the node refuses to move without the warrant. |
| **Insurance-grade split** | The proposer is an ordinary open-weights LLM. The checker is a compiled Lean 4 kernel (`v4.36.0` + `nanoda 0.4.17`) alongside bit-exact weight-resident `SHA-256` & `QWork/1`. **You insure the warrant, not the personality.** |

*The metric is fewer held claims. The demo is a model withdrawing a step it would have kept.*
<!-- QWENCOIN_BOOKEND_TOP_END -->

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

<!-- QWENCOIN_BOOKEND_BOTTOM_START -->
---

> *"You don't get a wiser model. You get a model whose reasons can be replayed by someone who does not trust it, and whose philosophical conclusions cannot forget which axioms they rented."*

### Bake Any Open-Weights HF Model in Under 60 Seconds (Zero Local Base Weight Download)

```bash
python bake/qwencoin_bake.py bake \
  --upstream-repo Qwen/Qwen3-32B \
  --target-repo your-org/Qwen3-32B-Qwencoin \
  --circuits-receipt ergo/circuits-shard-receipt.json \
  --circuits-source-repo staccs/Ergo-dspark-Qwencoin \
  --leanify-receipt leanify/receipts/bake/leanify-shard-receipt.json \
  --leanify-source-repo staccs/Leanify-1-Kernel \
  --out-dir ./staged/Qwen3-32B-Qwencoin --mid-thought --publish
```

### Explore the Leanify/1 & Qwencoin Ecosystem

- **Leanify HF Collection:** [staccs/leanify](https://huggingface.co/collections/staccs/leanify-6b14afe133d79537dcc10c04)
- **Canonical Leanify/1 Warrant Shard & Receipts:** [staccs/Leanify-1-Kernel](https://huggingface.co/staccs/Leanify-1-Kernel)
- **8-Category Kernel-Checked Samples Dataset:** [staccs/leanify-1-samples](https://huggingface.co/datasets/staccs/leanify-1-samples)
- **Source Code, Formal Specs & Universal Bakers:** [staccdotsol/qwencoin](https://github.com/staccdotsol/qwencoin)
<!-- QWENCOIN_BOOKEND_BOTTOM_END -->
