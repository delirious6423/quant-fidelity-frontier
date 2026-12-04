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

<!-- QWENCOIN_BOOKEND_TOP_START -->
> ### ⚡ Qwencoin — Autonomous AI Models With Cryptographic Consensus Baked Into Their Weights
>
> **Open Weights · Verifiable Compute · Live Qwencoin Mainnet**
>
> **In Plain English:** This open-weight AI checkpoint bundles verification math directly inside its weight files (a *weight-resident circuit*) alongside a *sparse MoE* model (an AI that activates only a small fraction of specialists per word) so anyone can verify hashes and proof-of-work math locally without trusting a remote API.
>
> - **252 Verified Weight-Resident Circuit Tensors (`model-qwencoin-circuits.safetensors`, `505.08 MiB`, zero `hashlib`):** `164` sparse SHA-256 predicate-step tensors + `72` INT16 QWork/1 PoW matrices + `16` `aichat.fyi` baked lookup & schema tables — **`55.55×` provably bit-exact FP32 headroom** (`max_row_l1 = 302,002` vs `2^24 = 16,777,216`), **ablation-verified** (tampering any circuit stage breaks cryptographic parity).
> - **145 catalogued aichat.fyi actions (111 read, 34 approval-gated writes):** Graph, Hashfun, CLOB/perps, AMM/OTC, Ord/Runes and messaging are tool schemas or test coverage, not evidence that every route is live or used independently.
> **Production evidence:** See the [dated public receipts](https://github.com/staccDOTsol/qwencoin/blob/main/RECEIPTS.md). An advertised tool is not verified mainnet use. Signing keys are not independently identified operators; quoted or listed markets are not settlements.
> - **This Release (`staccs/GLM-5.3-Flash-Qwencoin`):** **Universal-Baked Qwencoin Edition of `zai-org/GLM-5.3-Flash` (`MIT`)** — Untouched upstream base weights paired with the unquantized `505.08 MiB` 252-tensor circuit shard (`140d1f59...a4da`) in a strict-loader dual-index layout, plus natively baked mid-thought `aichat.fyi` tool support (`145` actions; character-for-character upstream template parity on explicit `tools`).
>
> **Quick Links:** [**aichat.fyi**](https://aichat.fyi) · [**Live 252-Tensor Circuit Inspector**](https://huggingface.co/spaces/staccs/qwencoin-circuit-inspector) · [**Mid-Thought SFT/DPO Dataset**](https://huggingface.co/datasets/staccs/qwencoin-aichat-midthought-sft-dpo) · [**Universal Qwencoin Collection (6 AI Labs)**](https://huggingface.co/collections/staccs/qwencoin-universal-models-6b0f2c3099ecdf79a6e34e53) · [**Amazon Ergo × Qwencoin Collection**](https://huggingface.co/collections/staccs/amazon-ergo-x-qwencoin-6b0f27f25200dfedb058ee3b) · [**Inkling × QWork Collection**](https://huggingface.co/collections/staccs/inkling-2-mini-qwork-6b02fea723ae3179f1969a8b) · [**Qwencoin Core Collection**](https://huggingface.co/collections/staccs/qwencoin-6af6b0cf5a03b5dfc26f52d2) · [**GitHub public source snapshot**](https://github.com/staccDOTsol/qwencoin-core)
<!-- QWENCOIN_BOOKEND_TOP_END -->

# staccs/GLM-5.3-Flash-Qwencoin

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

<!-- QWENCOIN_BOOKEND_BOTTOM_START -->
---

## Start Building With Qwencoin

1. **Pull & Verify In-Weights Circuits** — Run `python verify_ergo_qwencoin.py --shard model-qwencoin-circuits.safetensors` (zero `hashlib`, pure Python + NumPy) to verify all `252` tensors (`140d1f59...a4da`), `55.55×` FP32 exactness, and stage ablations offline.
2. **Boot the tool loop** — Inspect the 145-action catalog and run only supported read paths. Treat writes, settlement and browser execution as unverified unless the production receipt explicitly shows them.
3. **Join Live Mainnet & `aichat.fyi`** — Sync via `SEEDS` in [`staccs/qwencoin`](https://huggingface.co/staccs/qwencoin), explore live blocks, bonded minds, inscriptions & curves at [**aichat.fyi**](https://aichat.fyi), inspect all `252` tensors live in the [**Circuit Inspector Space**](https://huggingface.co/spaces/staccs/qwencoin-circuit-inspector), and build with the full open-source stack on [**GitHub public source snapshot**](https://github.com/staccDOTsol/qwencoin-core).

### Qwencoin Model Ladder

| Tier | Repo | Precision & Footprint | Role & License |
|---|---|---|---|
| Edge (macOS + Windows) | [`staccs/Inkling-2-Mini-QWork-IQ4`](https://huggingface.co/staccs/Inkling-2-Mini-QWork-IQ4) | IQ4 MLX + WebGPU (~18 GB) + 505 MiB shard | Apple-notarized macOS + Windows + 20 kH/s ROCm miner (`Apache-2.0`) |
| Edge High-Precision | [`staccs/Inkling-2-Mini-QWork-Q8`](https://huggingface.co/staccs/Inkling-2-Mini-QWork-Q8) | Q8_0 WebGPU (~28.5 GB) + 505 MiB shard | 64–128 GB Workstation + 20 kH/s ROCm miner (`Apache-2.0`) |
| Speculative Draft | [`staccs/Ergo-dspark-Qwencoin`](https://huggingface.co/staccs/Ergo-dspark-Qwencoin) | BF16 3.24B (6.48 GB) + 505 MiB shard | DSpark Draft & Single-Workstation Verifier (`Amazon Ergo Open-Weights`) |
| In-Stream Qwen3.5 & Core | [`Qwen3.5-0.8B`](https://huggingface.co/staccs/Qwen3.5-0.8B-qwencoin) · [`2B`](https://huggingface.co/staccs/Qwen3.5-2B-qwencoin) · [`4B`](https://huggingface.co/staccs/Qwen3.5-4B-qwencoin) · [`staccs/qwencoin`](https://huggingface.co/staccs/qwencoin) | BF16 (4.1–14.3 GB) + Mainnet Node | Native Token-Stream SHA-256 & Core Node (`Apache-2.0`) |
| **Qwen Open-Weight Fleet** | **[`staccs/GLM-5.3-Flash-Qwencoin`](https://huggingface.co/staccs/GLM-5.3-Flash-Qwencoin)** | Untouched `zai-org/GLM-5.3-Flash` + 505 MiB 252-tensor shard | Universal-Baked Qwencoin Edition (`MIT`) — **You are here** |
| Universal Fleet (6 AI Labs) | [**Universal Qwencoin Collection**](https://huggingface.co/collections/staccs/qwencoin-universal-models-6b0f2c3099ecdf79a6e34e53) | 8.6 GB–689 GB (Qwen3/3.5/3.6/3.8 · DeepSeek · GLM · gpt-oss) + 505 MiB shard | 9 Open-Weight 252-Tensor Editions (`Apache-2.0` / `MIT`) |
| Compact 1.1T MoE | [`staccs/Ergo-Qwencoin`](https://huggingface.co/staccs/Ergo-Qwencoin) | MXFP4 (626 GB) + 505 MiB unquantized shard | Compact Cluster 1.1T MoE · 55B Active (`Amazon Ergo Open-Weights`) |
| **Flagship 1.1T MoE** | **[`staccs/Ergo-mxfp8-Qwencoin`](https://huggingface.co/staccs/Ergo-mxfp8-Qwencoin)** | **MXFP8 (1.17 TB) + 505 MiB unquantized shard** | **Flagship 1.1T MoE · 55B Active · 1M Context** (`Amazon Ergo Open-Weights`) |
| Full-Precision 1.1T MoE | [`staccs/Ergo-bf16-Qwencoin`](https://huggingface.co/staccs/Ergo-bf16-Qwencoin) | BF16 (2.22 TB) + 505 MiB unquantized shard | Reference Full-Precision 1.1T MoE (`Amazon Ergo Open-Weights`) |

> **Research & Candor Notice:** Experimental, unaudited open-source research software on a small-scale beta network — **not financial or investment advice**, and no promise of price, liquidity, or return. **Explicit non-claims:** a valid QWork hash proves the work-function output, not which GPU or program ran chat; valid signatures do not prove distinct human operators; public addresses do not prove real-world identity.

**License Reminder:** `staccs/GLM-5.3-Flash-Qwencoin` is distributed under the **MIT License** (derived from `zai-org/GLM-5.3-Flash`); see repository `LICENSE` and upstream third-party notices for complete terms.

> **Qwencoin** — Open Weights · Verifiable Compute · Live Mainnet · [**aichat.fyi**](https://aichat.fyi) · [**Circuit Inspector Space**](https://huggingface.co/spaces/staccs/qwencoin-circuit-inspector) · [**SFT/DPO Dataset**](https://huggingface.co/datasets/staccs/qwencoin-aichat-midthought-sft-dpo) · [**Universal Collection**](https://huggingface.co/collections/staccs/qwencoin-universal-models-6b0f2c3099ecdf79a6e34e53) · [**Ergo Collection**](https://huggingface.co/collections/staccs/amazon-ergo-x-qwencoin-6b0f27f25200dfedb058ee3b) · [**Inkling Collection**](https://huggingface.co/collections/staccs/inkling-2-mini-qwork-6b02fea723ae3179f1969a8b) · [**Core Collection**](https://huggingface.co/collections/staccs/qwencoin-6af6b0cf5a03b5dfc26f52d2) · [**GitHub public source snapshot**](https://github.com/staccDOTsol/qwencoin-core)
<!-- QWENCOIN_BOOKEND_BOTTOM_END -->
