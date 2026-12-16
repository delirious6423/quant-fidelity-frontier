---
license: mit
license_link: LICENSE
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- deepseek-v4.1
- moe
- quantized
- trellis
- q2.5t
- apple-silicon
- speculative-decoding
- dspark
---

# mavis-ai/DSv4.1F-1017-Q2.5T

Q2.5T build of DeepSeek-V4.1-Flash-1017 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) for **R.E.V.I.S.** on Apple silicon, with its DSpark block drafter. Its two n-gram (Engram) tables are a separate repository, **`mavis-ai/DSv4.1F-1017-NGram`, which is required**: download it and place it beside this directory.

mavis-ai claims no ownership of this model. It is a quantized derivative of the official DeepSeek-V4.1-Flash-1017 checkpoint; all rights in the underlying model remain with its original authors, and it is redistributed under the MIT License (`LICENSE`). It is not a fine-tune: no training of any kind was applied. Source revision: `1bae0e1088993b9b82de08f59de5be5a34e42170` (the official release: MXFP4 routed experts, FP8 and BF16 for the rest; there is no BF16 release).

> **Compatibility.** The routed experts are stored as trellis-coded tensors (`.trellis`, `.suh`, `.svh`) in a paired code that needs its own decoding computation, and the head and three attention projections are trellis-coded too. This model therefore needs Q.E.L.V.A.R.I., the R.E.V.I.S. inference engine: it runs in **R.E.V.I.S. v1.3.4 and later**, whose built-in inference engine, **Q.E.L.V.A.R.I.**, provides the kernels; this layout (the n-gram tables in `mavis-ai/DSv4.1F-1017-NGram` beside the pack) needs **R.E.V.I.S. v1.3.5 and later**.

## Acknowledgements

- **DeepSeek-AI**, for [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), the model this repository is made from.

## R.E.V.I.S.

This model is made for **R.E.V.I.S.**, a 100% local Cognitive OS for Multi-Agentic AI on Mac. This model is supported from **R.E.V.I.S. v1.3.4**.

- **🌐 Official Website:** [https://mavis-ai.co.jp/revis/](https://mavis-ai.co.jp/revis/)
- **🐦 Follow our updates on X:** [@mavis_ai_jp](https://x.com/mavis_ai_jp)

## Summary

- **Base model:** DeepSeek-V4.1-Flash-1017 (multimodal mixture-of-experts model; 40 layers, hidden size 5120, 384 routed experts with 6 active per token plus 1 shared expert, expert intermediate size 2304, vocabulary 129280, context length 1048576; Engram n-gram memory on layers 1 and 14; a 32-layer vision tower)
- **Input:** text, images
- **Format:** Q2.5T: routed experts at 2.50 bits per weight in a paired trellis code
- **Routed experts (w1 / w2 / w3, 384 experts in each of 40 layers):** trellis-coded, paired code, 2.50 bits per weight
- **DSpark drafter stages' experts (3 stages x 128):** trellis-coded, 3 / 2 / 3 bits per weight
- **Output head, attention `wq_b` / `wo_a` / `wo_b`:** trellis-coded, 6 bits per weight
- **Shared experts, token embeddings:** 6-bit affine, group size 64 (scale and bias re-fitted by least squares)
- **Every other tensor (attention `wq_a` / `wkv`, routers, norms, the vision tower, ...):** as shipped, byte for byte
- **Engram tables (layers 1 and 14):** as shipped: FP8 (E4M3) rows of 256 with an E8M0 scale per 32
- **Weight size:** 182.95 GB (decimal), 170.4 GiB (every root `.safetensors`, the drafter's stages included)
- **n-gram (Engram) tables:** not in this repository: `mavis-ai/DSv4.1F-1017-NGram` (202.76 GB decimal, 188.8 GiB), required, beside this directory
- **Bundled drafter:** DSpark block drafter (3 stages, block size 5): its 26 plain linears 8-bit in `drafts/DeepSeek-V4.1-Flash-DSpark-Q8` (0.64 GB), its other tensors in the `M0` / `M1` / `M2` files
- **KV cache (at run time):** the model's own format: FP8 window rows, FP4 latents and index keys, as the reference stores them

## Bundle layout

```text
.
├── README.md, LICENSE, SHA256SUMS
├── config.json, tokenizer.json, tokenizer_config.json
├── encoding/                                            the official prompt-format reference (encoding.py, tests)
├── model-trellis-L{00..39}-w{1,2,3}-K2.5.safetensors      120 x 1.42 GB    routed experts, paired trellis code
├── model-trellis-M{0,1,2}-w{1,2,3}-K{3,2,3}.safetensors   9 files, 4.55 GB    the drafter stages' experts
├── model-dense-L{00..39}.safetensors                     40 files, 5.44 GB   each layer's non-expert tensors
├── model-dense-M{0,1,2}.safetensors                      3 files, 0.08 GB    the drafter stages' other tensors
├── model-dense-embed.safetensors                         0.54 GB             token embeddings
├── model-dense-head.safetensors                          0.50 GB             output head
├── model-dense-engram-L{01,14}.safetensors               2 files, 0.32 GB    the Engram blocks' projections
├── model-dense-vision.safetensors                        0.97 GB             vision tower and aligner
├── model.safetensors.index.json
├── XQ-STATEMENT.json, dense-receipt.json
├── encode-manifests/, encode-sums/                       records of every trellis encode
└── drafts/
    └── DeepSeek-V4.1-Flash-DSpark-Q8/                    the drafter's 26 plain linears, 8-bit affine (g64), 0.64 GB
```

The routed experts are split by layer and matrix so Q.E.L.V.A.R.I. can map them independently. `SHA256SUMS` lists every file of this repository except itself (1,187 files); check the whole directory against it after a download. The n-gram tables are in `mavis-ai/DSv4.1F-1017-NGram`, whose `engram-artifact.json` pins each table to its source shard of the official release; `XQ-STATEMENT.json`, `dense-receipt.json`, `encode-manifests/` and `encode-sums/` state how every coded tensor was made and which tensors are the release's bytes.

## Quantization (Q2.5T)

The routed experts are re-coded from the release's MXFP4 values; the other coded tensors from its FP8 / BF16 values.

- **Routed experts, 2.50 bits.** The w1 / w2 / w3 matrices of the 384 routed experts in all 40 layers are stored as trellis codes in a paired code (codebook `pair1`, window 16, 40 halfwords per 16 x 16 tile: 2.50 bits per weight at every layer), encoded from the exact F32 values of the shipped MXFP4 weights and stored in the rotated form with sign vectors (`suh`, `svh`). One 16-bit window decodes two weights; `config.json` `q4t_layout.codes."2.5"` states the code field for field, and Q.E.L.V.A.R.I. refuses a pack whose code its kernels do not compile.
- **Drafter stages' experts.** The 128 experts of each of the three DSpark stages are trellis codes at 3, 2 and 3 bits per weight (EXL3-style MCG codebook).
- **Output head, attention `wq_b` / `wo_a` / `wo_b`, 6 bits.** Trellis codes (EXL3-style MCG codebook, window 15, recipe `v3-gss100`).
- **Shared experts and token embeddings, 6-bit.** Affine, group size 64: each group's BF16 scale and bias re-fitted by least squares, every code the nearest of its stored pair.
- **As shipped, byte for byte.** Every other tensor, among them attention `wq_a` / `wkv`, the routers, the norms, the hyper-connection mixing and the vision tower; and the Engram tables, in FP8 as the release ships them.

- **Routed experts (40 layers x 384):** paired trellis code, 2.50 bits per weight
- **Drafter stages' experts (3 x 128):** trellis, 3 / 2 / 3 bits per weight
- **Output head, attention `wq_b` / `wo_a` / `wo_b`:** trellis, 6 bits per weight
- **Shared experts, token embeddings:** 6-bit affine, g64
- **Drafter stages' 26 plain linears:** 8-bit affine, g64
- **Engram tables, every other tensor:** as shipped

## Benchmarks

How far this pack's next-token distribution moves from **its master: DeepSeek-V4.1-Flash-1017 as shipped** (revision `1bae0e1088993b9b82de08f59de5be5a34e42170`; there is no BF16 release, so the reference is the release's own MXFP4 / FP8 / BF16 values decoded exactly). Measured on this repository's own bytes: every coded tensor of the target model (the routed experts' paired trellis code, the trellis head and attention `wq_b` / `wo_a` / `wo_b`, the 6-bit affine shared experts and token embeddings) read from this pack's files and decoded, every other tensor and the Engram tables as shipped (the bundled drafter does not enter these distributions). Reference and arms run by the official inference code on cloud GPUs (Colab), not by Q.E.L.V.A.R.I. Three sets: **W1** = 48 documents (encyclopedia text, technical markdown and chat answers; 17,300 scored positions, the mean of the three kinds' means); **W2** = 4 long book texts of 32,768 tokens (131,072 positions); **T** = 598 function-calling requests (BFCL v3) in the model's own tool-call format, scored at the 60,515 positions that carry the call. KLD = KL(P_master || P_arm) in nats, the mean over positions; brackets = 99.8 % interval by document bootstrap. The floor is the same shipped weights with every product in the other order: the distance the arithmetic alone produces. Top-1 = the share of W1 positions where the arm's most likely token equals the master's. These are distribution-distance measurements, not task benchmarks.

| Arm | Bits a routed-expert weight |
| --- | ---: |
| Reference | 4.25 (MXFP4) |
| Floor | -- |
| **Q2.5T (this repository)** | 2.50 |
| Ordinary affine 4-bit | 4.50 |
| Ordinary affine 3-bit | 3.50 |
| Ordinary mlx-lm mixed 2 / 6-bit | 3.17 |
| Ordinary affine 2-bit | 2.50 |

**W1**

| Arm | KLD [99.8 %] | excess over the floor | top-1 agreement |
| --- | ---: | ---: | ---: |
| Reference | 0.00000 [0.00000, 0.00000] | -- | 1.0000 |
| Floor | 0.01828 [0.01585, 0.02151] | 0 | 0.9525 |
| **Q2.5T (this repository)** | 0.06822 [0.05809, 0.08053] | +0.04993 | 0.9074 |
| Ordinary affine 4-bit | 0.03290 [0.02849, 0.03871] | +0.01462 | 0.9365 |
| Ordinary affine 3-bit | 0.07241 [0.06306, 0.08689] | +0.05413 | 0.9080 |
| Ordinary mlx-lm mixed 2 / 6-bit | 0.20718 [0.17708, 0.24316] | +0.18890 | 0.8441 |
| Ordinary affine 2-bit | 0.25501 [0.22173, 0.29135] | +0.23672 | 0.8210 |

**W2**

| Arm | KLD [99.8 %] |
| --- | ---: |
| Reference | 0.00000 [0.00000, 0.00000] |
| Floor | 0.01968 [0.01500, 0.02778] |
| **Q2.5T (this repository)** | 0.09617 [0.07740, 0.13470] |
| Ordinary affine 4-bit | 0.04190 [0.03265, 0.06176] |
| Ordinary affine 3-bit | 0.10773 [0.09019, 0.14675] |
| Ordinary mlx-lm mixed 2 / 6-bit | 0.29699 [0.23764, 0.42383] |
| Ordinary affine 2-bit | 0.36572 [0.29528, 0.50983] |

**T**

| Arm | KLD [99.8 %] |
| --- | ---: |
| Reference | 0.00000 [0.00000, 0.00000] |
| Floor | 0.00029 [0.00023, 0.00037] |
| **Q2.5T (this repository)** | 0.00138 [0.00121, 0.00158] |
| Ordinary affine 4-bit | 0.00064 [0.00050, 0.00081] |
| Ordinary affine 3-bit | 0.00153 [0.00123, 0.00188] |
| Ordinary mlx-lm mixed 2 / 6-bit | 0.00404 [0.00338, 0.00486] |
| Ordinary affine 2-bit | 0.00551 [0.00474, 0.00647] |

- Reference: the master as shipped (scored against itself.
- Floor: the shipped weights, every product in the other order.

"Ordinary" rows are plain round-to-nearest quantizations of the same master's routed experts (affine, group size 64, the stated width; mlx-lm's `mixed_2_6` recipe: `w2` at 6 bits in 20 of the 40 layers, 2 bits elsewhere), with every other tensor as shipped -- the routed experts hold almost all of the weights. The release's routed experts are already 4-bit (MXFP4, 4.25 bits a weight), so an ordinary 4-bit conversion is not smaller than the master; the ordinary 2-bit row has the same bits a routed-expert weight as this pack. Paired inside the same run (99.8 % intervals): Q2.5T minus ordinary 2-bit on W1 -0.18679 [-0.21313, -0.16172], on T -0.00413 [-0.00502, -0.00340]; minus ordinary mixed 2 / 6-bit on W1 -0.13897 [-0.16406, -0.11702]; minus ordinary 3-bit on W1 -0.00419 [-0.00938, +0.00190]; minus ordinary 4-bit on W1 +0.03532 [+0.02901, +0.04246].

## Speed

<!-- QELVARI-SPEED:BEGIN generated from the speed table's data file; do not edit by hand -->

Speed of this model on Apple M5 Macs as Q.E.L.V.A.R.I. runs it in R.E.V.I.S., with the bundled drafter on. Prefill and generation in tokens per second, time to first token in seconds, at a context of 4K, 32K and 128K tokens.

**Prefill, tok/s**

| Mac | 4K | 32K | 128K |
|---|---:|---:|---:|
| Mac Studio (M5 Ultra, 256 GB) | 1,545 | 1,374 | 1,035 |

**First token, s**

| Mac | 4K | 32K | 128K |
|---|---:|---:|---:|
| Mac Studio (M5 Ultra, 256 GB) | 0.28 | 0.32 | 0.40 |

**Generation, tok/s**

| Mac | 4K | 32K | 128K |
|---|---:|---:|---:|
| Mac Studio (M5 Ultra, 256 GB) | 74.3 | 69.6 | 68.0 |

Measurement date: 2026-12-05.

- Each model runs as shipped: its own pack and its own draft model (speculative decoding) on; the context is filled to the stated length first.
- Prefill = the last 2,048 prompt tokens at that length; first token = from the request to the first text with that context already stored; generation = tokens a second over 32 drafted rounds of code, prose and a tool call.
- Each value is the mean of two passes on a cooled Mac; a value whose passes differ by more than 3 % is not shown.

<!-- QELVARI-SPEED:END -->

## Runtime

- Runtime: **Q.E.L.V.A.R.I.**, the inference engine built into **R.E.V.I.S.**: a native Swift / C++20 / MLX engine with ahead-of-time compiled Metal kernels for Apple silicon. It has no Python, localhost server or just-in-time Metal in the inference path.
- Speculative decoding: the model's own DSpark block drafter (three stages, block size 5) is part of this pack. Its Draft path on the Load is this directory itself; naming `drafts/DeepSeek-V4.1-Flash-DSpark-Q8` as the Draft path is refused. There is no ProposalHead: the drafter is the pack's own stages. It is only valid with this target.
- Losslessness: with greedy decoding, output with a drafter is intended to equal plain decoding of this target, up to the rounding ties that Q.E.L.V.A.R.I. certifies. Drafters are an execution-speed feature of Q.E.L.V.A.R.I. and do not change the target's output.
- n-gram (Engram) tables: read from `mavis-ai/DSv4.1F-1017-NGram` placed beside this directory (found by its files, under any folder name); with no table beside it, the Load is refused. An `engram/` folder inside this directory (the layout before v1.3.5) is no longer read: move that folder out beside this directory (any name) -- it is the same table, nothing to download again -- or delete it.
- Chips: the 256 GB class (M5 Ultra).
- Sampling: Q.E.L.V.A.R.I. samples with top-p 0.95 unless a request sets its own value.

## Memory

Weights on disk: 182.95 GB, the drafter file 0.64 GB; at the Load Q.E.L.V.A.R.I. states 183.69 GB of weights in memory. The n-gram tables (202.76 GB, `mavis-ai/DSv4.1F-1017-NGram`) are read from the SSD as they are needed (uncached). The KV cache uses the model's own compact format and grows with context; Q.E.L.V.A.R.I. admits a load against the available memory budget and reports the largest context that fits. Budget for weights plus drafter plus KV and transient buffers when choosing a Mac.

## Provenance of the bundled drafters

Everything in this repository ships together, so the origin of every bundled component is listed here. mavis-ai claims no ownership of any of them; they keep the upstream license (MIT License).

- **(root)** -- the target model, converted to this format; the DSpark drafter's stages (`M0` / `M1` / `M2` files). DeepSeek, `deepseek-ai/DeepSeek-V4.1-Flash-1017`; revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- **`drafts/DeepSeek-V4.1-Flash-DSpark-Q8/`** -- the 26 plain linears of the DSpark drafter shipped inside the checkpoint (each stage's attention `wq_a` / `wkv` / `wq_b` / `wo_a` / `wo_b`, shared-expert `w1` / `w2` / `w3`, `mtp.0.main_proj`, `mtp.2.markov_head.head`), decoded exactly from the shipped FP8 (and the BF16 Markov head) and stored 8-bit affine (group size 64, scale and bias re-fitted by least squares). DeepSeek, `deepseek-ai/DeepSeek-V4.1-Flash-1017`; revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- **`encoding/`** -- the official prompt-format reference. DeepSeek, `deepseek-ai/DeepSeek-V4.1-Flash-1017`; revision `1bae0e1088993b9b82de08f59de5be5a34e42170`.

`drafts/DeepSeek-V4.1-Flash-DSpark-Q8/dspark_q8_manifest.json` records the source digests, the coder and the error of every module.

## License and attribution

mavis-ai claims no ownership of this model. This repository redistributes a quantized derivative of DeepSeek-V4.1-Flash-1017, released by DeepSeek under the MIT License. A copy of the license is in `LICENSE`.

**Modification notice:** the official checkpoint was converted to the Q2.5T layout described above (routed experts in a 2.50-bit paired trellis code, the drafter stages' experts in 3 / 2 / 3-bit trellis codes, the output head and attention `wq_b` / `wo_a` / `wo_b` in 6-bit trellis codes, shared experts and token embeddings 6-bit affine, the drafter's 26 plain linears 8-bit affine; every other tensor and the Engram tables as shipped). No fine-tuning, additional training or architecture change was applied.
