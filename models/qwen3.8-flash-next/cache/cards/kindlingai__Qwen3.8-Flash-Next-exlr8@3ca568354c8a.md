---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
tags:
- quantized
- exlr8
- exl3
- trellis
- moe
- qwen
- qwen3.8-flash-next
- dflash
- multimodal
- vision
- tensor-parallel
- gb10
pipeline_tag: image-text-to-text
base_model_relation: quantized
---

# Qwen3.8-Flash-Next · exlr8 (K2/K3/K4)

> **Version v0.4.** Prepacks `364` dense projections in `dense/exlr8-dense.safetensors` and `lm_head` in
> `dense/exlr8-vocab.safetensors` to native exlr8 MXFP8, and re-encodes the Layer-1 PLE rowstore
> (`ple/exlr8-ple-L001.bin`) from BF16 to `nf4_row` (`82` bytes/row, `26.24 GB`, was `102.40 GB`). Together these
> files are `80.03 GB` smaller. Expert files, index slices, manifests, the MTP drafter, the vision tower and the DFlash
> drafter are unchanged. The `set_id` below and in `manifests/` identifies the v0.2/v0.3 weight set. The `gr8`
> recipes pin revision `0734c70fe395f663812b8d6ca1d18bf1855eb125` or earlier. Size and speed figures in the
> sections below were measured on v0.3 or earlier.

> **Version v0.3.** Adds the Q4_0 **DFlash** parallel block speculative drafter (`drafter/dflash.q4_0.pack`, `523.8 MB`)
> and its SHA-256 sidecar (`hashes/drafter/dflash.q4_0.pack.sha256`), auto-discovered with zero extra flags by
> [kindlingai/gr8](https://github.com/kindlingai/gr8) for +38% code and +61 to 66% structured/counting single-stream
> speedups with 100% byte-identical greedy parity. All routed/shared expert files, index slices, dense text files,
> vision tower (`dense/vision-bf16.safetensors`), and the Layer-1 PLE rowstore are byte-identical to `v0.2`
> (`set_id`: `867c001a5358e0a1c74c86aab1dbefc9cf607b71a9e7ffd2a5bbf7fee77fd3d4`).

A quantization of **Qwen3.8-Flash-Next** in the **exlr8 v2** format, built for **NVIDIA GB10**-class unified-memory
devices (DGX Spark, ASUS GX10) served on one to four boxes. Every routed and shared expert is stored at three trellis
widths, K2, K3 and K4, in the `pmcgx` codebook, and the serving width is chosen at load time.

> **These weights cannot be used without E4M3 rounding.** A loader must round every value the trellis codebook
> produces to FP8 E4M3 (round to nearest even, saturating) before applying the side vectors. The encoder searched
> only over E4M3-rounded values, so the rounding is part of the format: a stock EXL3 decoder, or any decoder that
> skips the rounding, reads measurably worse weights from the same bytes. Every layer in this release uses the
> `pmcgx` codebook ([exlr8 FORMAT.md](https://github.com/kindlingai/exlr8/blob/main/FORMAT.md), Codebook).

Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`) is a hybrid multimodal MoE model: 48 text layers (36 Gated
DeltaNet linear-attention layers and 12 full GQA-12 attention layers with a block-4 QSA sparse indexer at layers 3, 7,
..., 47), 4-stream low-rank hyper-connections (`4 × 2560`, rank `320`), a Layer-1 Per-Layer Embedding (PLE) 2/3-gram
table (`320,001,536 × 160` BF16), 512 routed experts with top-10 routing plus one gated shared expert per layer, untied
248,320-token embeddings and LM head, a 1-layer full-attention MTP speculative drafter (`mtp.layers.0`), and a 27-layer
vision tower (`model.visual.*`). This release quantizes the routed and shared experts of layers 0-47 to `pmcgx`
K2/K3/K4, bundles the Q4_0 DFlash parallel block speculative drafter (`drafter/dflash.q4_0.pack`), and keeps the dense
projections, vocabulary, MTP drafter, vision tower and Layer-1 PLE rowstore unchanged in BF16.

## Engine support

- [kindlingai/gr8](https://github.com/kindlingai/gr8): KindlingAI's exlr8-native engine for DGX Spark, which serves
  this release with `./gr8 qw38` at `TP=1` to `TP=4` (including live width scaling across `TP=1..4` with `GR8_PTAB=2`
  and `bin/g6layout`), fetches each box's part from this repository (including `drafter/dflash.q4_0.pack`), streams
  Layer-1 PLE rows asynchronously from local NVMe behind Layer 0, auto-discovers **DFlash** parallel block speculative
  drafting for single-stream decode alongside graphed Layer-48 MTP (`--mtp 0..3`) for multi-stream concurrency,
  supports `O_DIRECT` SSD KV prefix/session caching (`KV_STORE=ssd:...`), and supports multimodal image input with
  `GR8_QW38_VISION=1` (27-layer BF16 ViT + interleaved 3D MRoPE). See
  [docs/QWEN38.md](https://github.com/kindlingai/gr8/blob/main/docs/QWEN38.md) and the
  [1× DGX Spark recipe](https://github.com/kindlingai/recipes/tree/main/qwen3.8-flash-next/dgx-spark/1x/exlr8-gr8).

The format, and the byte-level description a loader needs, is shared with
[kindlingai/glm-5.3-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4) and
[kindlingai/glm-5.3-flash-exlr8-k2-k3-k4](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4). See
[Loading](#loading) for what differs on Qwen3.8-Flash-Next.

## Width profiles and KL divergence

<!-- card:profiles -->

![Mean KL vs resident size](assets/kl-mean.png)

![Median KL vs resident size](assets/kl-median.png)

| profile | routed bpw | resident size | experts / box (TP=1 / TP=2) | model-written KL (mean / median) | model-written top-1 | wikitext KL (mean / median) | wikitext PPL (ref 3.729) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bit200` | 2.00 | 46.4 GB | 30.3 / 15.2 GB | **0.0537 / 0.00743** | 92.60% | 0.2177 / 0.0557 | 3.845 (+3.11%) |
| `bit300` | 3.00 | 61.5 GB | 45.4 / 22.7 GB | **0.0124 / 0.00157** | 96.34% | 0.0796 / 0.0178 | 3.737 (+0.23%) |
| `bit400` | 4.00 | 76.6 GB | 60.5 / 30.3 GB | **0.0046 / 0.00054** | 97.70% | 0.0373 / 0.0081 | 3.723 (-0.17%) |

Resident size counts every routed and shared expert of layers 0-47 at the profile's widths plus 16.0 GB of BF16 dense, vocabulary, MTP and vision weights (15.1 GB without vision; `drafter/dflash.q4_0.pack` adds 0.52 GB when loaded; `ple/exlr8-ple-L001.bin`, 102.4 GB, streams from local NVMe). Full-vocabulary `float64` KL against BF16 (`248,320` vocab) is measured over `65,536` WikiText-2 test positions (`32 × 2048`) and `16,057` model-written assistant positions (`8 × 2048`).

What each profile is:

- `bit200`: uniform K2 (`pmcgx` E4M3) across all 48 MoE layers (512 routed + 1 shared expert per layer).
- `bit300`: uniform K3 (`pmcgx` E4M3) across all 48 MoE layers (512 routed + 1 shared expert per layer).
- `bit400`: uniform K4 (`pmcgx` E4M3) across all 48 MoE layers (512 routed + 1 shared expert per layer).

<!-- /card:profiles -->

- **Resident GPU/RAM size** is everything one copy keeps in memory at that width: the experts of layers 0-47 plus
  `0.32 GB` of expert index/side data, `15.11 GB` of BF16 dense, vocabulary and MTP files (`9.90 GB` without MTP via
  `GR8_QW38_NO_MTP=1`), `0.52 GB` for the Q4_0 DFlash drafter (`drafter/dflash.q4_0.pack`), and `0.90 GB` for the
  opt-in BF16 vision tower (`dense/vision-bf16.safetensors`, loaded only when `GR8_QW38_VISION=1`).
- **NVMe PLE rowstore** (`ple/exlr8-ple-L001.bin`, `102.40 GB` / `95.37 GiB`) stays on local NVMe and is read per token
  via `O_DIRECT` `pread` into a small host LRU cache (default `1 GiB`), rather than occupying GPU memory.
- Widths are exact: a K3 layer file is `945,709,056` bytes (`630,538,240` bytes at K2, `1,260,879,872` bytes at K4),
  513 experts × 3 projections × 2560 × 640 plus 64 KiB section alignment.
- Each width is an independent, Hessian-aware trellis encode. Codes do not nest between widths, and all three use the
  `pmcgx` E4M3 codebook.

## Throughput results

### 1× DGX Spark (`TP=1`) with DFlash + full native 256K context

Measured on 2026-11-25 on one DGX Spark (GB10, 128 GB) with [kindlingai/gr8](https://github.com/kindlingai/gr8)
(`bench/bench.py`, local NVMe release storage, `GR8_QW38_PLE_CACHE_MIB=1024`, `REUSE=1`,
`KV_STORE=ssd:/var/lib/gr8/cache/kv,size=32G,keep=all` `O_DIRECT`, full native `MAX_MODEL_LEN=262,144`):

| manifest & mode | slots × context (KV pool) | code | prose | structured | counting | concurrency (`c1` / `c2` / `c4` / max) | cold prefill (`8K` / `32K` / `128K`) | 128K SSD restore |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`bit300` (K3, Hybrid DFlash + `MTP=3`)** | **6 × 262K** (`1.57M` rows) | **114.2** | **58.5** | **140.8** | **147.7** | **78.1 / 98.6 / 120.5 / 138.4** (`c6`) | 2,204 / **2,315** / 2,217 | **0.56 s** |
| **`bit400` (K4, Hybrid DFlash + `MTP=3`)** | **4 × 262K** (`1.05M` rows) | **108.3** | **56.6** | **130.8** | **134.7** | **78.4 / 93.2 / 105.7** (`c4`) | 2,160 / **2,285** / 2,170 | **0.61 s** |
| `bit400` (K4, DFlash-only `NO_MTP=1`) | **5 × 262K** (`1.31M` rows) | **109.8** | **57.0** | n/a | n/a | **78.8 / 54.6 / 77.1 / 84.7** (`c5`) | 2,143 (`8K`) | 0.26 s (`8K`) |

- **Lossless greedy parity:** `8/8` (`100%`) byte-identical greedy output (`T=0.0`) with DFlash enabled vs. `GR8_QW38_DFL=0` (`MTP=3` baseline) on `bit300`.
- **246K long-context needle recall:** PASS on all three configs (`bit300` `246,129` tok at `2,094 tok/s`; `bit400` hybrid `245,478` tok at `2,050 tok/s`; `bit400` `NO_MTP=1` `245,809` tok at `2,059 tok/s`), plus `128K` needle PASS and `3/3` count-200 clean.
- **Agentic benchmark (Kindling AI RealMark, `C=1, 2, 4`, `enable_thinking=false`):** **RIPAL `1,780.7` (Grade `A`)** on `bit300` (`6 × 262K`); `C=1`: `1,499.9` (`98.8% A`, `101K` ctx), `C=2`: `1,874.1` (`99.0% A`, `177K` total ctx), `C=4`: `2,008.8` (`99.1% A`, `325K` total ctx), **`99.39%`** prefix cache hit across `11.74M` prompt tokens, `0` API errors, `5.59 GiB` minimum `MemAvailable` throughout.

### Baseline `MTP` scaling (`TP=1` & `TP=2`, pre-DFlash)

Measured with [kindlingai/gr8](https://github.com/kindlingai/gr8) on 2026-11-22 on GB10 (DGX Spark) boxes with local
NVMe release storage, `GR8_QW38_DENSE_FP8=1`, `GR8_QW38_PLE_ASYNC=1`, `GR8_QW38_GRAPH=1`, and dual-rail RoCE
(`GR8_QW38_FAST_AR=1`) on `TP=2`. English prose (`P=30`, `gen=96` for `c1`, `gen=64` for `c5`):

| configuration | manifest | `MTP=0` `c1` | `MTP=1` `c1` | `MTP=2` `c1` | `MTP=3` `c1` | `MTP=0` `c5` agg | `MTP=3` `c5` agg |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 box (`TP=1`) | `bit300` | 32.69 tok/s | 45.23 tok/s | 52.68 tok/s | **56.05 tok/s** | 135.62 tok/s | **165.87 tok/s** |
| 1 box (`TP=1`, `GR8_PTAB=2`) | `bit300` | n/a | n/a | n/a | **55.15 tok/s** | n/a | n/a |
| 1 box (`TP=1`) | `bit400` | n/a | n/a | n/a | **54.28 tok/s** | n/a | n/a |
| 2 boxes (`TP=2`) | `bit300` | 48.55 tok/s | 68.79 tok/s | 80.17 tok/s | **81.90 tok/s** | 200.00 tok/s | **228.18 tok/s** |
| 2 boxes (`TP=2`) | `bit400` | n/a | n/a | n/a | **78.20 tok/s** | n/a | **179.14 tok/s** |

- `MTP=3` achieves `71% to 85%` draft acceptance (`3.13 to 3.50 tok/round`) on technical prose, with byte-identical greedy
  token parity across `MTP=0, 1, 2, 3` and `GR8_PTAB=0` vs `GR8_PTAB=2` on both `TP=1` and `TP=2`.
- Vision tower (`GR8_QW38_VISION=1`): `17.0 to 28.2 ms` per image (`64 to 96` tokens) on one GB10, cosine `0.9995 to 0.9996` vs
  PyTorch `transformers` `Qwen4ExpVisionModel` BF16 across square, wide, and tall grids.

## What is in this repository

| content | notes |
|---|---|
| `experts/exlr8-layer-LLL.kK.safetensors` | routed (`0..511`) and shared (`512`) expert trellis halves for layer LLL (`000`-`047`) at width K (`2`, `3`, `4`) |
| `experts/exlr8-layer-LLL.index.safetensors` | index, side data and checksums for layer LLL (`000`-`047`) |
| `dense/exlr8-dense.safetensors` | dense projections, GDN/QSA attention weights, norms, hyper-connections, routers and shared experts (`000`-`047`); `364` projections in MXFP8, all other tensors BF16 (`4.10 GB`) |
| `dense/exlr8-vocab.safetensors` | untied BF16 token embedding (`embed_tokens`), MXFP8 language-model head (`lm_head`) and final hyper-connection mixer (`1.93 GB`) |
| `dense/exlr8-mtp.safetensors` | BF16 Layer-48 MTP drafter weights (`5.21 GB`) |
| `dense/vision-bf16.safetensors` | unquantized BF16 27-layer vision tower (`333` `model.visual.*` tensors, `897.9 MB`; opt-in via `GR8_QW38_VISION=1`) |
| `drafter/dflash.q4_0.pack` | Q4_0 **DFlash** parallel block speculative drafter (`523.8 MB`, auto-discovered by `gr8` when `GR8_QW38_DFL=1`) |
| `ple/exlr8-ple-L001.bin`, `exlr8-ple-L001.json` | Layer-1 Per-Layer Embedding (PLE) `nf4_row` NVMe rowstore (`320,001,536` rows × `82` bytes = `26.24 GB`) |
| `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `preprocessor_config.json`, `vocab.json`, `merges.txt` | the base model's, unchanged |
| `manifests/exlr8-manifest-bit200.json`, `-bit300.json`, `-bit400.json` | uniform K2, K3 and K4 manifests across all 48 MoE layers |
| `index-slices/tp<N>/k<K>/rank<r>.safetensors` | what rank r of `TP=N` needs at width K, for `TP=1..4` and `K=2..4` (see [Index slices](#index-slices)) |
| `hashes/` | a SHA-256 sidecar (`<sha256> <bytes>`) for every safetensors, drafter pack, manifest, PLE and root metadata file |
| `assets/card.json`, `assets/kl-mean.png`, `assets/kl-median.png`, `tools/card.py` | full-vocabulary KL benchmark measurements and reproducible chart/table generator |
| `expert-build-summary.json` | per layer: experts, widths, and each file's size and SHA-256 |

Dense matrices by type:

| matrices | encoding |
|---|---|
| GDN projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`, `conv1d`), full GQA projections (`q/k/v/o_proj`), QSA indexer (`index_qk_proj`), shared experts, hyper-connections, routers, norms | BF16, as shipped (`gr8` optionally quantizes dense decode matrices to block-32 FP8 on load via `GR8_QW38_DENSE_FP8=1`) |
| token embedding, `lm_head`, Layer-48 MTP drafter, 27-layer vision tower (`model.visual.*`), Layer-1 PLE n-gram table | BF16, as shipped |
| DFlash speculative drafter (`drafter/dflash.q4_0.pack`) | Q4_0 packed weights (`523.8 MB`), lossless target verification |

## Loading

The files follow the exlr8 v2 layout in the
[GLM-5.3 card's Loader section](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4#loader), with
Qwen3.8-Flash-Next's shapes:

- Hidden size `2560` and expert intermediate size `640`, so each projection has `5` halves of `128` channels
  (`NH = 5`). A gate or up half is `2560 × 128` (`k16 = 0..159`), a down half is `128 × 2560` (`b = 0..19`), and each
  projection carries `20` block scales (`block` is `F16 [513, 3, 20]`). A half at width K is `40,960 × K` bytes
  (`81,920` B at K2, `122,880` B at K3, `163,840` B at K4).
- `512` routed experts (`0..511`). The shared expert is stored as expert `512` (following the routed experts) in the
  trellis files and also carried in BF16 in `dense/exlr8-dense.safetensors`.
- Every layer (`0..47`) and every width (`K2`, `K3`, `K4`) uses the `pmcgx` codebook (`trellis.{gate,up,down}.pmcgx`
  and `shared.trellis.{gate,up,down}.pmcgx`), 64 KiB-aligned.
- Tensor names in `dense/` keep the upstream prefix `model.language_model.layers.` (and `mtp.` for the MTP layer,
  `model.visual.` for the vision tower).
- The sharding rule at `TP=N` places half `h` (`0..4`) of expert `e` (`0..512`) in layer `L` (`0..47`) on rank
  `(5e + h + L) mod N`.
- `ple/exlr8-ple-L001.bin` concatenates the 128 upstream `ngram_embedding.shard_*` BF16 tables in shard order (`0..127`,
  `320,001,536` rows × `160` BF16 = `320` bytes/row, padded to a 4 KiB boundary for `O_DIRECT` reads).
- `drafter/dflash.q4_0.pack` (`523,766,397` bytes, SHA-256 `71bdc71011657ef349131ab25b8caf3aa6c45524d996594094e0544a5adcae88`)
  is fetched alongside `dense/` and `ple/` by `gr8` and auto-loaded on startup when `GR8_QW38_DFL=1` (the default).
  Set `GR8_QW38_DFL=0` (or `GR8_QW38_DFL_PACK=0`) to disable.

## Index slices

`index-slices/tp<N>/k<K>/rank<r>.safetensors` holds, for TP size `N` (`1..4`), width `K` (`2..4`) and rank `r`, every
half that rank owns under `(5e + h + L) mod N`, so a rank can fetch and load its halves without downloading the full
layer index files. Per layer `L000..L047`: `units` is `I16 [U, 2]`, `offset` is `I64 [U, 3]`, `checksum` is
`U64 [U, 3]`, `chan` is `F16 [U, 3, 128]`, `block` is `F16 [513, 3, 20]` (shared expert at row `512`) and `signs` is
`I8 [2, 2560]`.

## Identifying the weights

The weight set ID names one exact set of weight files: the SHA-256 of the lines `<path> <size> <sha256>`, one per
weight file (`dense/*`, `experts/*` and `ple/*`, sorted by path, each line ending in a newline). This release's ID is
`867c001a5358e0a1c74c86aab1dbefc9cf607b71a9e7ffd2a5bbf7fee77fd3d4`. Every manifest in `manifests/` and `expert-build-summary.json` carries it as `set_id`.

## Provenance

Built from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) at revision
`812d96e10a0dd82b69d749e68693698cf6c36daa`. The configuration, tokenizer, chat template, preprocessor config,
vocabulary and merge files are that revision's, byte for byte.

All `48 × 513 = 24,624` routed and shared expert pieces were audited against the upstream BF16 checkpoint before
publication, and the dense, vocabulary, MTP, vision tower (`333` `model.visual.*` tensors from
`model-00001-of-00131.safetensors`) and PLE rowstore files are copied byte for byte in BF16 from the same revision.

## Calibration

Encoded with Hessian-aware (LDLQ) rounding (`qwen38fn-calib-v1`) using the `pmcgx` E4M3 trellis codebook with
refinement. The calibration text, activations and Hessians are not part of this repository.

The format's three exllamav3-derived primitives (the trellis codebook structure, the 128×128 Hadamard matrix and the
tile packing order) are taken from [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT).

## Intended use and limitations

- Serving Qwen3.8-Flash-Next (text and image-text-to-text) on GB10-class devices at `TP=1` to `TP=4`.
- **Uniform-width manifests in v0.3:** `bit200`, `bit300` and `bit400` assign a uniform width to all routed experts;
  KL-tuned mixed-width manifests can be added later without changing the underlying weight files.
- Not for training. Dense projections, routers, norms, vocabulary, MTP, vision tower and PLE keep their shipped BF16
  precision.

## Licence

Qwen3.8-Flash-Next is released by Qwen under the Qwen Community License 1.0, and this quantization stays under it: see
[LICENSE](LICENSE).

## Acknowledgements

`exllamav3` made this possible through their original research on the EXL3 format.

Built on Qwen's Qwen3.8-Flash-Next. The encoder and the format's primitives are derived from exllamav3 (MIT).

## Credits

These weights were encoded on [Campfire](https://campfire.kindlingai.dev) (`qwen38-pmcgx`, `24,624` slots) by 3 community contributors. Thank you to everyone who shared compute (ordered by expert slots encoded):

`coffee`, `adapt-ai-systems`, `mmastrac`.

## Changelog

### 2026-11-25: v0.3

- Added the Q4_0 **DFlash** parallel block speculative drafter (`drafter/dflash.q4_0.pack`, `523.8 MB`) and SHA-256
  sidecar (`hashes/drafter/dflash.q4_0.pack.sha256`), auto-discovered by `gr8` with zero extra flags.
- Added verified 1× DGX Spark (`TP=1`) full native 256K context throughput, 246K needle recall, greedy parity (`8/8`),
  and Kindling AI RealMark (`RIPAL 1,780.7 A`) benchmarks across `bit300` (`6 × 262K`) and `bit400` (`4 × 262K`
  hybrid and `5 × 262K` `NO_MTP=1`).
- All expert, index-slice, dense, vocab, MTP, vision, and PLE files are byte-identical to `v0.2` (`set_id` unchanged).

### 2026-11-23: v0.2

- Added the unquantized BF16 vision tower (`dense/vision-bf16.safetensors`, `333` `model.visual.*` tensors, `897.9 MB`)
  and `preprocessor_config.json` with SHA-256 sidecars for multimodal serving (`GR8_QW38_VISION=1`).
- Added full-vocabulary `float64` KL divergence benchmarks against BF16 (`assets/card.json`, `assets/kl-mean.png`,
  `assets/kl-median.png`, `tools/card.py`) across `bit200`, `bit300` and `bit400`.
- Updated `set_id` to `867c001a5358e0a1c74c86aab1dbefc9cf607b71a9e7ffd2a5bbf7fee77fd3d4` in `manifests/` and `expert-build-summary.json`. All expert, slice, dense text,
  vocab, MTP and PLE files are unchanged from `v0.1`.

### 2026-11-22: v0.1

- Initial release: routed and shared experts of layers `0`-`47` in the `pmcgx` E4M3 codebook at K2, K3 and K4;
  BF16 dense, vocabulary and Layer-48 MTP files; Layer-1 PLE NVMe rowstore (`ple/exlr8-ple-L001.bin`); uniform
  `bit200`, `bit300` and `bit400` manifests; `TP=1..4` index slices; SHA-256 sidecars (`hashes/`) and
  `expert-build-summary.json`.
