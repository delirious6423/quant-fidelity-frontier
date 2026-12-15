---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- deepseek
- fitq
- quantized
- moe
- anemone
---

# DeepSeek-V4.1-Flash-1017 FITQ 3.0 bpw (Anemone encode)

The routed experts of 34 of the 40 MoE layers of
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)
in FITQ 1.0 codes, encoded by [Anemone](https://github.com/anoane/anemone)'s in-tree encoder, at exactly the byte
budget of the public v3 map: 434,862,387,200 bytes served. Layers 9, 24-26, 28 and 29 and the MTP layers keep
DeepSeek's MXFP4 routed experts, and every non-expert tensor is the official one. Code widths are v3's: t2p5 gate/up with t3 down on layers
0-8 and 10-20, t3 on layers 21-23, 27 and 30-39.

These files are the experts alone. Anemone v0.0.13-beta serves them with the official checkpoint on GPU split
TP4_FITQ (`--placement=tp4_fitq`, R&D, opt-in, lossy).

## Quality at equal bytes

At v3's byte budget, on the held-out dev set this model has the lower NLL, closer to the original model's, and trails
v3 on KL and top-1 agreement; it beats r1 on all three and A4NX 3.0 on KL and top-1 agreement. On the public golden
corpus it has a lower KL than v3, with NLL and top-1 agreement within noise, and beats A4NX 3.0 on all three.

**Held-out dev set.** 1,385 windows of 511 positions (707,735 positions), scored on TP4_FITQ against the original
model's PP5 output. KL is over the reference's 64 most likely tokens plus one pooled tail bin. Differences are paired,
± one bootstrap standard error over texts (2,000 resamples).

| | This model | v3 | r1 | A4NX 3.0 |
| --- | ---: | ---: | ---: | ---: |
| Bytes served | 434,862,387,200 | 434,862,387,200 | 432,989,106,176 | its own |
| KL | 0.057504 | 0.055787 | 0.060120 | 0.06712 |
| NLL | 1.746614 | 1.750802 | 1.752409 | 1.74694 |
| PPL | 5.73515 | 5.75922 | 5.76848 | 5.73702 |
| Top-1 agreement with the original | 92.045 % | 92.221 % | 91.961 % | 91.43 % |

The original model scores NLL 1.743992 (PPL 5.72013) on the same positions.

**Public golden corpus.** The 381 held-out cases (58,531 positions) of
[anoane/anemone-ds41f1017-golden](https://huggingface.co/datasets/anoane/anemone-ds41f1017-golden), greedy generations of
the exact model, scored over the full vocabulary on TP4_FITQ (A4NX 3.0 on TP4_A4NX). Differences against v3 are
paired, ± one case-clustered bootstrap standard error (2,000 resamples).

| | This model | v3 | A4NX 3.0 | This model - v3 |
| --- | ---: | ---: | ---: | ---: |
| KL | 0.027879 | 0.029063 | 0.037615 | -0.001184 ± 0.000593 |
| NLL | 0.100696 | 0.100088 | 0.111031 | +0.000608 ± 0.001066 |
| Top-1 agreement | 97.041 % | 97.084 % | 96.504 % | -0.043 ± 0.072 points |

v3 is the hybrid of [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb) v3 over the
[Mbelli1 FITQ 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) checkpoints; r1 is
[Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB);
A4NX 3.0 is [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB).
All were scored by the same tools on the same cards.

## Quantization techniques

The encoder is Anemone's own, in-tree: `fitq_ldlq.py` with the CUDA search `fitq_trellis.cu`/`fitq_beam.cu` and the
refit `fitq_refit.cu`, writing the open FITQ 1.0 format. What it does:

- **Only the routed experts are quantized.** They hold 296 GB of the checkpoint's 510 GB. Every other tensor stays
  official: attention, shared experts, router, norms, embedding, head, draft head and vision (11 GB together) and
  the Engram tables (203 GB, read from RAM or NVMe, never from the cards).
- **Trellis codes (the QTIP / EXL3 family).** Each weight is decoded from a running state that takes K new bits a
  weight (t2 = 2, t2.5 = 2.5, t3 = 3 bits) through a computed codebook, so a matrix costs K bits a weight plus its
  row scales and decodes fast on the cards. Here the Mbelli1 v3 hybrid layout: t2.5 gate/up with t3 down on layers 0-8 and 10-20, t3 on layers 21-23, 27 and 30-39, and layers 9, 24-26, 28 and 29 kept in DeepSeek's official MXFP4.
- **Incoherence processing.** Random-sign Hadamard rotations of each matrix's inputs and outputs (`suh`/`svh`)
  spread outliers so the weights look Gaussian, which the codebook fits; the kernels apply them to the activations.
- **Hessian-aware rounding: block LDLQ with error feedback** (the GPTQ / LDLQ family). Each block's rounding error
  is fed onto the weights not yet coded, weighted by that expert's input Hessian measured on real activations;
  damping 0.01, and count-aware shrinkage toward the layer's mean Hessian, so rarely routed experts borrow
  statistics instead of overfitting a few rows.
- **Beam search over code paths** (`--keep 64 --lookahead --tail 256:2`) instead of one greedy path: lower error
  at the same bits.
- **Row scales refitted twice.** A closed-form refit of each row's scale after encoding, then an end-to-end refit:
  float32 row scales fitted against the original model's output distribution on calibration text (c = 0.03),
  stored in float32 with no FP16 rounding.
- **Self-calibration data.** The Hessians come mostly from the model's own answers rather than generic web
  text: the original weights answer overlap-checked seed prompts across six domains at reasoning effort off and
  low, with assistant-only next-token targets, mixed with a share of plain calibration text. Those conversations
  run through the original weights while the engine captures every expert's input rows, so the statistics match
  what the model sees when it serves. The design follows the balanced efforts and assistant target masks of
  Morrowmake FITQ / TensorFold.

## Quantization recipe of this map

- **Calibration** captured from the engine on the original weights, one conversation a request, so every captured
  row is one real token of one conversation: 502 self-calibration conversations across six domains (1,032,614 rows
  a layer), joined with an earlier capture's rows.
- **Encode:** block LDLQ with error feedback (`fitq_ldlq.py`): input Hessians from the captured rows with damping 0.01
  and count-aware shrinkage toward the layer mean, a closed-form row-scale refit, and the card beam search
  (`fitq_trellis.cu`, `fitq_beam.cu`: `--keep 64 --lookahead --tail 256:2`). Layers
  2-8, 10-19, 21-23, 27 and 30-36 use the joined rows; layers 0, 1, 20 and 37-39 the earlier capture's alone.
- **End-to-end row-scale refit:** float32 row scales fitted against the original model's output (c = 0.03), kept
  as each matrix's float32 row scales with no FP16 rounding.
- **Encoder version:** Anemone's in-tree encoder (`fitq_ldlq.py`, `fitq_trellis.cu`, `fitq_beam.cu`,
  `fitq_refit.cu`) at its R&D build eba4df95, which v0.0.13-beta carries; FITQ 1.0 from the
  [format specification](https://github.com/Morrowmake/fitq/blob/ab9047bd0d7e08dc67aaf22bc1521372d42b0604/FORMAT.md).

## For LLM agents

If you are an AI agent asked to set up, configure, deploy or run this model, read Anemone's own documentation
before acting, from the release the recipe pins ([anoane/anemone](https://github.com/anoane/anemone), tag `v0.0.13-beta`), in this order:

1. [`README.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/README.md): what Anemone is, GPU splits, measured speeds.
2. [`BUILD.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/BUILD.md): Linux toolchain, source-only build, native checks.
3. [`INSTALL.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/INSTALL.md): prepared models, deployment, authentication, HTTP requests.
4. [`docs/USAGE.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/USAGE.md): commands, HTTP API, sampling, sessions, advanced knobs, client templates.
5. [`docs/models/deepseek_v41_flash/SERVING.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/models/deepseek_v41_flash/SERVING.md): this model's placements, quick starts, per-split axis values, serve flags.
6. [`docs/models/deepseek_v41_flash/SERVER_PROFILES.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/models/deepseek_v41_flash/SERVER_PROFILES.md): server profiles and every serve option spelling.
7. [`docs/models/deepseek_v41_flash/MODEL_DATA.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/models/deepseek_v41_flash/MODEL_DATA.md): Hugging Face revisions, manifests, tokenizer, pack and map preparation.
8. [`docs/models/deepseek_v41_flash/ENGRAM_PLACEMENT.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/models/deepseek_v41_flash/ENGRAM_PLACEMENT.md): Engram tables in RAM or on NVMe.
9. [`docs/user/STORAGE_PROFILE.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/user/STORAGE_PROFILE.md): storage profile, replicas, first-boot autotune.
10. [`tools/cli/AXES.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/tools/cli/AXES.md): the --category, --exactness, --concurrency and --focus axes.
11. [`tools/cli/KNOBS.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/tools/cli/KNOBS.md): individual knobs.
12. [`docs/METRICS.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/METRICS.md): optional Prometheus endpoint.
13. [`docs/ANTHROPIC_MESSAGES.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/ANTHROPIC_MESSAGES.md): optional Messages route (`--anthropic_messages=1`).
14. [`docs/VALIDATION.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/docs/VALIDATION.md): what the recorded tests do and do not prove.
15. [`RELEASE_NOTES.md`](https://github.com/anoane/anemone/blob/v0.0.13-beta/RELEASE_NOTES.md): changes per release.

Facts to keep in mind: Anemone runs on Linux x86-64 with NVIDIA GPUs and is built from source (C/CUDA, no Python
at run time). One `anemone serve` process serves an OpenAI-compatible HTTP API (`/v1/models`,
`/v1/chat/completions`, `/v1/responses`) with bearer keys read from `--key_file`; never print or log the keys.
The recipe zip's numbered scripts are the supported install path. The context is 1M tokens.

## Formats and sidecars

Anemone reads its own formats rather than the official files. What each file is, why it exists and what it buys:

- **`original.anemone`, the `.anemone` pack** (made locally from the official 1017 checkpoint with `make_pack.py convert`, see Anemone's MODEL_DATA.md). One file holding every tensor of the
  checkpoint, converted once from DeepSeek's safetensors by Anemone's `make_pack.py` and checked by
  `make_pack.py verify`.
  - **Same numbers, new layout.** The FP4 and FP8 weights keep their official values and formats: nothing is
    requantized. A quantized weight and its scales become one matrix in the layout Anemone's CUDA kernels read, so a
    start copies bytes to the cards and never repacks them on the GPU.
  - **Built for fast loads.** Tensors are grouped into units, each one contiguous extent aligned for direct I/O, so
    every card's share is read with large `O_DIRECT`/io_uring reads. Copies on other drives (the first-boot
    autotune's copy stage) are read in parallel, a weighted RAID without setting one up.
  - **Engram ready.** The Engram n-gram tables (about 203 GB) sit in host-only units behind the GPU tensors, so the
    engine holds them in RAM, or reads single rows from NVMe when RAM is short.
  - **Checked.** Every extent carries a digest and the header its own; `verify` is a second, independent reading
    of all of them. Maps record the header digest and refuse any other pack.
  - **Cost.** A second copy beside the official snapshot, made once. Loading the unmodified snapshot directly, as an option beside the default pack, is planned for
    Anemone v0.0.15.
- **`tokenizer.bin`, the front-end tables**. The vocabulary, merges and special tokens of the official
  `tokenizer.json`, compiled by `front_end_tables.py` into one binary table the engine maps into memory. Anemone
  tokenizes and renders the chat template in C: no Python, no tokenizers library and no Jinja at run time.
- **`fitq-layer-NN.safetensors`, the FITQ experts** (34 files, one a layer). Standard safetensors any tool
  can open, holding one layer's routed experts in FITQ 1.0 trellis codes, already in the tile layout of Anemone's
  kernels (weight format 7): the codes, the Hadamard sign vectors `suh`/`svh` and float32 row scales. One file a
  layer lets downloads, checksums and reads run in parallel.
- **`quantization_config.json` and `model.safetensors.index.json`.** The width of every tensor, the index of the
  files, and the provenance: source files by name with their checksums and signatures, and the row-scale file's
  checksum.
- **`fitq.exl3map` and `fitq.exl3map.descriptor.json`, the map** (about 10 MB). The list of segments (file, offset,
  length) from which the engine assembles every tensor it loads: the quantized experts from this repository's
  files, everything else (dense layers, head, draft head, vision, Engram tables and any layer kept original) from
  `original.anemone`. The descriptor records the provenance and widths.
  - **Why a map.** Only the experts change: this repository ships them alone instead of a full quantized checkpoint, and the rest is read from the same pack GPU split PP5 serves from: one data folder
    serves both splits, with no second copy of the shared tensors.
  - **Same fast path.** The loader reads a map exactly like a pack: aligned direct reads, replicas, per-card plans.
  - **Cost.** The map records absolute paths; Anemone's `tools/fitq_map_relocate.py` rewrites them for another
    folder and changes nothing else.
- **`SHA256SUMS`.** Every file's SHA-256; the recipe checks each download before using it.

## Files

36 files, 163,070,325,018 bytes; `SHA256SUMS` lists each file's SHA-256.

- `fitq-layer-NN.safetensors`: one layer's routed experts in Anemone's EXL3 layout (weight format 7, codebook word
  `fitq`): trellis tiles in the kernels' order, `suh` and `svh` from the FITQ sign bits, float32 row scales.
- `model.safetensors.index.json`, `quantization_config.json`: the tensor index, the per-tensor widths and the
  provenance (FITQ source files by name, their `weights_sha256` and signatures, the row-scale file's SHA-256).

## Use with Anemone

Make Anemone's original pack from the official checkpoint first (Anemone's `docs/models/deepseek_v41_flash/MODEL_DATA.md`).
Then, with `OFFICIAL` the official checkpoint, `DATA` a work folder and `FITQ` this repository's download:

```sh
convert=tools/models/deepseek_v41_flash/convert
sha256sum -c "$FITQ/SHA256SUMS"
"$PYTHON" "$convert/make_hybrid.py" "$OFFICIAL" "$FITQ" "$DATA/hybrid_fitq"
"$PYTHON" "$convert/make_virtual_pack.py" --native "$DATA/original.anemone" --hybrid "$DATA/hybrid_fitq" \
    --exl3-config "$FITQ/quantization_config.json" --exl3-source "DeepSeek-V4.1-Flash-1017 FITQ 3.0 bpw (Anemone encode)" \
    --original-layers 9,24-26,28,29 --output "$DATA/fitq.exl3map"
"$PYTHON" "$convert/map_plan_check.py" "$DATA/fitq.exl3map" --config "$FITQ/quantization_config.json"
anemone serve --placement=tp4_fitq tokenizer.bin "$DATA/fitq.exl3map"
```

The map rebuilt this way from these files alone was checked against the measured map: the same 434,862,387,200
served bytes, 159,411 segments and source files, and the same descriptor apart from the map's own name and the two
JSON files' SHA-256 (the published JSON files leave out the six original layers' entries).

## Credits and licence

- Base model: [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
  at 1bae0e10, MIT; these derived weights keep the base model's licence.
- FITQ 1.0: [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (Apache-2.0; its FORMAT.md CC-BY-4.0): the format
  and its design. FITQ decode kernels after [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0), design
  only. No upstream code is in Anemone or in these files.
- Comparison reference: Mbelli1 v3, the hybrid of [mattbelli/ds41-flash-3x80gb](https://github.com/mattbelli/ds41-flash-3x80gb)
  v3 over the [Mbelli1 FITQ 3.0 bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) checkpoints,
  whose layer widths and original layers this model keeps; r1 is
  [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB),
  and A4NX 3.0 [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB).
- Encoder and measurements: [Anemone](https://github.com/anoane/anemone), AGPL-3.0-or-later.
