---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: basalt
license: other
license_name: qwen-community-1.0
license_link: LICENSE
tags:
  - basalt
  - qwen4exp
  - mixture-of-experts
  - trellis
  - gyro
  - 4bit
---

# Qwen3.8-Flash-Next Gyro-S (Basalt pack)

A `.basalt` pack of **Qwen3.8-Flash-Next** for the [Basalt](https://github.com/jesdga95/basalt) engine. The routed experts are stored as **APR trellis** codes in a block-Hadamard-rotated basis (the Gyro fold), in ggml pack types 144–149.

This pack was rebuilt from its source files on the tree with Gyro support at revision `70bf1406c3`, under the name `Qwen3.8-Flash-Next-Gyro-S.basalt`; the earlier build that carried that name has been removed from this repository. The repository also carries the **Gyro-M** pack, converted from the Gyro-M source GGUF on the same tree — see [Gyro-M pack](#gyro-m-pack).

## File

| | |
|---|---|
| File | `Qwen3.8-Flash-Next-Gyro-S.basalt` |
| Size | 62,515,948,979 bytes (58.2 GiB) |
| SHA-256 | `c12f0926ac7fd56124dc85b9a09d0afb73ea3ff59836967188cc333097554f10` ([sha256.txt](./sha256.txt)) |
| Architecture | `qwen4exp` |
| Layers | 48 |
| Experts | 512, 10 active per token (`512x56B`) |
| Expert layout | version **9** — the folded layout, gated on by engines with the Gyro fold |
| Embedding | 2560, 24 attention heads, 2 KV heads |
| Context | 262,144 tokens (longer with YaRN) |
| License | Qwen Community License 1.0 (text embedded in the pack) |

Everything the engine, the server and the vision sidecar need is in the one file: weights, tokenizer and chat template, the **MTP** drafter (dense head + draft vocabulary), the 8-bit hyper-connection copies (`hc8`), and the vision projector (`vision/mmproj`, 907 MB) with its text vocabulary.

## What it was built from

Both sources are recorded in the pack's own `meta` section, with SHA-256 fingerprints:

- `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` — 58,487,015,808 bytes, fingerprint `2e166dc896918235b044a7da94250db550ef0830fb9d9ddc6c7b3fc1ff61275e`
- `mmproj-BF16.gguf` — 907,542,944 bytes, fingerprint `d866d5d45fb4b74f4a3633fac06864308edb371d77284c9afc71dcd3f4c2be44`

The drafter's tensors are not in the model GGUF: it carries no next-n block. They are the BF16 `mtp.*` tensors pinned to the base model commit `de4b8e4d43b917e7706784d8bb445c9af86a3540`, fetched by `tools/convert/mtp_fetch.py` and recorded in the pack's `meta.mtp` as `source_sha256`. The draft vocabulary is `data/draft-vocab/qwen4-mtp.txt` (248,320-token vocabulary, 24,000 sampled ids).

Converter: `tools/convert/convert.py` from the Basalt tree with Gyro support, with `--compat-bf16` on the projections that carry `IQ4_NL` in the source (dequantize → bf16, with the measured maximum absolute error stored per tensor). The hyper-connection tensors that were already BF16 converted exactly. The source metadata names `Agention` as the quantizer of the source GGUF. The original GGUF metadata block is kept in the pack's `gguf` section, so nothing the source said about itself is lost.

The drafter's dense head is the checkpoint head, not a self-distilled one: `meta.mtp.dense.tuning` is `null`. A tuned head is a separate artifact that this build did not have, so draft acceptance here is what the untuned head gives.

## Gyro-M pack

The second pack of this repository, converted from the **Gyro-M** source GGUF on the same tree (`70bf1406c3`): the same architecture as the Gyro-S pack — `qwen4exp`, 48 layers, 512 experts with 10 active per token (`512x56B`), embedding 2560, context 262,144 — and the same folded expert format: APR trellis codes in the block-Hadamard-rotated basis, expert layout version 9.

### File

| | |
|---|---|
| File | `Qwen3.8-Flash-Next-Gyro-M.basalt` |
| Size | 95,940,372,457 bytes (89.4 GiB) |
| SHA-256 | `b07e49844faf71e139a5f7697627415bf8855cfe6e3f0bab4537201670f6ecc5` ([sha256.txt](./sha256.txt)) |
| Expert layout | version **9** — the folded layout, gated on by engines with the Gyro fold |

### What it was built from

- `Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf` — 91,965,774,272 bytes, fingerprint `8d0b8eaa0cf0527ef3929f33ec4f9b91475f0279819dc5c669537941d030d8f5`
- `mmproj-BF16.gguf` — 907,542,944 bytes, fingerprint `d866d5d45fb4b74f4a3633fac06864308edb371d77284c9afc71dcd3f4c2be44` — the same vision projector as the Gyro-S pack

The MTP drafter inputs are the same pinned tensors as in the Gyro-S pack — `meta.mtp.source_sha256` matches it exactly — and the draft vocabulary is the same 24,000 sampled ids. Converter: `tools/convert/convert.py` at `70bf1406c3` with `--compat-bf16`: 460 tensors were converted to the native sections — 363 dequantized from `Q8_0` (round-to-nearest-even, the measured maximum absolute error stored per tensor) and 97 from `F32`, 96 of them exactly (their values are BF16's) and one to f16 by the loader. Every conversion is recorded in `meta.conversions` with its source checksum. The source GGUF's own tensors and metadata are kept as-is in the pack's `gguf` section — 55.8 GiB against the Gyro-S pack's 30.4 GiB, because the Gyro-M source stores its dense weights in `Q8_0` — and its keys name `Agention` as the quantizer: `agention.encoder` reads "Agention rotor encoder (APR), Gyro-M release 2026-10-01".

### Bench on this pack

Two warm repetitions of `basalt-bench` on the same host, build `70bf1406c3`, the same run config as the Gyro-S re-bench in Verification: prefill 218 ± 3 tok/s at 16384; decode conv 31 ± 1, struct 51 ± 1, prose 31 ± 1 tok/s; MTP acceptance 63.6 / 96.8 / 60.2 %. The numbers are lower than the Gyro-S re-bench's because this is the larger variant on this host: the engine streamed about 10 GiB of its 35.0 GiB model from the SSD (the Gyro-S pack streamed about 3.7 of 28.2) and served 12829 experts (15.6 GiB) from SSD against 9782 (9.6 GiB); struct acceptance is the exception, 96.8 % against 85.4 %. Run config: `bin/basalt-bench --model Qwen3.8-Flash-Next-Gyro-M.basalt -t conv,struct,prose -p 16384 -r 2 -- --resident-experts --resident-budget-gib 24 --max-context 131072 --kv int8 --kv-resident 20480 --vram-reserve-mib 128 --ram-reserve-mib 1 --ple-io direct --ple-row-cache 0`.

## Requirements

Basalt with the Gyro trellis support, which is [PR #1782](https://github.com/jesdga95/basalt/pull/1782) until it lands on `main`. Build `qwen4exp` only, which is a fraction of a full build:

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
git fetch origin pull/1782/head:gyro && git switch gyro
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
```

A pack with folded experts is refused at start on a tree without the fold, rather than run in the wrong basis — so an older binary will say so instead of producing garbage. Layout version 9 is the number an engine without the fold refuses.

## Running it

58 GiB does not fit on one consumer card. Basalt splits it: attention and dense weights on the Blackwell card(s), the experts across peer cards, and the rest in system RAM (`--resident-budget-gib`), reading whatever neither holds from the SSD. What lands where is planned at start and printed in the server log (`resident`, `plan`, `kv` lines), so the first run tells you which knobs to turn on your machine.

```json
{
  "version": 2,
  "models": [{ "model": "Qwen3.8-Flash-Next-Gyro-S.basalt", "gpu": "0", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server speaks the OpenAI and Anthropic APIs on `127.0.0.1:8080`. Every setting is in the [configuration docs](https://github.com/jesdga95/basalt/blob/main/docs/configuration/index.md); the model page is [Qwen3.8-Flash-Next](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen38-flash-next.md).

## Verification

- `tools/convert/convert.py --verify` against the source GGUF: every section's SHA-256 plus all 1,224 source tensors — 0 differ, 0 copied from another pack.
- The pack's recorded `meta.mtp.source_sha256` is the pinned checkpoint's own checksum of the 31 drafter tensors, checked by `tools/convert/mtp_fetch.py verify`.
- The tree at `70bf1406c3` reads expert layout version 9 (`kExpertLayoutVersion = 9`) and the `mtp/*` sections.
- The CPU trellis expert rows match the reference rows (`tq_expert_parity`), and the folded layer's Hadamard rotation is verified as its own inverse and against the reference (`hadamard_test`).
- Measured rows for this pack are in [PR #1782](https://github.com/jesdga95/basalt/pull/1782).
- Re-bench on the rebuilt pack (two warm repetitions of `basalt-bench`, same host): prefill 823 ± 7 tok/s at 16384; decode conv 44 ± 1, struct 59 ± 2, prose 42 ± 0 tok/s; MTP acceptance 66.6 / 85.4 / 62.0 %. Run config: `bin/basalt-bench --model Qwen3.8-Flash-Next-Gyro-S.basalt -t conv,struct,prose -p 16384 -r 2 -- --resident-experts --resident-budget-gib 24 --max-context 131072 --kv int8 --kv-resident 20480 --vram-reserve-mib 128 --ram-reserve-mib 1 --ple-io direct --ple-row-cache 0`.

## Precision

The Gyro format in one line: a folded expert stores `W · diag(s) · H_128ᵀ` per block of 128 inputs, where `H_128` is the normalized Sylvester–Walsh–Hadamard matrix and `s` is a ±1 sign vector, so every activation entering a folded weight goes through `H_128(s ⊙ x)` before it is quantized. The weights themselves are the APR trellis formats: 128 weights per block = one fp16 scale plus 64 trellis steps of K bits, each step's 15-bit state hashed to a point of a 2048-point fp16 codebook. Full write-up: [precision/qwen38-flash-next](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen38-flash-next.md).

## License and credit

The base model is Qwen3.8-Flash-Next, under the **Qwen Community License 1.0**; the full text is embedded in the pack and must travel with any redistribution. The Gyro-M/Gyro-L format work this builds on is by [@wo73927](https://github.com/wo73927) ([#392](https://github.com/jesdga95/basalt/pull/392)) and [@virtueer](https://github.com/virtueer) ([#13](https://github.com/jesdga95/basalt/pull/13)); the source GGUF is by `Agention`.
