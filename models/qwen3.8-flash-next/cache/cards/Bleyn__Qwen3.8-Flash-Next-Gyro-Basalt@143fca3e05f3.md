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

# Qwen3.8-Flash-Next — Gyro-S (Basalt pack)

A `.basalt` pack of **Qwen3.8-Flash-Next Gyro-S** for the [Basalt](https://github.com/jesdga95/basalt) engine. The routed experts are stored as **APR trellis** codes in a block-Hadamard-rotated basis (the Gyro fold), in ggml pack types 144–149.

This is the **S** member of the Gyro family. Gyro-S, Gyro-M and Gyro-L share one format — same layout version, same `experts.hadamard` metadata, same fold — and differ only in the trellis type each role carries. **Only Gyro-S is verified here**; M and L are supported by the same code path but were not decoded when this pack was published.

The non-Gyro packs of the same base model (NVFP4, Q8_0, the Unsloth quants) are on [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt); this repository adds the APR trellis experts to that set.

## File

| | |
|---|---|
| File | `Qwen3.8-Flash-Next-Gyro-S.basalt` |
| Size | 62,515,949,038 bytes (58.2 GiB) |
| SHA-256 | `a7feadffc804e217cbf0b57836aa1f25b92d6854530fc4d4e4a9f851b454db26` ([sha256.txt](./sha256.txt)) |
| Architecture | `qwen4exp` |
| Layers | 48 |
| Experts | 512, 10 active per token (`512x56B`) |
| Embedding | 2560, 24 attention heads, 2 KV heads |
| Context | 262,144 tokens (longer with YaRN) |
| License | Qwen Community License 1.0 (text embedded in the pack) |

Everything the engine, the server and the vision sidecar need is in the one file: weights, tokenizer and chat template, the **MTP** drafter (self-distilled dense head + draft vocabulary), the 8-bit hyper-connection copies (`hc8`), and the vision projector (`vision/mmproj`, 907 MB) with its text vocabulary.

## What it was built from

Both sources are recorded in the pack's own `meta` section, with SHA-256 fingerprints:

- `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` — 58,487,015,808 bytes
- `mmproj-BF16.gguf` — 907,542,944 bytes

Converter: `tools/convert/convert.py` from the Basalt tree with Gyro support. The per-tensor conversion record shows `--compat-bf16` on the projections that carry `IQ4_NL` in the source (dequantize → bf16, with the measured maximum absolute error stored per tensor). The hyper-connection tensors that were already BF16 converted exactly. The source metadata names `Agention` as the quantizer of the Gyro-S GGUF. The original GGUF metadata block is kept in the pack's `gguf` section, so nothing the source said about itself is lost.

## Requirements

Basalt with the Gyro trellis support, which is [PR #1782](https://github.com/jesdga95/basalt/pull/1782) until it lands on `main`. Build `qwen4exp` only, which is a fraction of a full build:

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
git fetch origin pull/1782/head:gyro && git switch gyro
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j
```

A pack with folded experts is refused at start on a tree without the fold, rather than run in the wrong basis — so an older binary will say so instead of producing garbage.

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

- Loads and decodes with correct text on an sm_120 card under the merged `v0.7.1` tree.
- The CPU trellis expert rows match the reference rows (`tq_expert_parity`), and the folded layer's Hadamard rotation is verified as its own inverse and against the reference (`hadamard_test`).
- No benchmark numbers are published for this pack: the machine used to check it cannot hold it resident, so any row would measure paging rather than the format.

## Precision

The Gyro format in one line: a folded expert stores `W · diag(s) · H_128ᵀ` per block of 128 inputs, where `H_128` is the normalized Sylvester–Walsh–Hadamard matrix and `s` is a ±1 sign vector, so every activation entering a folded weight goes through `H_128(s ⊙ x)` before it is quantized. The weights themselves are the APR trellis formats: 128 weights per block = one fp16 scale plus 64 trellis steps of K bits, each step's 15-bit state hashed to a point of a 2048-point fp16 codebook. Full write-up: [precision/qwen38-flash-next](https://github.com/jesdga95/basalt/blob/main/docs/precision/qwen38-flash-next.md).

## License and credit

The base model is Qwen3.8-Flash-Next, under the **Qwen Community License 1.0**; the full text is embedded in the pack and must travel with any redistribution. The Gyro-M/Gyro-L format work this builds on is by [@wo73927](https://github.com/wo73927) ([#392](https://github.com/jesdga95/basalt/pull/392)) and [@virtueer](https://github.com/virtueer) ([#13](https://github.com/jesdga95/basalt/pull/13)); the Gyro-S GGUF is by `Agention`.

Gyro-M and Gyro-L packs will be published in this repository as they are converted.
