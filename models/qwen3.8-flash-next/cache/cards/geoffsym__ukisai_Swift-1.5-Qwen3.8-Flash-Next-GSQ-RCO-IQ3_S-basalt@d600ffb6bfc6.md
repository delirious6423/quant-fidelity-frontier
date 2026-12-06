---
license: other
license_name: swift-open-license-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- basalt
- qwen3.8
- flash-next
- moe
- mixture-of-experts
- iq3_s
- reasoning
- token-efficient
library_name: basalt
pipeline_tag: image-text-to-text
---

# Swift-1.5 Qwen3.8-Flash-Next GSQ-RCO IQ3_S — Basalt pack

Single-file `.basalt` pack (format v2) of the ukisai Swift-1.5
Qwen3.8-Flash-Next GSQ-RCO IQ3_S quantization, for the
[Basalt](https://github.com/jesdga95/basalt) inference engine. Swift-1.5 is a
token-efficient reasoning finetune. Carries vision projector and MTP drafter
sections; serves with `--vision dynamic` and MTP speculation.

## Provenance

1. **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
   under the Qwen Community License 1.0 (see `LICENSE-QWEN` in this repo).
2. **Finetune + quantization:** [ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
   — Swift's GSQ refinement over the ISTA-DASLab GSQ-RCO per-tensor allocation
   profiles, released under the Swift Open License v1.0. See their model card
   for methodology and evaluations.

Source shards: `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
and `-00002-of-00002.gguf`.

## Build

Converted 2026-11-25 from the upstream IQ3_S GGUF shards with Basalt's
`tools/convert/convert.py` (`--gguf` source, `--sections-from` the official
Qwen3.8-Flash-Next IQ3_S Basalt pack, which supplies the MTP drafter, vision
projector, and tokenizer sections). Pack format v2.

## License

Released under the **Swift Open License v1.0** (see `LICENSE`; upstream
`NOTICE` retained per §4(d)). Redistribution in object form — including
converted weights — is permitted under the §4 conditions. §5 limits *commercial*
use to entities at or below the US$1M revenue threshold; the base model remains
under the **Qwen Community License 1.0** (`LICENSE-QWEN`), per §4(e).

## Benchmarks

Basalt `0.6.2.271.g695c8ab7f-1`, RTX 5060 Ti 16 GB, benched 2026-12-03:

| Metric | Value |
| --- | ---: |
| Prefill | 449.1 tok/s |
| Decode | 49.0 tok/s |
| MTP draft acceptance | 74.8% |
| VRAM | 14.04 GiB |
| System RAM | 52.54 GiB |
| Context | 262,144 @ int8 KV |

Benched with `--prefill-cpu-share 0.55`, matching the serving configuration.

## Serving

```bash
basalt-inference serve ukisai_Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.basalt \
  --alias swift-1.5-flash-next-iq3-s-256k \
  --max-context 262144 \
  --kv int8 \
  --vision dynamic \
  --vram-reserve-mib 1024 \
  --prefill-cpu-share 0.55
```

## Integrity

- File: `ukisai_Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.basalt`
- Size: 87,771,840,453 bytes (81.74 GiB)
- SHA-256: `23ec53c2baeb96556eef0e0f193da505878f26caa13a9ccdf85a5dacb975ef80`
