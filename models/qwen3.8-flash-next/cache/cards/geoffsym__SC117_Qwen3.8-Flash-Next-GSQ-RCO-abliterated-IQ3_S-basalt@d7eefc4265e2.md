---
license: apache-2.0
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
tags:
- basalt
- qwen3.8
- flash-next
- moe
- mixture-of-experts
- iq3_s
- abliterated
- uncensored
- long-context
- reasoning
library_name: basalt
pipeline_tag: image-text-to-text
---

# Qwen3.8-Flash-Next abliterated GSQ-RCO IQ3_S — Basalt pack

Single-file `.basalt` pack (format v2) of the SC117 abliterated
Qwen3.8-Flash-Next GSQ-RCO IQ3_S quantization, for the
[Basalt](https://github.com/jesdga95/basalt) inference engine. Carries vision
projector and MTP drafter sections; serves with `--vision dynamic` and MTP
speculation.

## Provenance

1. **Base model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
   under the Qwen Community License 1.0 (see `LICENSE-QWEN` in this repo).
2. **Quantization:** [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
   IQ3_S — GSQ-RCO mixed-precision quantization with per-tensor allocation profiles.
3. **Abliteration:** [SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)
   (apache-2.0) — transplants 144 residual-write tensors from an uncensored GGUF
   into the already-quantized ISTA-DASLab IQ3_S, keeping the GSQ scales. See
   their model card for the full methodology.

Source shards: `IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf`
and `-00002-of-00002.gguf`.

## Build

Converted 2026-11-25 from the upstream IQ3_S GGUF shards with Basalt's
`tools/convert/convert.py` (`--gguf` source, `--sections-from` the official
Qwen3.8-Flash-Next IQ3_S Basalt pack, which supplies the MTP drafter, vision
projector, and tokenizer sections). Pack format v2.

This is not a refusal-evaluated artifact; abliteration quality depends on the
upstream transplant. The benchmark numbers below are from this pack in its
production serving configuration.

## License

The upstream SC117 GGUF is apache-2.0 and this pack mirrors that. The base
model Qwen3.8-Flash-Next remains under the Qwen Community License 1.0 (see
`LICENSE-QWEN` in this repo); quantization lineage: ISTA-DASLab GSQ-RCO →
SC117 abliterated transplant.

## Benchmarks

Basalt `0.6.2.271.g695c8ab7f-1`, RTX 5060 Ti 16 GB, benched 2026-12-03:

| Metric | Value |
| --- | ---: |
| Prefill | 457.7 tok/s |
| Decode | 47.8 tok/s |
| MTP draft acceptance | 76.1% |
| VRAM | 14.04 GiB |
| System RAM | 52.55 GiB |
| Context | 262,144 @ int8 KV |

Benched with `--prefill-cpu-share 0.55`, matching the serving configuration.

## Serving

```bash
basalt-inference serve SC117_Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S.basalt \
  --alias qwen3.8-flash-next-abliterated-iq3-s-256k \
  --max-context 262144 \
  --kv int8 \
  --vision dynamic \
  --vram-reserve-mib 1024 \
  --prefill-cpu-share 0.55
```

## Integrity

- File: `SC117_Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S.basalt`
- Size: 87,891,346,515 bytes (81.85 GiB)
- SHA-256: `6a956c02abc4edf7162dbb8d1bd1da2b0f7d6313fa35e11d0abccc87102b42fc`
