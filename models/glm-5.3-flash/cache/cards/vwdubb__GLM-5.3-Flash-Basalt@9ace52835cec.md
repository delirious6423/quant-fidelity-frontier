---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
tags:
  - basalt
  - glm5-next
  - gguf
  - quantization
  - iq1-s
---

# GLM-5.3-Flash — Basalt pack (UD-IQ1_S)

Basalt (`.basalt`) conversion of **GLM-5.3-Flash** at Unsloth's **UD-IQ1_S** quantization, for the
[jesdga95/basalt](https://github.com/jesdga95/basalt) inference engine. Architecture id `glm5next`
(`glm5-next`): 45 blocks + the pack's next-n drafter as the last block, KDA linear-attention blocks with
sparse-MLA between, 288 routed experts + 1 shared per layer, mHC hyper-connections.

## Files

| file | bytes | sha256 |
|---|---:|---|
| `GLM5.3-Flash-UD-IQ1_S.basalt` | 93,332,244,714 | `cc4f0eb485aabfec056c2fe6d24073d2f0ee5a193a616d4c60e4a44d6fd18d3a` |

Single file, 15 sections: tokenizer, dense + index, experts (78.03 GiB) + layout, gguf mirror (6.21 GiB),
mtp (next-n drafter) dense/experts, meta.

## Provenance

- Base model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (MIT)
- Source GGUFs: [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) `UD-IQ1_S`
  (3 shards, 86.7 GiB, MIT)
- Converter: basalt repo @ tag **v0.9.0**, `tools/convert/convert.py`:

```
python3 tools/convert/convert.py \
  --gguf GLM-5.3-Flash-UD-IQ1_S-00001-of-00003.gguf \
  --out GLM5.3-Flash-UD-IQ1_S.basalt
```

- Integrity: `convert.py --verify` reports **1412/1412 tensors equal to the source GGUFs** (pack is
  byte-identical to the GGUF outside the routed experts, per the engine's own audit method).

## Serving

```
basalt serve --model GLM5.3-Flash-UD-IQ1_S.basalt --max-context 32768
```

Engine ≥ 0.9.0. This architecture takes **no** `--kv`, no `--max-running` (single slot: the KDA state
belongs to one sequence), and no `--resident-experts` — it uses its own expert tier (experts homed in
RAM, card holds copies of hot experts). `--spec` is 0 by default; the bundled next-n drafter drafts only
with `--spec 5`, and the engine's docs measured drafting *losing* speed while experts are RAM-resident.
Vision is not implemented for this arch in the engine (text-only serving; the checkpoint's vision tower
is not included in this pack).

**NVIDIA DGX Spark (GB10, 128 GB unified):** this quant fits — the whole 78 GiB expert pool homes in
RAM with headroom, no SSD tier needed. Larger quants (NVFP4, IQ3_XXS) do not fit one Spark.

## Quality caveat

UD-IQ1_S is an aggressive quantization: on the engine's perplexity gate it measures PPL 6.31 against the
BF16 reference's 3.23, with ~69% top-1 agreement — coherent, but the largest gap of any pack in the
gate, largest exactly where the base model is confident. For quality-critical work use a heavier quant;
`UD-IQ2_XXS` (~95 GiB) also fits a 128 GB unified-memory box.

*Pack converted on a DGX Spark, Dec 2026. Not affiliated with Zhipu/zai-org or Unsloth.*
