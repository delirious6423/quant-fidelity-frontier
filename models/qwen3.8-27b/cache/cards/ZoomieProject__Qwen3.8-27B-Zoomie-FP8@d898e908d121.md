---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- zoomie
- compressed-tensors
---

# Qwen3.8-27B for Zoomie, FP8

`model.zoomie` is the Zoomie weight pack of Qwen3.8-27B quantized to the FP8 recipe. A
Zoomie serving binary is built for one pack and accepts no other.

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (BF16).
- Recipe: `recipe.toml` (`tools/publish/recipes/qwen3_5/fp8`), quantized with llmcompressor 0.15.0, compressed-tensors 0.20.1, transformers 5.20.2, accelerate 1.16.0.
- Pack: `model.zoomie`, 31.10 GiB, SHA-256 `0fdd0a5a22babb0b250db6f86a2fe5d2391f5c5bbcb2746e6cd032a21dab8051`.
- Licence: Apache-2.0, as the source model.

| Role | Scheme |
|---|---|
| MLP, MoE experts and shared expert | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Attention q/k/v/o | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| lm_head, when not tied to the embedding | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Embedding | FP8, one scale per row |
| KV cache | FP8, static per-tensor scales, calibrated |
| Every other linear layer, the vision tower | BF16 |

The vision tower is kept; the MTP layers are not packed.

## Build

`zoomie build` builds from this pack: it downloads `model.zoomie` and the checkpoint recorded beside
it (config, tokenizer, safetensors headers, `facts.json`; never weights), checks the pack's SHA-256
and builds the serving binary for one GPU family (`sm120f` or `sm90a`).

```sh
cat > build.toml <<'EOF'
[model]
checkpoint = "hf://datasets/ZoomieProject/zoomie-check/publish/Qwen3.8-27B/fp8/compressed-tensors@7170fc3b1a791af8464f60fd6dc95cef8ce61fdb"
pack = { hub = "ZoomieProject/Qwen3.8-27B-Zoomie-FP8", revision = "3c39851c8a1a18fd5f83cb8b64ce70fb98e0cfe7", sha256 = "0fdd0a5a22babb0b250db6f86a2fe5d2391f5c5bbcb2746e6cd032a21dab8051" }

[build]
family = "sm120f"

[scheduler]
max_seqs = 256
EOF
zoomie build build.toml -o out/
out/zoomie-serve --pack out/model.zoomie --host 0.0.0.0 --port 8000
```

`checkpoint` names the compressed-tensors checkpoint the pack was made from,
`publish/Qwen3.8-27B/fp8/compressed-tensors` in the dataset `ZoomieProject/zoomie-check` at commit `7170fc3b1a791af8464f60fd6dc95cef8ce61fdb`, as the
repository's `source.json` records it; `zoomie build` refuses any other.
