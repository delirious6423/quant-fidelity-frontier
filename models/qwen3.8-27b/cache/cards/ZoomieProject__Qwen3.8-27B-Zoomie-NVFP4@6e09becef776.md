---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
- zoomie
- compressed-tensors
---

# Qwen3.8-27B for Zoomie, NVFP4

`model.zoomie` is the Zoomie weight pack of Qwen3.8-27B quantized to the NVFP4 recipe. A
Zoomie serving binary is built for one pack and accepts no other.

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (BF16).
- Recipe: `recipe.toml` (`tools/publish/recipes/qwen3_5/nvfp4`), quantized with llmcompressor 0.15.0, compressed-tensors 0.20.1, transformers 5.20.2, accelerate 1.16.0.
- Pack: `model.zoomie`, 19.84 GiB, SHA-256 `08d4a92dc1aaec9e97db1494cf1ca5133c2ef156df10382240f383fe4d2220a0`.
- Licence: Apache-2.0, as the source model.

| Role | Scheme |
|---|---|
| MLP, MoE experts and shared expert, but the last 8 decoder layers | NVFP4: FP4 weights and activations, an FP8 scale per 16 values and a global scale |
| MLP, MoE experts and shared expert of the last 8 decoder layers | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Attention q/k/v/o | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| GDN in_proj_qkv, in_proj_z and out_proj | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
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
checkpoint = "hf://datasets/ZoomieProject/zoomie-check/publish/Qwen3.8-27B/nvfp4/compressed-tensors@b242ad85e02f712a1a83d930eb2455b11d0a829c"
pack = { hub = "ZoomieProject/Qwen3.8-27B-Zoomie-NVFP4", revision = "e4912830af64b47b57726114c0615ff420e006a1", sha256 = "08d4a92dc1aaec9e97db1494cf1ca5133c2ef156df10382240f383fe4d2220a0" }

[build]
family = "sm120f"

[scheduler]
max_seqs = 256
EOF
zoomie build build.toml -o out/
out/zoomie-serve --pack out/model.zoomie --host 0.0.0.0 --port 8000
```

`checkpoint` names the compressed-tensors checkpoint the pack was made from,
`publish/Qwen3.8-27B/nvfp4/compressed-tensors` in the dataset `ZoomieProject/zoomie-check` at commit `b242ad85e02f712a1a83d930eb2455b11d0a829c`, as the
repository's `source.json` records it; `zoomie build` refuses any other.
