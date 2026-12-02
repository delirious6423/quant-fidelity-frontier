---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- zoomie
- compressed-tensors
---

# Qwen3.8-27B for Zoomie, NVFP4

`model.zoomie` is the [Zoomie](https://github.com/dillon-blake/Zoomie) weight pack of Qwen3.8-27B quantized to the
NVFP4 recipe. A Zoomie serving binary is built for one pack and accepts no other.

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (BF16).
- Recipe: `recipe.toml` (`tools/publish/recipes/qwen3_5/nvfp4`), quantized with llmcompressor 0.15.0, compressed-tensors 0.20.1, transformers 5.20.2, accelerate 1.16.0.
- Pack: `model.zoomie`, 19.84 GiB, SHA-256 `08d4a92dc1aaec9e97db1494cf1ca5133c2ef156df10382240f383fe4d2220a0`.
- Licence: Apache-2.0, as the source model ([its model card](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md)).

| Role | Scheme |
|---|---|
| MLP, but the last 8 decoder layers | NVFP4: FP4 weights and activations, an FP8 scale per 16 values and a global scale |
| MLP of the last 8 decoder layers | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Attention q/k/v/o | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| GDN in_proj_qkv, in_proj_z and out_proj | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| lm_head, when not tied to the embedding | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Embedding | FP8, one scale per row |
| KV cache | FP8, static per-tensor scales, calibrated |
| Every other linear layer, the vision tower | BF16 |

The vision tower is kept; the MTP layers are not packed.

## Supported GPUs

A serving binary is built for one GPU family and runs on any GPU of it.

| Family | GPUs |
|---|---|
| `sm120f` | RTX PRO 6000 Blackwell |
| `sm90a` | H100, H200 |

On `sm90a`, which has no FP4 arithmetic, the NVFP4 layers run with BF16 activations: 4-bit
weights, as vLLM runs NVFP4 there.

It needs about 23.8 GiB of GPU memory (an estimate: the pack's
19.84 GiB plus about 4 GiB for the CUDA
context, working buffers and a minimal KV cache).

## Model check

Results of the Zoomie v0.1.0 release check, measured on 2026-12-01 at development commit
`bd1f4e7d` (the reports record it in full).
Zoomie serving this pack was scored against two references served by vLLM 0.32.1rc1.dev438+g49d634bd6:
the **same-weights reference** (`publish/Qwen3.8-27B/nvfp4/reference/` in `ZoomieProject/zoomie-check`, the copy of this checkpoint
vLLM loads, served with an FP8 KV cache) and the **BF16 reference** (the BF16 original).
vLLM cannot run this checkpoint's embedding quantized, so for that role the
same-weights reference holds BF16 weights with the dequantized values.
Each of the 9 text prompts and 5 image prompts is scored teacher-forced on the BF16 reference's greedy continuation.
Top-1 is the fraction of positions where the most likely token agrees; mean KL is the KL
divergence from the reference in nats, over the reference's top 20 tokens and a tail bucket,
averaged over positions.

| Family | GPU | Prompts | Same weights: top-1 | Same weights: mean KL | BF16: top-1 | BF16: mean KL | Result |
|---|---|---|---|---|---|---|---|
| `sm120f` | NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs | text | 96.55% | 0.0190 | 95.98% | 0.0254 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/nvfp4/sm120f/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm120f` | NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs | image | 95.77% | 0.0218 | 96.09% | 0.0245 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/nvfp4/sm120f/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm90a` | NVIDIA H100 80GB HBM3, 132 SMs | text | 96.95% | 0.0125 | 97.07% | 0.0148 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/nvfp4/sm90a/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm90a` | NVIDIA H100 80GB HBM3, 132 SMs | image | 97.64% | 0.0156 | 97.31% | 0.0156 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/nvfp4/sm90a/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |

The quantization gap, vLLM serving this checkpoint against vLLM serving the BF16 original:

| Prompts | Top-1 | Mean KL |
|---|---|---|
| text | 95.98% | 0.0247 |
| image | 96.83% | 0.0241 |

Structured outputs (a JSON schema, a required tool call, guidance grammars): `sm120f`: 4 of 4 pass; `sm90a`: 4 of 4 pass.
Each result links to its report in `ZoomieProject/zoomie-check`, with the thresholds, p99 and maximum KL and
the references' details.

## Build

`zoomie build` builds from this pack: it downloads `model.zoomie` and the checkpoint recorded beside
it (config, tokenizer, safetensors headers, `facts.json`; never weights), checks the pack's SHA-256
and builds the serving binary for one GPU family. It runs on a Linux x86_64 host with the CUDA
toolkit and needs no GPU; [docs/build.md](https://github.com/dillon-blake/Zoomie/blob/main/docs/build.md) lists what the host
needs. From a clone of the Zoomie repository:

```sh
cargo build --release -p zoomie-cli
cat > build.toml <<'EOF'
[model]
checkpoint = "hf://datasets/ZoomieProject/zoomie-check/publish/Qwen3.8-27B/nvfp4/compressed-tensors@b242ad85e02f712a1a83d930eb2455b11d0a829c"
pack = { hub = "ZoomieProject/Qwen3.8-27B-Zoomie-NVFP4", revision = "e4912830af64b47b57726114c0615ff420e006a1", sha256 = "08d4a92dc1aaec9e97db1494cf1ca5133c2ef156df10382240f383fe4d2220a0" }

[build]
family = "sm120f"

[scheduler]
max_seqs = 256
EOF
target/release/zoomie build build.toml -o out/
```

For an H100 or H200, set `family = "sm90a"`. `checkpoint` names the compressed-tensors checkpoint
the pack was made from, `publish/Qwen3.8-27B/nvfp4/compressed-tensors` in the dataset `ZoomieProject/zoomie-check` at commit
`b242ad85e02f712a1a83d930eb2455b11d0a829c`, as the repository's `source.json` records it; `zoomie build` refuses any
other.

## Run

On a GPU of the binary's family, with the pack beside it:

```sh
out/zoomie-serve --pack out/model.zoomie --host 0.0.0.0 --port 8000
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
```

The server answers the OpenAI chat and completions API, with images as `image_url` parts.
