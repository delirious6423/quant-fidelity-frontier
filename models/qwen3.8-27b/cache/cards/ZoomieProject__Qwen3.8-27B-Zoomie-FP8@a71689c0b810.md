---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- zoomie
- compressed-tensors
---

# Qwen3.8-27B for Zoomie, FP8

`model.zoomie` is the [Zoomie](https://github.com/dillon-blake/Zoomie) weight pack of Qwen3.8-27B quantized to the
FP8 recipe. A Zoomie serving binary is built for one pack and accepts no other.

- Source: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (BF16).
- Recipe: `recipe.toml` (`tools/publish/recipes/qwen3_5/fp8`), quantized with llmcompressor 0.15.0, compressed-tensors 0.20.1, transformers 5.20.2, accelerate 1.16.0.
- Pack: `model.zoomie`, 31.10 GiB, SHA-256 `0fdd0a5a22babb0b250db6f86a2fe5d2391f5c5bbcb2746e6cd032a21dab8051`.
- Licence: Apache-2.0, as the source model ([its model card](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md)).

| Role | Scheme |
|---|---|
| MLP | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
| Attention q/k/v/o | FP8 weights, one scale per output channel; FP8 activations, dynamic per token |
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

It needs about 35.1 GiB of GPU memory (an estimate: the pack's
31.10 GiB plus about 4 GiB for the CUDA
context, working buffers and a minimal KV cache). It does not fit a 32 GB RTX 5090: use a GPU with more
memory, such as an RTX PRO 6000, H100 or H200.

## Model check

Results of the Zoomie v0.1.0 release check, measured on 2026-12-01 at development commit
`bd1f4e7d` (the reports record it in full).
Zoomie serving this pack was scored against two references served by vLLM 0.32.1rc1.dev438+g49d634bd6:
the **same-weights reference** (`publish/Qwen3.8-27B/fp8/reference/` in `ZoomieProject/zoomie-check`, the copy of this checkpoint
vLLM loads, served with an FP8 KV cache) and the **BF16 reference** (the BF16 original).
vLLM cannot run this checkpoint's embedding quantized, so for that role the
same-weights reference holds BF16 weights with the dequantized values.
Each of the 9 text prompts and 5 image prompts is scored teacher-forced on the BF16 reference's greedy continuation.
Top-1 is the fraction of positions where the most likely token agrees; mean KL is the KL
divergence from the reference in nats, over the reference's top 20 tokens and a tail bucket,
averaged over positions.

| Family | GPU | Prompts | Same weights: top-1 | Same weights: mean KL | BF16: top-1 | BF16: mean KL | Result |
|---|---|---|---|---|---|---|---|
| `sm120f` | NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs | text | 98.91% | 0.0033 | 99.02% | 0.0037 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/fp8/sm120f/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm120f` | NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs | image | 98.70% | 0.0055 | 98.45% | 0.0057 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/fp8/sm120f/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm90a` | NVIDIA H100 80GB HBM3, 132 SMs | text | 98.68% | 0.0038 | 98.56% | 0.0042 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/fp8/sm90a/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |
| `sm90a` | NVIDIA H100 80GB HBM3, 132 SMs | image | 98.21% | 0.0059 | 98.54% | 0.0064 | [pass](https://huggingface.co/datasets/ZoomieProject/zoomie-check/blob/main/check/reports/Qwen3.8-27B/fp8/sm90a/bd1f4e7d98e0a92ed0ead8781bc77c2cc487fba1/report.md) |

The quantization gap, vLLM serving this checkpoint against vLLM serving the BF16 original:

| Prompts | Top-1 | Mean KL |
|---|---|---|
| text | 99.02% | 0.0038 |
| image | 98.86% | 0.0051 |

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
checkpoint = "hf://datasets/ZoomieProject/zoomie-check/publish/Qwen3.8-27B/fp8/compressed-tensors@7170fc3b1a791af8464f60fd6dc95cef8ce61fdb"
pack = { hub = "ZoomieProject/Qwen3.8-27B-Zoomie-FP8", revision = "3c39851c8a1a18fd5f83cb8b64ce70fb98e0cfe7", sha256 = "0fdd0a5a22babb0b250db6f86a2fe5d2391f5c5bbcb2746e6cd032a21dab8051" }

[build]
family = "sm120f"

[scheduler]
max_seqs = 256
EOF
target/release/zoomie build build.toml -o out/
```

For an H100 or H200, set `family = "sm90a"`. `checkpoint` names the compressed-tensors checkpoint
the pack was made from, `publish/Qwen3.8-27B/fp8/compressed-tensors` in the dataset `ZoomieProject/zoomie-check` at commit
`7170fc3b1a791af8464f60fd6dc95cef8ce61fdb`, as the repository's `source.json` records it; `zoomie build` refuses any
other.

## Run

On a GPU of the binary's family, with the pack beside it:

```sh
out/zoomie-serve --pack out/model.zoomie --host 0.0.0.0 --port 8000
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
```

The server answers the OpenAI chat and completions API, with images as `image_url` parts.
