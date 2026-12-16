---
license: other
license_name: qwen-community-license-1.0
license_link: https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - apple-silicon
  - metal
  - tokspur
  - qwen3.8-flash-next
---

# Qwen3.8 Flash-Next Q4_K for tokspur

Run the full 177B Qwen3.8 Flash-Next text model locally on an Apple silicon Mac with at least 128 GB of unified memory and zero per-token API spend. The 118.2 GB download packs all 512 routed experts into Planar Pack v3 alongside the built-in MTP drafter.

**Built for [tokspur](https://tokspur.com/).** The 52B parameter count shown on Hugging Face reflects the base GGUF embeddings file, while the complete 177B model includes the Planar Pack v3 GPU weights in the companion file. For Macs from 32 GB upwards or llama.cpp setups, see the [Qwen4 Q4_K shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [Qwen4 DFlash2 drafter](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2).

## Run on your Mac

[Install tokspur](https://tokspur.com/get-started/) 0.12.0 or later on macOS 26 or later (Metal 4 NAX acceleration on M5 runs on macOS 27 or later).

```sh
tokspur --model flash-next pull
tokspur --model flash-next serve --speed-preset
```

Already have the files? Keep the folder layout below and run `tokspur --model flash-next serve /path/to/model-folder --speed-preset`.

Connect Claude Code, Codex, Claude Desktop (`tokspur mcp`) or any OpenAI client directly to `http://127.0.0.1:18081/v1` (`/v1/chat/completions`, `/v1/responses` and Anthropic `/v1/messages`) with model `tokspur` and the key from `tokspur --model flash-next key`, or export annotated Word `.docx` contract redlines via `tokspur review --export-docx`. [Client and agent setup](https://tokspur.com/docs/integrations/)

## Files to keep together

| File | Size | Contents |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-Q4_K.tokspur.gguf` | 85.9 GB | Planar Pack v3 with the GPU weights |
| `Qwen3.8-Flash-Next-base.gguf` | 29.5 GB | Token embeddings, vocabulary, metadata and chat template |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.79 GB | The built-in MTP draft head |

<details>
<summary>File sizes and SHA-256 checksums</summary>

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-Q4_K.tokspur.gguf` | 85,889,703,936 | `0967101337bbadc937e18a66b695a944bb1194f12d32bada66d6c0080fd51049` |
| `Qwen3.8-Flash-Next-base.gguf` | 29,486,514,464 | `6e27f395dc7527953671f79f03b9554c6136062dbdc6128116f82e02d3cee36a` |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2,786,568,256 | `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6` |

</details>

## Add DFlash2 and scale to 1M context

Pair Flash-Next with the [1.21 GB DFlash2 drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) for maximum throughput, and scale up to a **1,048,576-token (1M)** context window across 8 parallel coding agents sharing cached project prefixes.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

## Flash-Next speed in tokspur 0.11.0

On a 128 GB MacBook Pro with a 40-core M5 Max, tokspur 0.11.0 delivered **232.4 tokens/s** across 4 complete Rust HTTP completions with the 32K draft vocabulary, and **233.4 tokens/s** with the 8K setting. All 12 greedy and sampled responses across 3 configurations passed every Rust compiler check, reusing all 2,048 prompt tokens over HTTP.

On cached 256-token Rust HTTP requests, Flash-Next reached **254.7 tokens/s** (**1.01 seconds** complete response, **1.59 seconds** fresh first payload). With `--max-context-len 1048576 --agents 8`, 8 concurrent agents shared a cached prefix at **59.6 tokens/s** aggregate throughput with 16/16 verified answers. [Full benchmark results](https://tokspur.com/results/#flash-next-rust)

## How it was made

We converted Qwen's 131 original BF16 shards into Planar Pack v3. Routed experts use Q4_K while attention, routers and the output head retain Q8_0 or higher precision. Across 32 chunks of 2,048 tokens in `llama-perplexity`, this pack scored **4.539** perplexity against 4.565 for the 4-bit UD-Q4_K_XL reference, with 90.52% top-token agreement. [Original Qwen weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/34567a4712bc9766c4449e2e98e4468bfa24d915)

## Licence

The weights use the Qwen Community License 1.0. See sections 1 and 2 for commercial attribution thresholds and separate licensing for Model as a Service and AI Work Assistant products. The tokspur runtime uses Apache 2.0. [Weight licence](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE) | [Credits](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/NOTICE) | [Custom engineering](https://tokspur.com/consulting/) | [Runtime on GitHub](https://github.com/san-digital/tokspur)
