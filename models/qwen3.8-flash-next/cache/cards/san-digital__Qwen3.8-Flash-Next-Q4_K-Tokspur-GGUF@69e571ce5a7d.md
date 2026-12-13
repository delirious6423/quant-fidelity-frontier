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

Run the full 177B text model on an Apple silicon Mac with at least 128 GB of unified memory. The 118.2 GB download includes all 512 experts and the built-in MTP drafter.

**These files need tokspur.** The 52B figure on Hugging Face counts the embeddings in the base file. The full text model includes the GPU weights in the second file. For llama.cpp, see the [standard Qwen4 shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [Qwen4 drafter](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2).

## Run on your Mac

[Install tokspur](https://tokspur.com/get-started/) on macOS 26 or later. We tested it on a 40-core M5 Max with 128 GB of memory.

```sh
tokspur --model flash-next pull
tokspur --model flash-next serve --speed-preset
```

Metal 4 NAX acceleration on M5 requires macOS 27 or later.

Already have the files? Keep the folder layout below and run `tokspur --model flash-next serve /path/to/model-folder --speed-preset`.

For Chat Completions, use `http://127.0.0.1:18081/v1`, model `tokspur` and the key from `tokspur --model flash-next key`. [Client setup](https://tokspur.com/docs/integrations/)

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

## Add DFlash2

For the setup we used in the Rust tests, download the [1.21 GB drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) and start the server with these settings.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

## Flash-Next speed with DFlash2

On a 128 GB MacBook Pro with a 40-core M5 Max, tokspur 0.7.0 returned **230.5 tokens/s** across 4 Rust completions with the 32K draft vocabulary. The 8K setting reached 231.1 tokens/s.

We timed the full HTTP requests. Each reused all 2,048 prompt tokens. We tested greedy and sampled answers to 2 prompts. All 12 answers across 3 configurations passed the compiler checks. [Test conditions](https://tokspur.com/results/#flash-next-rust)

## How it was made

We converted Qwen's 131 original BF16 shards. Most routed experts use Q4_K. Attention, routers and the output head use Q8_0 or higher precision. In a `llama-perplexity` comparison over 32 chunks of 2,048 tokens, perplexity was 4.539 for this pack and 4.565 for the 4-bit UD-Q4_K_XL reference. Top-token agreement between those two quantisations was 90.52%. [Original Qwen weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/34567a4712bc9766c4449e2e98e4468bfa24d915)

## Licence

The weights use the Qwen Community License 1.0. See sections 1 and 2 for commercial attribution thresholds and the separate licence for Model as a Service and AI Work Assistant businesses. The tokspur runtime uses Apache 2.0. [Weight licence](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE) | [Credits](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/NOTICE) | [Runtime on GitHub](https://github.com/san-digital/tokspur)
