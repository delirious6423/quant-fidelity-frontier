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

Run the full 177B Flash-Next text model, including all 512 experts, on a 128 GB M5 Max Mac. This 118.2 GB download includes the model, tokenizer and built-in MTP draft head. The weights are already packed for tokspur's Metal runtime. [Get tokspur](https://tokspur.com/get-started/) | [Matching DFlash2 drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2)

## Run on your Mac

Use a 40-core M5 Max with 128 GB of unified memory and macOS 26 or later (macOS 27 or later for Metal 4 NAX). After installing tokspur, run these commands.

```sh
tokspur pull
tokspur serve --speed-preset
```

The server checks the files and listens at `http://127.0.0.1:18081/v1`. Use model name `tokspur` and your local API key. If you already have this repository on disk, run `tokspur serve /path/to/model-folder --speed-preset`. Keep the three files together in their original layout. [Client setup](https://tokspur.com/get-started/)

For faster decoding with the separate tokspur DFlash2 drafter, use these commands instead.

```sh
tokspur pull --dflash2
tokspur serve --speed-preset --drafter dflash2 --shared-prefix-cache
```

## Speed on Rust completions

On a 128 GB MacBook Pro with a 40-core M5 Max, tokspur 0.7.0 delivered **230.5 tokens/s end to end** with the usual 32K DFlash2 speed preset. We sent two cached Rust prompts and scored one greedy and one sampled answer to each. Each request reused all 2,048 prompt tokens. We divided the total output by the full HTTP time. The optional 8K draft vocabulary reached 231.1 tokens/s on the same test. All 12 Rust grades passed across the three configurations. [Results and test conditions](https://tokspur.com/results/)

## What's in the download?

| File | Size | Contents |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-Q4_K.tokspur.gguf` | 85.9 GB | Planar Pack v3 with the GPU weights |
| `Qwen3.8-Flash-Next-base.gguf` | 29.5 GB | Token embeddings, vocabulary, metadata and chat template |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2.79 GB | The built-in MTP draft head |

The planar layout needs tokspur. The base GGUF contains the embeddings and metadata, so loading it alone in llama.cpp will leave the transformer weights missing. For Qwen4 weights that work in both runtimes, see the [standard Q4_K shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and [tokspur Q8_0 drafter](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2).

## How it was made

We converted Qwen's 131 original BF16 shards. Most routed experts use Q4_K. Attention, routers and the output head use Q8_0 or higher precision. In a `llama-perplexity` comparison over 32 chunks of 2,048 tokens, perplexity was 4.539 for this pack and 4.565 for the 4-bit UD-Q4_K_XL reference. Top-token agreement between those two quantisations was 90.52%. [Original Qwen weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/34567a4712bc9766c4449e2e98e4468bfa24d915)

<details>
<summary>File sizes and SHA-256 checksums</summary>

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-Q4_K.tokspur.gguf` | 85,889,703,936 | `0967101337bbadc937e18a66b695a944bb1194f12d32bada66d6c0080fd51049` |
| `Qwen3.8-Flash-Next-base.gguf` | 29,486,514,464 | `6e27f395dc7527953671f79f03b9554c6136062dbdc6128116f82e02d3cee36a` |
| `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | 2,786,568,256 | `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6` |

</details>

## Licence

The weights use the Qwen Community License 1.0. See sections 1 and 2 for commercial attribution thresholds and the separate licence for Model as a Service and AI Work Assistant businesses. The tokspur runtime uses Apache 2.0. [Weight licence](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE) | [Credits](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/NOTICE) | [Runtime on GitHub](https://github.com/san-digital/tokspur)
