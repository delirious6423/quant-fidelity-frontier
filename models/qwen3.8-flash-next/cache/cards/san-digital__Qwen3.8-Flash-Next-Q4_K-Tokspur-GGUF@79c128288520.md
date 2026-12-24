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

**Run the full 177B model on a Mac with 128 GB of unified memory.** Trace a bug across files in Claude Code or Codex CLI. Or [check a contract against your policies](https://tokspur.com/guides/review-a-contract/) and open the edits in Word. The model runs locally with no charge per token.

With DFlash2, the [v0.13.0 candidate](https://tokspur.com/results/#flash-archive) answered 208 questions about million-token archives in **24m 24s** on a 128 GB M5 Max. That’s down from **55m 10s** with v0.12.0. It got **14 more answers right**.

The 118.2 GB download includes all 512 routed experts and the built-in MTP drafter. The base GGUF holds the embeddings and vocabulary. The companion GPU file holds the rest of the model. You need both files and [tokspur](https://tokspur.com/).

**Using a smaller Mac?** [Qwen4 with DFlash2](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) starts at 32 GB.

## Run on your Mac

[Install tokspur v1.1.0](https://tokspur.com/get-started/) on an Apple silicon Mac with macOS 26 or later. M1 to M4 Macs use Metal 3.2. For Metal 4 on M5, use macOS 27 or later. Already using tokspur? Run `tokspur update` and restart the server.

```sh
tokspur --model flash-next pull
tokspur --model flash-next serve --speed-preset
```

These commands use the built-in MTP drafter. For repeated questions about the same files, try [DFlash2](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2).

Already have the files? Keep the layout below and run `tokspur --model flash-next serve /path/to/model-folder --speed-preset`.

In another terminal, run `tokspur --model flash-next key`. Use `tokspur` as the model name. Point Codex CLI at `http://127.0.0.1:18081/v1` or Claude Code at `http://127.0.0.1:18081`. [Client setup](https://tokspur.com/docs/integrations/agents/)

## Ask another question about the same file

While Flash-Next summarises a report, ask it to list the figures behind each recommendation. [Live forks](https://tokspur.com/guides/live-forks/) let you start up to 3 more chats from the same prompt or the latest checkpoint while the first reply continues.

We tested this option on a 128 GB M5 Max. It uses [DFlash2](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) and a 32,768-token window. The standard setup above uses MTP. Use text Chat Completions at temperature zero with thinking off. Leave out tools and custom stops.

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

## Give Flash-Next a million tokens

For this longer window, restart the server without live forks.

The optional [DFlash2 drafter](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) adds 1.21 GB. Keep your files in the same order and put each new question last. With DFlash2 at temperature zero, tokspur can [reuse long stretches of identical text from memory](https://tokspur.com/docs/configuration/#cache). This also works with shorter context windows.

On M5 Macs with at least 128 GB and macOS 27 or later, try the experimental million-token window. Close other memory-heavy apps first. The limit includes the prompt, tool results and reply.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache \
  --context-length 1048576 --native-memory-gib 116 --kv-mode share --parked-lanes-mib 1024
```

## How fast is a follow-up?

We asked Flash-Next to find records and apply rules in 2 synthetic archives of just over a million tokens each. We ran both builds on a 128 GB M5 Max with DFlash2. Each started with an empty cache.

| Build | Total time | Median cached reply | Exact answers |
| --- | ---: | ---: | ---: |
| [v0.12.0](https://github.com/san-digital/tokspur/releases/tag/v0.12.0) | 55m 10s | 931 ms | 122/208 |
| [v0.13.0 candidate, 17th December 2026](https://github.com/san-digital/tokspur/pull/42) | **24m 24s** | **435 ms** | **136/208** |

The v0.13.0 candidate took about 11 minutes to read each archive and answer the first question. The median covers the 206 short follow-ups. Flash-Next corrected 16 mistakes and missed 2 answers that v0.12.0 got right. [What we measured](https://tokspur.com/results/#flash-archive)

For smaller projects, replace the last line of the serve command with `--context-length 262144` to keep the default 96 GiB worker limit.

## Coding speed

With tokspur 0.11.0 and DFlash2, Flash-Next wrote 4 Rust programs at **232.4 tokens/s** across complete HTTP requests on a 128 GB M5 Max. Each reused 2,048 prompt tokens. All 4 compiled and passed execution tests. [Rust results and settings](https://tokspur.com/results/#flash-next-rust)

## How it was made

We converted Qwen's 131 original BF16 shards into Planar Pack v3. Routed experts use Q4_K while attention, routers and the output head retain Q8_0 or higher precision. Across 32 chunks of 2,048 tokens in `llama-perplexity`, this pack scored **4.539** perplexity against 4.565 for the 4-bit UD-Q4_K_XL reference, with 90.52% top-token agreement. [Original Qwen weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/34567a4712bc9766c4449e2e98e4468bfa24d915)

## Licence

The weights use the Qwen Community License 1.0. See sections 1 and 2 for commercial attribution thresholds and separate licensing for Model as a Service and AI Work Assistant products. The tokspur runtime uses Apache 2.0. [Weight licence](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE) | [Credits](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/NOTICE) | [Custom engineering](https://tokspur.com/consulting/) | [Runtime on GitHub](https://github.com/san-digital/tokspur)
