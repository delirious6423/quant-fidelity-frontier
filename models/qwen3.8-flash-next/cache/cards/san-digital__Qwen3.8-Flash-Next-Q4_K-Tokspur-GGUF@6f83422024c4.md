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

# Qwen3.8 Flash-Next Q4_K

**Run the full 177B model on a Mac with 128 GB of unified memory.** Trace a bug across files in a coding agent or [check a contract against your policies](https://tokspur.com/docs/review/#document) and open the edits in Word. The model runs locally with no charge per token.

With [DFlash2](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2) and tokspur v1.4.0 on a 128 GB M5 Max on 29th December 2026 at zero swap, changing the final question on a 26K document returned the first text in **169 ms** with `--live-forks` and **178 ms** across 4 standard slots, reusing 25,600 cached tokens (**6 ms** on exact 26K repeats). On million-token archives, the [v0.13.0 candidate](https://tokspur.com/results/#flash-archive) answered 208 questions in **24m 24s** (down from **55m 10s** in v0.12.0) and got **14 more answers right**.

The 118.2 GB download includes all 512 routed experts and the built-in MTP drafter. The base GGUF holds the embeddings and vocabulary. The companion GPU file holds the rest of the model. The parameter count Hugging Face shows for the base GGUF covers only part of the model. You need both files and [tokspur](https://tokspur.com/).

**Using a smaller Mac?** [Qwen4 with DFlash2](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2) starts at 32 GB.

## Run Flash-Next

The Flash-Next drafter has a block size of 16. The `budget8` setting limits each verification step to 8 rows, including the starting token. You can keep the drafter you installed with v1.4.1.

[Install tokspur v1.4.2](https://tokspur.com/get-started/#prepare) on an Apple silicon Mac with macOS 26 or later. M1 to M4 Macs use Metal 3.2. For Metal 4 on M5, use macOS 27 or later.

To update, stop the server and run `tokspur update`. If you use Flash-Next with DFlash2 and are upgrading from v1.3.0 or earlier, run `tokspur --model flash-next pull --dflash2` to update the drafter. Run `tokspur verify-build`, then restart your server. [Release notes](https://tokspur.com/releases/#changes).

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2
```

Adding `--dflash2` pulls the 1.21 GB WiSE-FT DFlash2 drafter (119.4 GB total) and uses a 98,304-token draft vocabulary with `budget8` verification rows on Metal 4 in v1.4.0. To use the built-in MTP drafter instead, omit `--dflash2` and `--drafter dflash2`. Leave the server running and [send a request](https://tokspur.com/get-started/#first-request) from another Terminal window. Use `tokspur` as the model name. [Connect your editor or agent](https://tokspur.com/docs/integrations/#clients).

If you already have the files, keep the layout below and run `tokspur --model flash-next serve /path/to/model-folder`.

## Side questions

While Flash-Next summarises a supplier agreement, ask whether email counts as written notice. [See both replies](https://tokspur.com/#supplier-agreement). With [live KV forks](https://tokspur.com/docs/api/#live-forks), your app can start up to 3 more replies at the same point. Use `prompt` to share the original conversation or `latest` to include the answer so far. Each reply stays separate.

In our [v1.4.0 test on a 128 GB M5 Max](https://tokspur.com/results/#live-forks) on 29th December 2026 at zero swap, 16-row (`4×4`) live grouping returned text on all 24 shared 2K and 9K Flash-Next branches before the original reply finished, reaching **62.1 tokens/s** on shared 2K groups, **40.5 tokens/s** on shared 9K groups and **49.2 tokens/s** across 4 independent 2K chats (21.3% faster than 4 standard slots). Stop the standard server and run these commands for a 32,768-token context.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --agents 4 --context-length 32768 --live-forks
```

[Try the Python example](https://tokspur.com/guides/live-forks/#example). Live forks use text Chat Completions at temperature zero with thinking off. Leave out tools and custom stop strings. For coding agents or document review, restart the standard server.

## Model files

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

## Million-token context

For a longer window, restart the server without live forks. Keep your files in the same order and put each new question last. With DFlash2 at temperature zero, tokspur can [reuse long stretches of identical text from memory](https://tokspur.com/docs/configuration/#cache). This also works with shorter context windows.

On M5 Macs with at least 128 GB and macOS 27 or later, try the experimental million-token window. Close other memory-heavy apps first. The limit includes the prompt, tool results and reply.

```sh
tokspur --model flash-next pull --dflash2
tokspur --model flash-next serve --speed-preset --drafter dflash2 --shared-prefix-cache \
  --context-length 1048576 --native-memory-gib 116 --kv-mode share --parked-lanes-mib 1024
```

## Cached follow-ups

In tokspur v1.4.0 on 29th December 2026 on a 128 GB M5 Max at zero swap, Flash-Next reused **25,600 tokens** on changed 26K questions across 1 slot, 4 standard slots and `--live-forks`, starting changed 26K answers in **169 ms** with `--live-forks` and **178 ms** across 4 standard slots (**6 ms** on exact 26K repeats), while reaching **73.6 tokens/s** on serial changed prompts and **80.6 tokens/s** on serial repeats. Across all 416 checked requests (352 graded questions, 48 serial prompts and 16 independent 2K chats), four-slot standard serving and `--live-forks` matched on all **416/416 replies and final-logit digests** (232/352 graded) and repeated **16/16 paired runs** byte for byte.

We also asked Flash-Next to find records and apply rules in 2 synthetic archives of just over a million tokens each on the same 128 GB M5 Max with DFlash2. Each started with an empty cache.

| Build | Total time | Median cached reply | Exact answers |
| --- | ---: | ---: | ---: |
| [v0.12.0](https://github.com/san-digital/tokspur/releases/tag/v0.12.0) | 55m 10s | 931 ms | 122/208 |
| [v0.13.0 candidate, 17th December 2026](https://github.com/san-digital/tokspur/pull/42) | **24m 24s** | **435 ms** | **136/208** |

The v0.13.0 candidate took about 11 minutes to read each archive and answer the first question. The median covers the 206 short follow-ups. Flash-Next corrected 16 mistakes and missed 2 answers that v0.12.0 got right. [What we measured](https://tokspur.com/results/#flash-archive)

For smaller projects, replace the last line of the serve command with `--context-length 262144` to keep the default 96 GiB worker limit.

## Coding speed

With tokspur v0.11.0 and DFlash2 on a 128 GB M5 Max, Flash-Next reached **232.4 tokens/s** across 4 complete HTTP requests with the 32K draft vocabulary. We ran 2 Rust prompts with greedy and sampled decoding. Each request reused 2,048 prompt tokens. All 4 answers compiled and passed execution tests. With the 8K vocabulary, the rate was 233.4 tokens/s. [Rust results and settings](https://tokspur.com/results/#flash-next-rust)

## Conversion

We converted Qwen's 131 original BF16 shards into Planar Pack v3. Routed experts use Q4_K while attention, routers and the output head retain Q8_0 or higher precision. Across 32 chunks of 2,048 tokens in `llama-perplexity`, this pack scored **4.539** perplexity against 4.565 for the 4-bit UD-Q4_K_XL reference, with 90.52% top-token agreement. [Original Qwen weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/34567a4712bc9766c4449e2e98e4468bfa24d915)

## Licence

The weights use the Qwen Community License 1.0. See sections 1 and 2 for commercial attribution thresholds and separate licensing for Model as a Service and AI Work Assistant products. The tokspur runtime uses Apache 2.0. [Weight licence](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/LICENSE) | [Credits](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-Q4_K-Tokspur-GGUF/blob/main/NOTICE) | [Custom engineering](https://tokspur.com/consulting/) | [Runtime on GitHub](https://github.com/san-digital/tokspur)
