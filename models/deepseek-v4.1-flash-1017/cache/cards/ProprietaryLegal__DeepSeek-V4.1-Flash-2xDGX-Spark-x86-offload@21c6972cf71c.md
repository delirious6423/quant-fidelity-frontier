---
license: apache-2.0
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
new_version: ProprietaryLegal/DGX-2X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2
pipeline_tag: text-generation
tags:
- deepseek
- deepseek_v41
- moe
- exl3
- dgx-spark
- gb10
- rtx-3090
- rdma
- engram
- offload
- vllm
- speculative-decoding
- serving
- pli-labs
- legal-ai
---

# DGX sPLIce: DeepSeek-V4.1-Flash on 2x DGX Spark + 2x RTX 3090 drafter, x86 offload

> **Retired.** This build of October and November 2026 is no longer run and is kept as a record; for two DGX Sparks use its replacement, [DGX 2X AmPLIfy](https://github.com/ProprietaryLegal/DGX-2X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2).

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DGX sPLIce served DeepSeek-V4.1-Flash-1017 (EXL3, 2.75 bits a weight) with vLLM across two NVIDIA DGX Sparks. An ordinary x86 machine did two jobs for them: it kept the Engram tables in its memory and sent the rows over RDMA, and it ran the DSpark drafter on two RTX 3090 cards. The memory this freed on the Sparks went to the KV cache: 1,934,490 tokens.

## Where everything is

**This page holds no weights and no program code**, only this text and two example configurations.

| Piece | Where |
|---|---|
| Code, install guide, every measurement with its conditions, raw result files | [DGX sPLIce on GitHub](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload) |
| The weights it served, drafter included (198.8 GB) | [DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-LegalWeighted-DGX-Spark](https://huggingface.co/ProprietaryLegal/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-LegalWeighted-DGX-Spark) |
| The Engram tables (203 GB) | files 47 and 48 of [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) at `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| The serving image, unmodified | `ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v5` |
| The current build for two DGX Sparks | [DGX 2X AmPLIfy](https://huggingface.co/ProprietaryLegal/DGX-2X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-2xDGX-Spark-TP2) |

The [install guide](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/docs/install.md) goes step by step. It is not a one-command installer. The full build needs the third machine: about 190 GiB of its memory for the Engram tables, an RDMA link to each Spark, and one or two RTX 3090 cards. Without it the two Sparks serve alone, with a smaller KV cache.

## Speed

| Measured on 2026-10-31 | One request | Four at once, together |
|---|---:|---:|
| Structured output | 138 tok/s | **322 tok/s** |
| Code | 110.5 tok/s | **192 tok/s** |
| Prose | 66.0 tok/s | **130.1 tok/s** |
| Reading a prompt of 4K to 256K tokens | **2,606 to 2,827 tok/s** | |
| First token of a 256K prompt | 100.4 s | |

<sub>sparkDash's protocol, re-implemented in our <a href="https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/tools/sparkbench.py">sparkbench.py</a>: temperature 0, thinking off, 400 tokens a reply, median of 3 repeats (prompts of 64K and 128K: 2, of 256K: 1), both Sparks at a clock cap of 2,300 MHz, commit <code>ebc29ed8</code>.</sub>

The weights agree with DeepSeek's original on the next token in 95.9 % of the scored positions of real tool-call turns, and in 95.9 % over the whole general panel ([how it was measured](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload#quality)). [Every measurement](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/docs/measurements.md) and the [benchmarks of other people's builds](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/docs/comparison.md), with the ones it lost, are on GitHub.

## Limits

- At most four requests at a time, and 327,680 tokens a request.
- The part that kept long prompts on the Sparks' drives across a restart was measured, but its code is not published ([why](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/docs/publication.md#prefix-tier-code)). Everything else runs without it.
- If the x86 machine was down, the server went on without drafts and read the Engram rows from the Sparks' own drives: slower.

## Its parts

Each has a repository on GitHub and a page here, with its own measurements and tests.

| Part | What it did |
|---|---|
| [dsv41-remote-engram-rdma](https://huggingface.co/ProprietaryLegal/dsv41-remote-engram-rdma) | the Engram tables in the x86 machine's memory, the rows sent over RDMA |
| [ofl-rdma-transport](https://huggingface.co/ProprietaryLegal/ofl-rdma-transport) | the RDMA transport under it and under the drafter |
| [dsv41-remote-dspark-drafter-3090](https://huggingface.co/ProprietaryLegal/dsv41-remote-dspark-drafter-3090) | the drafter on one RTX 3090 |
| [dsv41-dspark-drafter-tp2-nvlink](https://huggingface.co/ProprietaryLegal/dsv41-dspark-drafter-tp2-nvlink) | the drafter across two RTX 3090 joined by NVLink |
| [dsv41-async-hostflag-handoff](https://huggingface.co/ProprietaryLegal/dsv41-async-hostflag-handoff) | the drafting rounds in a process of their own, beside the engine's work |
| [dsv41-sampled-drafting](https://huggingface.co/ProprietaryLegal/dsv41-sampled-drafting) | sampled drafts instead of greedy ones, accepted without changing the model's output distribution |
| [dsv41-kv-page-packing-1m](https://huggingface.co/ProprietaryLegal/dsv41-kv-page-packing-1m) | more KV tokens in the same memory |
| [dsv41-native-1017-drafter-sm86](https://huggingface.co/ProprietaryLegal/dsv41-native-1017-drafter-sm86) | research, never served: kernels for DeepSeek's own drafter weights on the RTX 3090 |
| [dsv41-exact-acceptance-ceiling](https://huggingface.co/ProprietaryLegal/dsv41-exact-acceptance-ceiling) | research: how many drafted tokens could be accepted at best |
| [dsv41-longctx-bench-tools](https://huggingface.co/ProprietaryLegal/dsv41-longctx-bench-tools), [dsv41-window-harness](https://huggingface.co/ProprietaryLegal/dsv41-window-harness) | the measuring tools of October |
| [dsv41-spark-offload-findings](https://huggingface.co/ProprietaryLegal/dsv41-spark-offload-findings) | what was learned |
| [dsv41-offload](https://huggingface.co/ProprietaryLegal/dsv41-offload) | the research archive; its GitHub repository has every experiment branch up to 2026-10-27 |

## Files here

| File | What it is |
|---|---|
| [config/production-D.env.example](config/production-D.env.example) | the settings of the first form in October 2026 (drafter on one card, no parallel drafting), with placeholders |
| [config/production-async.env.example](config/production-async.env.example) | what the parallel drafting rounds added to it |
| [LICENSE](LICENSE), [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt), [NOTICE](NOTICE) | the licence of this text and of the examples |

The settings it last ran with are [dsv41.env](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/dsv41.env) on GitHub. This card as it stood in October 2026, with the measurements of that first form, is [revision 7ec18e0b](https://huggingface.co/ProprietaryLegal/DeepSeek-V4.1-Flash-2xDGX-Spark-x86-offload/blob/7ec18e0bb93f1506dc86f65a990aa361300dd27e/README.md).

## Licence and credits

Our text and examples are under Apache-2.0. The model, the drafter and the Engram tables are [DeepSeek's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT). The build stands on [HeNryous's](https://github.com/HeNryous/deepseek-v41-1017-dgx-spark) weights, serving image and patches, [sudoingX's](https://github.com/sudoingX/dgx-spark-deepseek-v41) launcher and EXL3 plugin, [turboderp's](https://github.com/turboderp-org/exllamav3) ExLlamaV3, [vLLM](https://github.com/vllm-project/vllm), TensorFold and [MiaAI-Lab's](https://github.com/MiaAI-Lab/sparkDash) sparkDash. Everybody whose work is in it is named in the [credits on GitHub](https://github.com/ProprietaryLegal/DGX-sPLIce-DeepSeek-V4.1-Flash-2xDGX-Spark-2xRTX3090-drafter-x86-offload/blob/main/CREDITS.md).

<!-- pli:footer:start -->

---

## About PLI Labs

“Your proprietary work product is your proprietary intelligence.” PLI Labs is the open research arm of Proprietary Legal Intelligence. We publish legal model prunes, serving recipes for owned hardware, and open-source tools so readers can inspect our methods and test our claims before hiring us.

Founded by a practicing trial lawyer, PLI builds AI systems around a legal organization's own work product: retrieval, staged workflows, validation, and attorney review. The approach grew from systems running on live matters in a litigation practice. Our consulting work supports deployment through approved frontier APIs, private cloud, or open-weight models on hardware you own. Explore the research or contact us about your organization's work.

[Website](https://proprietarylegal.ai) · [PLI Labs](https://proprietarylegal.ai/labs.html) · [Research](https://proprietarylegal.ai/research/index.html) · [GitHub](https://github.com/ProprietaryLegal) · [Hugging Face](https://huggingface.co/ProprietaryLegal) · [Contact](https://proprietarylegal.ai/contact.html)

Proprietary Legal Intelligence LLC is a technology consultancy, not a law firm, and does not provide legal services or legal advice.

<!-- pli:footer:end -->
