---
license: apache-2.0
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
new_version: ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4
pipeline_tag: text-generation
tags:
- deepseek
- deepseek_v41
- moe
- nvfp4
- mxfp4
- gguf
- v100
- volta
- sm70
- vllm
- speculative-decoding
- serving
---

# Volta Full NVFP4: DeepSeek-V4.1-Flash-1017 on eight V100 cards, every routed expert at NVIDIA's NVFP4 values

> **Superseded.** This build of November 2026 is kept as a record and cannot be run from this repository alone; for eight V100 cards use its replacement, [Volta 8X AmPLIfy](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4).

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1017 served by vLLM on eight V100-SXM2 32 GB cards, with every routed expert at exactly the values of NVIDIA's NVFP4 pack. All of them together are larger than the memory of the eight cards. So the most-used ones stay on the cards, and the others are read from the host's memory while the model writes; that is the main cost of this build.

**This page holds no weights.** It holds the changes to the engine, the converter, the settings, the measuring tools and the documents of the [GitHub repository](https://github.com/ProprietaryLegal/Volta-Full-NVFP4-DeepSeek-V4.1-Flash-8xV100), and one tool more. Every weight the server reads is public; [the table below](#the-files-its-server-reads-and-where-each-is-public) says where.

## Speed

| Measured on 2026-11-09, one request at a time | |
|---|---:|
| Writing, after 46 to 303,004 tokens of context | **30.2 to 33.7 tok/s** |
| Writing on three short legal-style prompts, wait for the first token included | **28.2 to 30.2 tok/s** |
| Writing on three short general prompts, wait for the first token included | **18.8 to 20.1 tok/s** |
| Reading a prompt of 30,795 to 303,004 tokens | **1,419 to 1,595 tok/s** |
| First token of a short prompt | 0.69 s |
| Longest prompt read | 498,099 tokens in 326.6 s |

<sub>Eight V100-SXM2 32 GB at 1,522 MHz, temperature 0, thinking off, public prompts, 512 tokens written in the first row and 1,024 in the next two. General text is slower because the experts on the cards were chosen for other work, so it needs the host's memory more often.</sub>

Accuracy: 83.8 % of 513 MMLU questions answered right (95 % interval 80.7 to 86.7 %; 38 questions without an answer counted as wrong; 2026-11-11, 1,475 MHz). The experts: 44,696,862,720 values compared with NVIDIA's, all equal. [Every measurement, with its conditions](docs/measurements.md).

## The files its server reads, and where each is public

| In the build | What | Where | Size |
|---|---|---|---:|
| `models/gguf/` | everything except the routed experts, in four GGUF files; the loader skips the experts in them | [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/ad1e899190574bee6c66d0112afc00a945737869) at `ad1e8991` | 138.2 GB |
| `models/engram/` | `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | the same revision | 110.6 GB |
| `models/base/` | settings, tokenizer, chat encoding | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) at `1bae0e10` | 14 MB |
| `models/dspark-v41/` | the drafter: files 44, 45 and 46, and our two small files that name them | the same revision; ours in [dspark/](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4/tree/d274dc970fc408245be5d3db51c74003583f8cbb/dspark) of the package named below | 7.9 GB |
| `packs/` | the routed experts | made by [build_packs.py](harness/benchmarks/nvfp4_8r/build_packs.py) from [nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/tree/480550d349ede47a048eb65a276c5c01a06256e2) at `480550d3` (429.0 GB) | 299.5 GB |
| `engine/private/p16-tally.npz` | how often each expert is used; it decides which ones stay on the cards | **not public.** Ours was counted on private work. Make your own: `counts`, whole numbers in the shape [phases, 40 layers, 384 experts], and `phases`, their names, one of them `teacher` | |

**All of them except the count are also in one place:** our [Volta Max uPLIft package](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4/tree/d274dc970fc408245be5d3db51c74003583f8cbb) at `d274dc97` (556 GB) has the same files byte for byte in `gguf/`, `engram/`, `base/` and `dspark/`, and the experts already converted in `experts-mxfp4/`. [tools/packs_from_experts.py](tools/packs_from_experts.py) links those into the form this engine reads, so NVIDIA's 429 GB and the conversion are not needed.

<sub>Checked on 2026-12-25: twelve of these expert records (three experts on four ranks) against what this build's converter makes from NVIDIA's files, equal byte for byte; and a folder linked this way, with six real records in it, read back with the engine's own pack reader. Not tried: a start on cards from these files.</sub>

## Running it

[RUNNING.md](RUNNING.md) gives every step. It needs:

- the engine of our earlier build, [Volta sPLIt](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/tree/volta-split-1017) (1Cat-vLLM with our patches), then the two new files and three patches in [engine/](engine);
- eight V100-SXM2 32 GB cards on two NVLink boards of four, and about 101 GB of free host memory for the experts that do not fit on them;
- your own count of how often each expert is used.

The steps were written down from our installation. Nobody has repeated them from the public files.

## Files here

| Path | What it is |
|---|---|
| [engine/](engine) | two new engine files, three patches, the settings and the launcher |
| [harness/benchmarks/nvfp4_8r/](harness/benchmarks/nvfp4_8r) | the converter, its value-for-value check, the single-card checks and the tests that need no card |
| [harness/run/](harness/run) | the measuring scripts |
| [tools/](tools) | `packs_from_experts.py` (above) and the check that keeps weights and private files out of the repository |
| [docs/measurements.md](docs/measurements.md) | every figure, with its conditions |
| [RUNNING.md](RUNNING.md), [CHANGELOG.md](CHANGELOG.md), [CREDITS.md](CREDITS.md), [NOTICE](NOTICE), [LICENSE](LICENSE) | how to run it, its history, its sources, its licence |

## Limits

- One request at a time. A follow-up reads the whole prompt again when it does not repeat the earlier conversation to within 124 tokens of its end.
- Little room is left on the cards: at the highest point 0.4 GiB on the first four and 1.1 GiB on the others.
- Not established: how close it is to the unquantized model, answer quality in use, sampling above temperature 0, and tool use over many turns.

## Licence and credits

Our code and documents are under Apache-2.0; patches against other people's code keep that code's licence. The model, its experts, the drafter and the Engram tables are [DeepSeek's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT), the NVFP4 pack is [NVIDIA's](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) (MIT), and the GGUF files are [ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (MIT). The engine stands on 1CatAI's 1Cat-vLLM ([now 1CatRT](https://github.com/1CatAI/1CatRT)) with yangzhuxinyzx's [#1277](https://github.com/1CatAI/1CatRT/pull/1277) and Peuqui's [#742](https://github.com/1CatAI/1CatRT/pull/742), on Dennis Vertzyas' [v100-skinny](https://github.com/dnv2003/v100-skinny) kernels and on [vLLM](https://github.com/vllm-project/vllm). Everybody whose work is in it is named in [CREDITS.md](CREDITS.md).
