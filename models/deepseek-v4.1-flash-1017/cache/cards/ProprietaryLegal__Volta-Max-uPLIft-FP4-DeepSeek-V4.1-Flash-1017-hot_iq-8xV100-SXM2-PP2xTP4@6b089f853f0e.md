---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
new_version: ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4
pipeline_tag: text-generation
tags:
- deepseek
- deepseek_v41
- moe
- mxfp4
- nvfp4
- gguf
- mixed-precision
- v100
- volta
- sm70
- vllm
- speculative-decoding
- serving
---

# Volta Max uPLIft: DeepSeek-V4.1-Flash-1017 on eight V100 cards, the most-used experts at NVIDIA's NVFP4 values

![Volta Max uPLIft, a build for an October model, superseded by V-8](https://raw.githubusercontent.com/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-NVFP4-8xV100-SXM2-PP2xTP4/7ccbffd782da9239582e56ce165b01593d6fe71e/docs/img/banner.png)

> **Superseded.** This build of November 2026 is kept as a record. It needs the separate GitHub engine; for eight V100 cards use its replacement, [V100 Megaspeed Honeypot V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4).

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1017 served by vLLM on eight V100-SXM2 32 GB cards, with every routed expert in card memory. The most-used experts, as many as fit, have exactly the values of NVIDIA's NVFP4 pack. The other experts run from smaller IQ2-class records. In four first-release tests on text used to choose the experts, the NVFP4 group handled 79 to 85 % of the expert work during generation.

This repository holds the 556 GB model package. ISTA-DASLab removed the original revision on December 27, 2026. The four original GGUF shards and Engram file are preserved here. Use this copy with the November engine. The [November engine changes](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e) are on GitHub.

The default two-slot profile used multi-request code outside the [archived Volta sPLIt branch](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017). The patches in the GitHub repository assume that code. The published files alone cannot reproduce the November server.

The [November 13 measurement tables](https://huggingface.co/ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4/blob/6f00e027406bd104cdafc58593b8de076b1b2bda/README.md) describe the archived installation.

## How close it is to NVIDIA's pack

| Measured on 2026-11-11, against NVIDIA's NVFP4 pack served on the same cards | |
|---|---:|
| Same next token, 4,818 tokens compared over 320 public texts | 95.1 % (94.4 to 95.7 %) |
| First token the same | 320 of 320 texts |
| All 32 written tokens the same | 25.6 % of the texts (20.9 to 30.0 %) |
| 513 MMLU questions answered right | 83.6 % (80.5 to 86.5 %); the pack 83.8 % (80.7 to 86.7 %) |
| Answers that differ from the pack's | 1.6 % (0.6 to 2.7 %) |

These figures belong to the first release: one request slot, prompts read at full NVFP4 precision (`native-slots1` is the nearest profile now). **For the default profile (two slots, fast prompt reading) closeness was not measured.** The brackets are 95 % intervals. The rules were fixed before the test; [the test, its rules and its records](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/tree/7ccbffd782da9239582e56ce165b01593d6fe71e/quality/closeness-test) are public.

## Files

| Path | Size | What it is |
|---|---:|---|
| `experts-mxfp4/` | 299.5 GB | all 15,360 routed experts at NVIDIA's NVFP4 values, written as MXFP4 (44,696,862,720 values compared, all equal), one file for each layer and card of a board |
| `gguf/` | 138.2 GB | the rest of the model and the smaller expert records: ISTA-DASLab's GSQ-RCO GGUF at `ad1e8991`, unchanged |
| `engram/` | 110.6 GB | the Engram tables in IQ4_NL, from the same source, unchanged |
| `dspark/` | 7.9 GB | DeepSeek's drafter: files 44 to 46 at `1bae0e10`, unchanged, and our two small files that name them |
| `base/` | 14 MB | DeepSeek's settings, tokenizer, chat encoding, licence and original 48-shard index at `1bae0e10`, unchanged |
| `serve/`, `tier_maps/` | | for each profile (`slots2`, the default; `slots1`, `slots3`, `native-slots1`) its settings and its list of the experts at NVFP4 values |
| `tier_map.json` | | the first release's list; the engine of later releases refuses it |
| `charts/` | | the charts of the earlier cards |
| `manifest.json`, `SHA256SUMS` | | sizes and SHA-256 hashes for 213 files, excluding these two lists and `.gitattributes` |

Every expert is in `experts-mxfp4/`, also those that run from the smaller records: the profile `native-slots1` reads prompts with them. The GGUF and Engram files have the layout from before ISTA-DASLab's change of 2026-10-27. Use the 1Cat-vLLM engine below for these files.

## Download the archived files

1. `hf download ProprietaryLegal/Volta-Max-uPLIft-FP4-DeepSeek-V4.1-Flash-1017-hot_iq-8xV100-SXM2-PP2xTP4 --local-dir /path/to/package`
2. `cd /path/to/package && sha256sum -c SHA256SUMS`
3. The original installation is described in [RUNNING.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/RUNNING.md) in the GitHub repository. It also gives the lines the server's log must show.

It needs eight V100-SXM2 32 GB cards on two NVLink boards of four, and the engine of our earlier build with this build's changes, built from source. The profile `native-slots1` also needs 180.8 GB of host memory for the experts. The first release of the package started on our eight cards on 2026-11-11 and gave the measured build's output token for token on 17 check prompts.

## How the experts were chosen

The smaller record of every expert goes on the cards first. We then used the four kinds of text from the first release to rank experts by use per byte. Each expert in turn gets its NVFP4 values until the next one no longer fits. The public maps list the selected experts without counts, scores or rankings.

## Limits

- It fits only this layout: two pipeline stages of four cards with 32 GB each. The engine refuses any other split.
- Not established: how close the default profile is to NVIDIA's pack, how close any profile is to the unquantized model, and answer quality in use.
- The last request of a tool loop with 216K tokens of context ran to the 32,000-token limit without an answer in 5 of 8 runs. Twelve separate long chats all ended normally.
- A short request could slow down while the server read a long prompt.
- Text unlike the four kinds may use the smaller records more often. On synthetic inputs such a record is far from the full one (relative error 0.60 to 0.69 in three layers).

## Licence and credits

MIT. The model, its experts, the drafter and the Engram design are [DeepSeek's](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT), the NVFP4 pack is [NVIDIA's](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4) (MIT), the GGUF and Engram files are [ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (MIT), and the file formats are [ggml's](https://github.com/ggml-org/ggml). The files PLI Labs wrote are MIT too. See [LICENSE](LICENSE), [LICENSES/](LICENSES) and [NOTICE](NOTICE). The engine stands on 1CatAI's 1Cat-vLLM ([now 1CatRT](https://github.com/1CatAI/1CatRT)), Dennis Vertzyas' [v100-skinny](https://github.com/dnv2003/v100-skinny) kernels and [vLLM](https://github.com/vllm-project/vllm); everybody whose work is in it is named in the repository's [CREDITS.md](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4/blob/7ccbffd782da9239582e56ce165b01593d6fe71e/CREDITS.md).
