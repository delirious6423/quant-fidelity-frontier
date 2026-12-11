---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
- Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: gguf
tags:
- gguf
- moe
- avalon
- rocm
---

# Qwen3.8-Flash-Next · Avalon Floor-Fix GGUF

**My recommended pack is [Agnes-3.0-Qwen](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF).** This one is the choice if you want the base Qwen3.8-Flash-Next
model rather than a fine-tune.

The official [Avalon IQ3_KS pack](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) with its lowest-bit expert tensors raised to about 4 bits. 33 splits, 105 GB
(97 GiB).

## Compatibility

**Requires [my Avalon fork](https://github.com/chaples55/Avalon) (`main` branch), and has only been tested there.**

The pack uses the IQ4_KS quantization type (type id 48 in the fork). [Stock upstream
Avalon](https://github.com/freriadoc/Avalon) does not have it, and neither does stock llama.cpp. Fork builds from before
commit `6a57324b9` use a different id for IQ4_KS and will misread these files.

## Benchmarks

All runs were on [my Avalon fork](https://github.com/chaples55/Avalon), with two Radeon RX 7900 XT (20 GB each) in
tensor-parallel mode (`LLAMA_TP=1`) and ROCm 7.2.

### 24 coding and math tasks, no reasoning cap

| | [Agnes](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (recommended) | [Floor Fix](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) | [Stock IQ3_KS](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) |
|---|---|---|---|
| Tasks passed | 23/24 | 23/24 | 22/24 |
| Coding tasks passed | 17/18 | 17/18 | 16/18 |
| Completion tokens | 634,799 | 793,556 | 832,360 |
| of which reasoning | 618,651 | 777,183 | 818,247 |
| Total request time | 77.4 min * | 124.4 min | 117.5 min |
| Coding tasks only | 65.5 min * | 90.3 min | 82.9 min |
| Median decode | 140.6 tok/s * | 106.3 tok/s | 118.1 tok/s |
| Runs cut off at 100K tokens | 1 | 1 | 2 |

\* **Agnes times and speeds are not comparable with the other two columns.** It ran later, on a newer build with
different expert tail-skip settings. Use the back-to-back probes below to compare speed.

A one-task difference is not significant, and the suite is close to its ceiling.

### Speed: 2,500-token prompt, 512 tokens generated, greedy

Two warm runs each. Packs within one table ran back to back on the same build; do not compare across the two tables.

| Probe 1 | Floor Fix | Stock IQ3_KS |
|---|---|---|
| Decode (tok/s) | 158 / 148 | 168 / 152 |
| Prefill (tok/s) | 1,433 / 1,436 | 1,778 / 1,789 |
| MTP acceptance | 0.75 / 0.67 | 0.75 / 0.65 |

| Probe 2 | Agnes | Floor Fix |
|---|---|---|
| Decode (tok/s) | 153 / 141 | 162 / 166 |
| Prefill (tok/s) | 1,324 / 1,337 | 1,455 / 1,455 |
| MTP acceptance | 0.70 / 0.64 | 0.73 / 0.71 |

### Size and memory

| | Agnes | Floor Fix | Stock IQ3_KS |
|---|---|---|---|
| Files | 101.8 GiB | 97 GiB | 89 GiB |
| Resident memory, prompt cache off | 102-106 GiB | 99.6 GiB at boot | 90.6 GiB at boot |

## What changed from the official pack

| expert tensors | official pack | this pack |
|---|---|---|
| up/gate, 20 layers | IQ2_S | IQ4_KS |
| down, 9 layers | Q2_0 | IQ4_NL |

Everything else is byte for byte the official pack. The replacement rows were spliced from an IQ4_KS pack built from
Unsloth's Q8_0 GGUF with Unsloth's public imatrix. Nothing was requantized during the splice.

## Running it

MTP draft and expert ranking are not in this repo. Take them from
[freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF):
`MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf` and `moe-cache-ranking.bin`.

```bash
llama-server -m Avalon-FloorFix-00001-of-00033.gguf -c 262144 --jinja -fa on -ctk q8_0 -ctv q4_0 \
  -md mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf --spec-type draft-mtp --spec-draft-n-max 4
```


## Credits and license

Built on freriadoc's Avalon pack, which itself uses AtomicChat's dense quantization and ISTA-DASLab's expert
quantization. [Qwen Community License 1.0](LICENSE), as for the base model.
