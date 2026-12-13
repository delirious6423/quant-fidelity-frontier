---
license: mit
library_name: fastflowlm
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
quantized_by: istitov
pipeline_tag: image-text-to-text
tags:
- fastflowlm
- q4nx
- npu
- amd
- ryzen-ai
- xdna2
- ornith
- qwen3.6
- moe
---
# Ornith-1.5-35B-A3B for FastFlowLM (NPU2, Q4NX)

> **Unofficial community conversion.** Not affiliated with or endorsed by ornith-ai, Qwen, AMD or
> the FastFlowLM project. It runs only on AMD XDNA 2 NPUs (Ryzen AI 300 series and later) through
> [FastFlowLM](https://github.com/ROCm/FastFlowLM). It is **not a GGUF** and does not load in Transformers, llama.cpp or Ollama.

[ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B), a 35B
mixture-of-experts model with about 3B active parameters and the Qwen3.6-35B-A3B architecture (its
tensor layout matches FastFlowLM's stock Qwen3.6-35B-A3B), converted to FastFlowLM's Q4NX format
so it runs on the NPU of a Ryzen AI laptop. It takes text and images. This repository only
re-quantises and repacks ornith-ai's weights; nothing was trained.

## Quick start

FastFlowLM 1.0.15 or later, on Linux:

```sh
hf download istitov/Ornith-1.5-35B-A3B-NPU2 --local-dir ~/models/Ornith-1.5-35B-A3B-NPU2
flm run --model-dir ~/models/Ornith-1.5-35B-A3B-NPU2 --family qwen3.6-moe --xclbin-folder Qwen3.6-35B-A3B-NPU2 --ctx-len 8192
```

Nothing is installed or registered; see [Installation](#installation) for serving it and for older
FastFlowLM versions.

| | |
|---|---|
| Runtime | FastFlowLM 1.0.14 and 1.0.15 tested, on Linux with an AMD XDNA 2 NPU |
| Download | 22.1 GB |
| Memory | about 20.6 GB (FastFlowLM's registry footprint for the stock model) |
| Context | tests ran with 8,192 tokens; longer contexts were not tested (registry default 32,768) |
| Decode | 16.5–17.6 tokens/s, Ryzen AI 9 HX 370 |
| Prefill | 2–3 s to the first token on prompts of about 30 tokens; longer prompts not measured |

## Why this model

FastFlowLM's own catalogue holds only stock models. A fine-tune runs on the NPU once it is
converted to Q4NX and registered against the matching stock kernels, which this repository does
for Ornith-1.5. ornith-ai describes Ornith-1.0 as developed on top of Qwen3.5 and Gemma 4 with continued
pretraining, mid-training and post-training, and Ornith-1.5 as extending that model's
self-improvement loop; the family is aimed at coding and agentic work. ornith-ai reports SWE-bench Verified 79 for Ornith-1.5-35B-A3B against 73.4 for Qwen3.6-35B-A3B (their figures, measured before conversion, at long
contexts and with their own sampling settings).

## Chat and capabilities

Chat uses FastFlowLM's own template for this family, copied unchanged, not the one in ornith-ai's
GGUF. The two differ in how they handle earlier turns' reasoning: ornith-ai's template keeps it in
the conversation history, FastFlowLM's leaves it out. FastFlowLM's registry marks the model as a
thinking model whose thinking can be switched off. The tests used FastFlowLM's default request settings,
under which the answers came without a reasoning block; thinking itself was not examined. The
source's MTP block was dropped, since FastFlowLM's kernels for this family do not use one. For
capabilities, benchmarks and prompting advice, see
[ornith-ai's card](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B).

## Installation

These steps are for Linux and assume FastFlowLM already runs its own models on your NPU; Windows
was not tested.

**FastFlowLM 1.0.15 or later.** FastFlowLM runs a model folder in place with `--model-dir`; nothing
is installed, registered or downloaded by FastFlowLM itself:

```sh
hf download istitov/Ornith-1.5-35B-A3B-NPU2 --local-dir ~/models/Ornith-1.5-35B-A3B-NPU2   # huggingface_hub's CLI
flm run --model-dir ~/models/Ornith-1.5-35B-A3B-NPU2 --family qwen3.6-moe --xclbin-folder Qwen3.6-35B-A3B-NPU2 --ctx-len 8192
flm serve --model-dir ~/models/Ornith-1.5-35B-A3B-NPU2 --family qwen3.6-moe --xclbin-folder Qwen3.6-35B-A3B-NPU2   # as `ornith-1.5-35b-a3b-npu2:local`
```

`--family` selects FastFlowLM's engine and `--xclbin-folder` the stock kernels this conversion was
made for; FastFlowLM warns that it cannot check that the files match them. This route was tested on
FastFlowLM 1.0.15 with this repository's files.

**Older FastFlowLM, or a registered install.** The community tool
[`flm-add`](https://pypi.org/project/flm-add/) copies FastFlowLM's packaged model list to
`~/.config/flm/model_list.json`, adds the new entry there, links the matching stock kernels for the
new model only, and downloads the files; this route was not tested end to end for this repository.
If your FastFlowLM package already sets `FLM_CONFIG_PATH` and `FLM_XCLBIN_PATH` to its packaged
files, unset both first. If `FLM_MODEL_PATH` is set, `flm-add` installs the files under it; keep it
set the same way when you run `flm`.

```sh
pipx install flm-add==0.2.0  # or: uv tool install flm-add==0.2.0
flm-add istitov/Ornith-1.5-35B-A3B-NPU2 --tag ornith1.5-moe:35b-a3b --family qwen3.6-moe
```

`--family` is needed because `flm-add` cannot tell from the name "Ornith" which kernels apply.
`--tag` sets the name you run the model by, and its size part selects the Qwen3.6-35B-A3B-NPU2 kernels.

`flm-add` then asks you to export `FLM_CONFIG_PATH="$HOME/.config/flm/model_list.json"` and
`FLM_XCLBIN_PATH="$HOME/.config/flm"`. With that setting FastFlowLM looks for **every** model's
kernels under `~/.config/flm/xclbins/`, where `flm-add` has linked only this one, so FastFlowLM's
own models fail to load (tested with stock Qwen3.5-9B on 1.0.15). Link the stock kernel folders
there as well; the packaged folder is `/opt/fastflowlm/share/flm/xclbins` on Linux packages, or
`/usr/share/flm/xclbins` or `/usr/local/share/flm/xclbins`:

```sh
for d in /opt/fastflowlm/share/flm/xclbins/*/; do ln -sfn "${d%/}" ~/.config/flm/xclbins/; done
```

Then export the two variables in this shell and in your shell profile, and run the model:

```sh
flm run ornith1.5-moe:35b-a3b --ctx-len 8192
```

Loading is slow from slow storage: from a USB drive it took 9–11 minutes, and requests sent
before loading finishes get HTTP 503. From an internal SSD, right after the files were copied there,
it took 15 seconds.

The copied model list is not updated when FastFlowLM is upgraded, and a FastFlowLM release that
changes the weight format can make a converted model stop working; it then needs a new conversion.

On Gentoo, the [`stuff` overlay](https://github.com/istitov/stuff) packages FastFlowLM and the
conversion tools. Its guide [Fine-tunes on the NPU](https://istitov.github.io/stuff/guides/npu-custom-models/)
covers converting a model yourself and registers models with `flm-custom-sync` instead of
`flm-add`, linking all kernels; use one of the two, not both.

### OpenFlowLM

[OpenFlowLM](https://github.com/Atomic-Germ/OpenFlowLM-Next) is a community fork of [FastFlowLM](https://github.com/ROCm/FastFlowLM) that adds open NPU kernels and
installs some GGUF files directly. OpenFlowLM ships kernels for Qwen3.6-35B-A3B, but neither this repository nor ornith-ai's GGUF
was tested on it.

## Testing

Tested on Linux on a Ryzen AI 9 HX 370 laptop with 55 GiB of RAM visible to Linux, with an 8,192-token context, temperature 0.6 and top-p 0.95, from a
local copy of these files registered by hand:

- FastFlowLM 1.0.14, three text prompts: the Russian summary and the shell one-liner were
  answered well; the logic question was sent while the model was still loading and got HTTP 503.
- FastFlowLM 1.0.15, the same three prompts: the logic question was answered correctly and the
  shell one-liner worked, though the answer's portability remarks contradicted each other; the
  Russian summary was fluent but misspelt one word and included one odd claim.
- FastFlowLM 1.0.15, one image of a red circle and a blue square: shapes, colours and positions were
  described correctly.

**Numerical check:** On five fixed prompts (English, Russian, code, arithmetic, and a
summary of a text of about 2,400 tokens), FastFlowLM generated up to 200 tokens greedily with its
presence and frequency penalties off, and llama.cpp then scored the same token prefixes. The GGUF this
file was converted from in October was not kept, so the reference was rebuilt from the same source
with the recipe below and a newer llama.cpp (build 12977). Over 974 positions the top-1 token agreed
93.2% of the time and the chosen token's log-probability differed by 0.14 on average, against 95.5% and
0.06 for FastFlowLM's own Qwen3.6-35B-A3B and 95.8% and 0.07 for Logics-SWE (a fine-tune of the same
base, converted with the same tools). Five prompts are not enough to rank the models on those figures
alone. The clearer difference is a few large disagreements, all in prose: at 3 positions the
log-probabilities differ by more than 5 (at most 8.0), and llama.cpp gave 4 of FastFlowLM's choices a
log-probability below −5; for the two comparison models no difference exceeds 2.05 and no choice falls
below −5. Code agrees 97.5%, against 99.5% for both comparison models; arithmetic agrees 98.5%, the same
as FastFlowLM's own model. Differences of this size appear on each of llama.cpp's backends (Vulkan,
ROCm and the CPU: 3 positions above 5 each) and in a fresh conversion of the rebuilt GGUF (93.1%, 3
positions above 5), although which prompt scores worst changes between the two files. llama.cpp's own
backends also differ from one another more on this model than on the comparison models. The cause is
not known, the check cannot tell which side is closer to the original model, and whether it affects
answer quality was not tested.

The prompt tests are smoke tests, not benchmarks; no quality benchmark was run after conversion. All tests
reported here are the publisher's own; their logs and prompts are not included.

## How it was made

Converted from [`ornith-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF), file `Ornith-1.5-35B-Q8_0.gguf`.
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and `vision_weight.q4nx` are byte-identical copies from [FastFlowLM/Qwen3.6-35B-A3B-NPU2](https://huggingface.co/FastFlowLM/Qwen3.6-35B-A3B-NPU2/tree/18adb6adc1338ba29711e58b787df609fc55cd3a) at branch `flm_q4k_high_precision` (commit `18adb6ad`), the revision FastFlowLM's registry installs; that repository is Apache-2.0 under Qwen/Qwen3.6-35B-A3B's licence. `tokenizer.json` is also byte-identical to the one in `ornith-ai/Ornith-1.5-35B-A3B`. The vision file is FastFlowLM's stock one: Ornith's own projector matched the stock Qwen projector in all 334 tensors when compared before conversion, and an image test passed (see Testing). Re-quantising can cost some accuracy compared with the source.

<details>
<summary>Conversion steps and source revision</summary>

Source revision `12393612fd4f730ff5aadc23e9b8f9648aa49ceb`, file SHA-256 `de46c4baf4b4dd85ea438bb0f757f21c38841a353506579979bba114311658c3`.

1. `llama-quantize --allow-requantize --pure --output-tensor-type q8_0 --token-embedding-type q8_0
   --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 --prune-layers 40
   --override-kv qwen35moe.nextn_predict_layers=int:0 … Q4_K_M` (llama.cpp 0.7.0-dev, build 11681):
   the projections and experts to Q4_K, the output layer and token embeddings at Q8_0,
   `ssm_alpha`/`ssm_beta` in F32. The source keeps a multi-token-prediction (MTP) block as a 41st
   layer, which FastFlowLM's Qwen3.6 does not use; the last two options drop it.
2. [ROCm/FLM_Q4NX_Converter](https://github.com/ROCm/FLM_Q4NX_Converter) at the publisher's checkout `4a533f1`: upstream commit `d1d5232`
   plus two local commits for dense Qwen3.5 and Qwen3.8-27B, neither of which touches the Qwen3.6
   MoE code (`q4nx/models/qwen35_moe.py`). It turned the Q4_K GGUF into `model.q4nx`.
   In `model.q4nx` the converter stores the token embeddings and `ssm_alpha`/`ssm_beta` as BF16, as
   FastFlowLM's own file does. The publisher's check script compared names, types and shapes with FastFlowLM's
   official `Qwen3.6-35B-A3B-NPU2` (branch `flm_q4k_high_precision`): all 733 tensors match in name,
   type and shape.

</details>

The same steps, with the list of changed and copied files, are in [`CHANGES.md`](CHANGES.md).

## Kernels

This repository contains no NPU kernels. FastFlowLM supplies them under its own
[NPU binary licence](https://github.com/ROCm/FastFlowLM/blob/main/LICENSE_BINARY.txt); its runtime is MIT-licensed
([LICENSE_RUNTIME.txt](https://github.com/ROCm/FastFlowLM/blob/main/LICENSE_RUNTIME.txt)). Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM).

## Files

[`SHA256SUMS`](https://huggingface.co/istitov/Ornith-1.5-35B-A3B-NPU2/blob/main/SHA256SUMS) lists the checksums of the runtime files.

<details>
<summary>Runtime file checksums</summary>

| File | SHA-256 |
|---|---|
| `chat_template.jinja` | `e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259` |
| `config.json` | `4df91a748864d1337245f2fdad3fb74cbb9a2c19c0c4cb31025d00f3f9f96be4` |
| `model.q4nx` | `7c8c6f3c8c114a913a64d26b3c76e0a79aab7eaad8b6aae970b3741c31ef8d45` |
| `tokenizer.json` | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer_config.json` | `d6988ae66cd623ec2c61e7523c08f9bf33c9e116194fe23ea06332f64b217805` |
| `vision_weight.q4nx` | `11845c3c112ccb481382763e7e1838cca103b100a73bbd98b7a61cc12861323e` |

</details>

## Licence

ornith-ai declares the weights MIT-licensed, in its model cards and in the GGUF metadata
(`general.license = mit`). Its cards link a `LICENSE` file that its repositories did not contain on 2026-12-09,
so the `LICENSE` here is the standard MIT text with a copyright line written by this publisher
(naming ornith-ai, without a year). Ornith-1.5 is built on Qwen, which Qwen/Qwen3.6-35B-A3B releases under
Apache-2.0 ("Copyright 2026 Alibaba Cloud"); the five support files copied from FastFlowLM's
repository are under the same licence. That licence file is included unchanged as `LICENSE-Qwen`.
No source repository carries a NOTICE file. The changes are listed in `CHANGES.md`.
