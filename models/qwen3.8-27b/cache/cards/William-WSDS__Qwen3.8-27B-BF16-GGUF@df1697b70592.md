---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE
base_model: Qwen/Qwen3.8-27B
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- embraos
---

# Qwen3.8-27B at BF16, GGUF for embraOS

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) converted to GGUF with llama.cpp 1.1.1, at BF16, the format Qwen stores its weights in. Nothing else was done to the model: no quantisation, no fine-tuning, no change to its chat template. The same model quantised to Q4_K_M, a third of the size, is [William-WSDS/Qwen3.8-27B-GGUF](https://huggingface.co/William-WSDS/Qwen3.8-27B-GGUF).

These are the two files [embraOS](https://github.com/Ward-Software-Defined-Systems/embraOS) downloads when this model is installed as a native model (experimental): a model that runs on the machine itself, served by the llama.cpp that is built into the OS image. The OS pins each file by the sha256 below. They are ordinary GGUF files, and llama.cpp 1.1.1 runs them.

| File | What it is | Bytes | sha256 |
|---|---|---|---|
| `Qwen3.8-27B-BF16.gguf` | The model, BF16 | 54,657,728,736 | `53df6ecbb89eea283506942b462c71a432f8c449bb88ddc5d321b7115bd94121` |
| `mmproj-Qwen3.8-27B-BF16.gguf` | What the model reads images through (its projector), BF16 | 931,145,952 | `e43a597863a21bfa48b0fbd4553a771ae4117e25bb172e66f1dbc3fc6d037131` |

## Where they come from

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, licensed Apache-2.0. Every weight file of that revision was downloaded whole and its sha256 checked against the hub's before the conversion.

## How they were made

With llama.cpp at its tag `v1.1.1`, from the directory that holds the revision above:

```
python3 convert_hf_to_gguf.py Qwen3.8-27B --outtype bf16 --outfile Qwen3.8-27B-BF16.gguf
python3 convert_hf_to_gguf.py Qwen3.8-27B --mmproj --outtype bf16 --outfile mmproj-Qwen3.8-27B-BF16.gguf
```

The converter of llama.cpp 1.0.0 writes both files byte for byte the same. The Q4_K_M file of [William-WSDS/Qwen3.8-27B-GGUF](https://huggingface.co/William-WSDS/Qwen3.8-27B-GGUF) was quantised from this model file.

## What is in them

- `Qwen3.8-27B-BF16.gguf`: 770 tensors, 410 BF16 (52,105 MiB), 360 F32 (10 MiB). A context window of 262,144 tokens, as the model was trained for.
- **The block for predicting several tokens at once** (`qwen35.nextn_predict_layers = 1`, 810 MiB of the file) is in the file, as the converter writes it by default. llama.cpp 1.1.1 does not use it as embraOS starts the server, and says so when it loads the model ("model has unused tensor").
- `mmproj-Qwen3.8-27B-BF16.gguf`: 334 tensors, 110 BF16 (870 MiB), 224 F32 (18 MiB), projector type `qwen3vl_merger`. llama.cpp 1.1.1 reads images through it.
- **Where BF16 runs.** llama.cpp 1.1.1 multiplies BF16 weights in vector code on an x86 processor from AVX on, and on a GPU through CUDA and Vulkan. An Arm processor, and an x86 processor without AVX, multiply them one value at a time. On an eight-core x86 processor with AVX2 the model read a prompt at 6.3 tokens a second and wrote 0.51; with llama.cpp's backend for a processor without AVX it read 0.49 and wrote 0.45. Its writing is bound by the 48 GiB of weights it reads for every token, so a GPU that holds the model is where it is fast.
- **The projector is BF16 as well**, as Qwen stores it. The Q4_K_M repository's projector is F16, which llama.cpp has vector code for on Arm too; this model needs a GPU or an x86 processor with AVX in any case. On the same processor the projector encoded an image of 1,024 tokens in 19 seconds with AVX2 and in 155 without AVX, and the model then read those 1,024 tokens in 165 seconds and in 35 minutes.

## Use with llama.cpp

```
llama-server -m Qwen3.8-27B-BF16.gguf --mmproj mmproj-Qwen3.8-27B-BF16.gguf --image-min-tokens 1024 --image-max-tokens 1024
```

The server itself asks for at least 1,024 tokens an image for these models; embraOS holds an image to exactly that. Sampling and the thinking switch are as [Qwen's model card](https://huggingface.co/Qwen/Qwen3.8-27B) gives them.

## Licence and terms

**Apache-2.0**, as the original. `LICENSE` is Qwen's file, unchanged.

**These are modified files, and not the maker's.** What was changed is the format of the files: the weights were converted to GGUF and kept at BF16, as Qwen stores them. Conversion can change how a model behaves and can reduce its accuracy. The Qwen team has not tested, approved or endorsed these files. Ward Software Defined Systems LLC, which made them, is not affiliated with the Qwen team and claims no ownership of the model. "Qwen" is a name that belongs to its owner.

In embraOS these files are a native model under Section 5 and Schedule A of the [embraOS license](https://github.com/Ward-Software-Defined-Systems/embraOS/blob/main/LICENSE).
