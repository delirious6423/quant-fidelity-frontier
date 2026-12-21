---
license: apache-2.0
license_link: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/main/LICENSE
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- embraos
---

# Ternary Bonsai 2.5 27B, GGUF for embraOS

Two files of [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), Prism ML's ternary build of Qwen3.8 27B, copied byte for byte. Nothing was converted, quantised or changed.

These are the two files [embraOS](https://github.com/Ward-Software-Defined-Systems/embraOS) downloads when this model is installed as a native model (experimental): a model that runs on the machine itself, served by the llama.cpp that is built into the OS image. The OS pins each file by the sha256 below.

| File | What it is | Bytes | sha256 |
|---|---|---|---|
| `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf` | The model, its weights ternary in llama.cpp's Q2_0, with its block for drafting | 7,912,178,944 | `b0f83de8481c3200c529aef5fb495dbfedf2a4a3f017f7a3ea0a69c67be1d306` |
| `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` | What the model reads images through (its projector), Q8_0 | 629,246,976 | `6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903` |

## Where they come from

[prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) at revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, licensed Apache-2.0. Every file of that revision was downloaded whole and its sha256 checked against the hub's; the two files here are two of them. The model is built from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), licensed Apache-2.0.

## What is in them

- `Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf`: 866 tensors, 402 Q2_0 (7,207 MiB), 8 Q4_0 (228 MiB), 456 F32 (100 MiB). The architecture is Qwen3.8 27B's (`qwen35`: 64 blocks, one in four with attention over the whole prompt and the others with linear attention), with a context window of 262,144 tokens.
- **The weights.** Each weight of the language model is −1, 0 or +1, with one scale for each group of 128, stored in a rotated basis. The file declares the rotation (`prism.hadamard.*`), and llama.cpp applies the matching transform to the activations. A llama.cpp without that runtime loads the file without a warning and writes garbage: Prism ML names its release b11556 as the first with it, and llama.cpp 1.1.1, which embraOS builds, has it.
- **The block for drafting** (`qwen35.nextn_predict_layers = 1`: block 64, its eight weight matrices Q4_0) is Prism ML's multi-token prediction head; NOTICE.txt says where it comes from. embraOS uses it only on a machine whose boot asks for drafts.
- `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf`: 334 tensors, 83 Q8_0 (326 MiB), 27 F16 (255 MiB), 224 F32 (18 MiB), projector type `qwen3vl_merger`. Prism ML publishes the projector as Q8_0 and as BF16. embraOS takes Q8_0, for which llama.cpp has vector code on Arm and on x86 alike; it has it for BF16 on x86 alone.

## Use with llama.cpp

```
llama-server -m Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf --mmproj Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --image-min-tokens 1024 --image-max-tokens 1024
```

The server itself asks for at least 1,024 tokens an image for Qwen's vision models; embraOS holds an image to exactly that. The model thinks before it answers unless told otherwise. `reasoning_effort` in a request sets how much: `low`, `medium` or `xhigh`, and `xhigh` when none is given; Prism ML's card says `low` runs close to `xhigh`. `chat_template_kwargs: {"enable_thinking": false}` has it answer without thinking, whatever the level. Another word is answered with an error: one the server knows (`high`, `max`, `minimal`) with HTTP 400, any other by the chat template with HTTP 500. Sampling is as [Prism ML's model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) gives it for each of the two states.

## Licence and terms

**Apache-2.0**, as the original. `LICENSE` and `NOTICE.txt` are Prism ML's files, unchanged, and the attribution notices in NOTICE.txt go with these files. Prism ML asks for attribution where the model is deployed or redistributed: Created using Bonsai by Prism ML.

**These are Prism ML's files, copied; this repository is not Prism ML's.** Ward Software Defined Systems LLC copied them from Prism ML's repository at the revision above, so that embraOS can pin them here. Prism ML has not tested, approved or endorsed this copy. Ward Software Defined Systems LLC is not affiliated with Prism ML or with the Qwen team and claims no ownership of the model. "Bonsai" and "Prism ML" are names that belong to their owner, and "Qwen" to its owner.

In embraOS these files are a native model under Section 5 and Schedule A of the [embraOS license](https://github.com/Ward-Software-Defined-Systems/embraOS/blob/main/LICENSE).
