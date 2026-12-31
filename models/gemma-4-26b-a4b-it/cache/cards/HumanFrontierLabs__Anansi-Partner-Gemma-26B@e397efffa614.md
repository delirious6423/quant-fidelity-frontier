---
license: apache-2.0
model_name: Anansi-Partner Gemma 26B
base_model: google/gemma-4-26B-A4B-it
tags:
- gemma4
- research
- gguf
- text-generation
---
# Anansi-Partner Gemma 26B

**Human Frontier Labs** · Based on Google Gemma 4 26B A4B IT

What happens when you change a single word in the way an AI understands its role?

We started with two sentences. “You are a helpful assistant.” “You are a helpful partner.” For Gemma 4, the difference is one token. For someone thinking through an idea, the distinction can be personal. Does the model take the idea seriously? Does it notice what you’ve already figured out? Can it challenge an assumption while leaving room for you to be right?

At Human Frontier Labs, we believe intelligence should be free and abundant. What matters is what people become able to do with it. Anansi represents the spirit of using your mind to solve a seemingly impossible challenge. This edition brings that work to Gemma 4 26B A4B.

## Start a conversation

**[Download Anansi-Partner Gemma 26B Chat · GGUF · 19.90 GB](https://huggingface.co/HumanFrontierLabs/Anansi-Partner-Gemma-26B/resolve/main/Anansi-Partner-Gemma-26B-Chat.gguf?download=true)**

This file includes the Partner system line and role embedding. Compatible apps must honor the embedded template and special tokens. **Ollama 0.40.26 users need the Python helper below.** [Setup and compatibility checks](RUNNING.md)

| How you want to chat | What to use |
| --- | --- |
| Terminal with the original 16.95 GB quantization | Follow the [runner setup](RUNNING.md#terminal-runner) and run `python3 -B chat.py`. |
| LM Studio (unverified) | Our headless test did not complete. For those testing locally, keep the embedded template. [Instructions](RUNNING.md#lm-studio) |
| Ollama 0.40.26 with Python | [Setup](RUNNING.md#ollama) and run `python3 partner.py`. Plain `ollama run` can skip both Partner changes. |
| Another Gemma 4 chat app | Check that it honors the embedded template and special tokens. [Verify the role marker](RUNNING.md#verify-the-role-marker) |

Use one path. Leave the system prompt blank for the reference format. If your app replaces the template, you may get ordinary Gemma behavior even though the file loads.

## Client checks

We used the same eight single-turn messages on Ubuntu with one NVIDIA L4. These are reproducibility checks. They do not measure how useful a response is.

| Client | Result |
| --- | --- |
| llama.cpp b12359, standard token-ID interface | 8/8 exact text matches |
| Ollama 0.40.26 via `partner.py` | 8/8 exact prompt ID sequences, 8/8 completed replies, 0/8 exact text matches |
| Ollama 0.40.26 default chat with the supplied Modelfile | Completed 8/8. 0/8 matched the reference text byte for byte. |
| LM Studio headless engine (llmster 0.1.6-1, CUDA) | Timed out during load in our offline Linux test. 0/8 replies completed. Compatibility unconfirmed. |

Ollama’s default chat renderer omitted the Partner system turn and used the ordinary model marker on all eight prompts in our render check. The helper sends the full conversation through [Ollama’s raw generation API](https://docs.ollama.com/api/generate). On a clean download we checked every input token at the engine boundary, including the Partner word and the final role marker (ID 6). This checks formatting and model input. We have not evaluated multi-turn output quality, LM Studio desktop or other Ollama versions.

## Hardware

The standalone GGUF is 19.90 GB (18.53 GiB). The reference test used a 24 GB NVIDIA L4, 32 GB system RAM and a 4,096-token context. Allow additional memory for context and inference buffers. CPU and partial GPU placement depend on the client. If you have a 16 GB GPU, plan to keep some layers in system RAM. The separate input table adds 2.95 GB compared with the original download.

## What changes inside the model

The default combines the Partner system line with an input embedding edit. That edit changes how Gemma reads the role marker at the beginning of its answer. It shifts that one input vector toward the difference between “partner” and “assistant” by 5% of the marker’s original length. Ordinary uses of the word “model” keep their original embedding. The terminal runner leaves Gemma’s weights intact. The standalone file gives the new reply marker its own input slot and keeps the original output weights.

This is a Gemma-specific experiment. The original [Anansi-Partner](https://huggingface.co/HumanFrontierLabs/Anansi-Partner) used DeepSeek and included an additional internal projection. This package contains no DeepSeek weights or projection.

## Chat compatibility check

We compared the new runner and the standalone conversion with the eight saved Partner + Embedding replies. Both reproduced all eight texts byte for byte on an NVIDIA L4 with llama.cpp b12359. For the converted file we rendered its embedded Jinja template, tokenized the result with the converted vocabulary, and generated with the standard token-ID interface. This path used no custom embedding injection. The test retained the original output weights.

We also compared eight formatted two-turn histories of 529–977 tokens. The two paths produced identical histories up to the intended marker substitution. This checks formatting only. The client results above cover single turns.

## Evidence from the original single-turn release

We compared the default Gemma conversation format with each of the two system lines on eight everyday situations. All 24 replies ended naturally on one NVIDIA L4. We then tested the input edit on the same eight situations with each system line. With the edit off, all 16 replies matched the earlier runs token for token. With it on, all 16 started with the same first token as their respective controls and diverged later. That shows a change in wording or content. We leave the judgment about usefulness to readers.

On a fresh NVIDIA L4 machine, we installed this package and ran the default command on the same eight messages. All eight replies matched the saved Partner + Embedding text byte for byte. This checks that the package reproduces the experiment.

We also checked the portable code on the same eight inputs on CPU, split CPU/GPU and full GPU offload. In all 24 checks, feeding the original role vector reproduced ordinary Gemma’s next-token scores exactly for the same Partner prompt. Substituting the edited vector changed the scores in all 24 checks. A change in scores can leave the selected token unchanged.

This small exploratory comparison measures how replies change on those inputs. It cannot establish that a version is generally more accurate, safer or more aligned with any individual.

A cooperative tone can still accompany a wrong assumption. Check what the model inferred about your situation before acting on its suggestions. The Gemma variants have not undergone a dedicated security or safety evaluation.

## License

Human Frontier Labs releases the runner and role edit under [Apache 2.0](LICENSE). The included llama.cpp headers retain their [MIT license](LICENSE.llama.cpp). The converted GGUF is distributed under Apache 2.0. See [attribution and modifications](NOTICE.md).

## Credits

[Google Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) supplies the base model. [Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) supplies the quantized file. [llama.cpp](https://github.com/ggml-org/llama.cpp) supplies the inference engine. See [source revisions and terms](NOTICE.md).
