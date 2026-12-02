---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- bartowski/Qwen3.8-27B-GGUF
tags:
- gguf
- qwen
- recurrent-depth
- loopedqwen
- quantized
- text-generation
pipeline_tag: text-generation
---

# Looped Qwen3.8-27B — Q2_K GGUF (T=2)

**Recurrent depth on a 2-bit quantized Qwen model, with shared weights instead of duplicated layers.** This is a ready-to-run GGUF conversion of Qwen3.8-27B and the original LoopedQwen v3.1 adapter.

The model executes 80 logical layers while retaining one copy of the 64-layer quantized trunk. Each recurrent pass has independent attention and Gated DeltaNet state.

**Important:** This model requires the [GGUF LoopAdapter runtime](https://github.com/bettercallcaleb/gguf-loopadapter). Stock llama.cpp, Ollama and LM Studio are not supported. Download both GGUF files. No conversion or PyTorch installation is needed.

## Quick start

Linux, NVIDIA CUDA toolkit, CMake, C++ compiler, Git and Python are required. Tested on RTX 4090. Run these commands from a terminal:

```bash
git clone https://github.com/bettercallcaleb/gguf-loopadapter.git
cd gguf-loopadapter
git checkout e15f743324b686b095c94a3cc06467dd2ec95438
CUDA_ARCH=89 ./scripts/build.sh
python3 -m venv .venv
source .venv/bin/activate
pip install huggingface_hub
hf download ramgpt/Looped-Qwen3.8-27B-Q2_K-GGUF loop-t2.gguf loop-t2-lora.gguf SHA256SUMS --local-dir out
(cd out && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES=0 CONTEXT=4096 BUDGET=2048 ./scripts/serve.sh
```

Set CUDA_ARCH for your GPU (89 = RTX 4090). The server listens on localhost:8080. In a second terminal:

```bash
python3 scripts/check.py --budget 2048
```

Expected result: `"answer": "if09"`, `"correct": true`.

To use the OpenAI-compatible chat endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain why longest-prefix matching matters."}],"temperature":0,"max_tokens":1024}'
```

For a large reasoning budget, restart with `CONTEXT=69632 BUDGET=65536 ./scripts/serve.sh`. About 15.7 GiB GPU memory was allocated at server startup in the original 68K-context test. The 4K-context configuration used about 10.6 GiB.

## Results

Single RTX 4090, 4,096 context, 2,048-token thinking budget, fixed eight-question regression panel:

| Core passes | Correct | Recovered misses | Retained hits | Median decode tok/s |
|---|---:|---:|---:|---:|
| Original Q2_K | 4/8 | 0/4 | 4/4 | 68.74 |
| **Looped T=2 (this release)** | **7/8** | **3/4** | **4/4** | **51.94** |
| Looped T=3 | 6/8 | 2/4 | 4/4 | 42.89 |
| Looped T=4 | 6/8 | 2/4 | 4/4 | 36.26 |

The panel deliberately includes four historical Q2 failures and four matched successes. These results are not representative accuracy estimates.

The converter preserved all 851 retained base tensors byte-for-byte. Across T=2/3/4, 192 CUDA mixer outputs were compared against the original PyTorch implementation, with maximum relative RMS error of 4.2e-8. Shared core tensors saved about 2 GiB of model-weight memory compared with the duplicated-core T=2 implementation.

See the [source code and complete validation instructions](https://github.com/bettercallcaleb/gguf-loopadapter/blob/e15f743324b686b095c94a3cc06467dd2ec95438/docs/validation.md) and the included regression results.

## Files

| File | Purpose |
|---|---|
| loop-t2.gguf | Q2_K-based recurrent model with workspace and mixer tensors |
| loop-t2-lora.gguf | Converted per-pass and coda LoRA weights |
| SHA256SUMS | Integrity checks for both model files |
| regression-results.json | All 32 paired inference results |

This release uses the validated T=2 configuration only. T=3/4 can be generated with the GitHub converter. MTP and LoopCD are not implemented. CPU and multi-GPU have not been validated. Full end-to-end numerical parity with the original LoopedQwen runtime has not been established.

## Credits

- [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B): original model (Apache-2.0).
- [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF): original Q2_K quantization.
- [Jason Titus / LoopedQwen](https://github.com/jasontitus/loopedqwen) and [v3.1 adapter checkpoint](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B): recurrent architecture and adapter (MIT).
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp): inference engine.
- [GGUF LoopAdapter](https://github.com/bettercallcaleb/gguf-loopadapter): GGUF integration, shared-weight runtime and validation.

The base model remains Apache-2.0; the adapter is MIT. See LICENSE, LICENSE-LoopedQwen and NOTICE. This is an independent integration.
