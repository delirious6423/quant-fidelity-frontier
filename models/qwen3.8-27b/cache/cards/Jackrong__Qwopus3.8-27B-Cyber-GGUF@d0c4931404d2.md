---
library_name: transformers
base_model: Qwen/Qwen3.8-27B
tags:
- gguf
- llama.cpp
- image-text-to-text
- vision
- multimodal
- text-generation-inference
- transformers
- unsloth
- conversational
- qwen
- qwopus
- code
- security
- abliterated
- q8_0
- mtp
license: apache-2.0
language:
- en
- zh
pipeline_tag: image-text-to-text
---
# 🛡️ Qwopus3.8-27B-Cyber

**Qwopus3.8-27B-Cyber** is a 27B model for cybersecurity research and vulnerability-oriented code review, released in GGUF. It is the next entry in the Qwopus 3.8 line, built on [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). I trained it in a fixed order: supervised fine-tuning and Agent training in the code domain, then weight ablation, then a light supervised pass to settle the behavior.

## 🎓 Where it was first used

I built the model for a university course, **Info Security: Attack and Defense**, and every step of that work stays inside a lab environment. My aim was a narrow one: attempt the fourteen-hour practical final, in which the Agent, under prompting, retrieves some of the target machine's data on its own.

## 🧪 On the bench

<div style="background:#10141b;color:#e8eef2;border-radius:16px;padding:28px 32px;margin:8px 0 4px;">
  <div style="color:#8fd9cc;font-size:12px;letter-spacing:.16em;">OPERATOR</div>
  <p style="margin:12px 0 0;font-size:22px;line-height:1.55;">You set the direction. It spends its attention on finishing the task.</p>
  <p style="margin:12px 0 0;color:#b7c3ce;font-size:15px;line-height:1.75;">Inside this lab, reading, review, reasoning, and the report follow your instructions. You stay in charge. The model carries the task you gave it through to the end.</p>
</div>

## ⚙️ Three marks the training left

The order is fixed. The steps themselves are left out.

| Stage | Description |
| :--- | :--- |
| Code-domain training | First, and on its own. Supervised fine-tuning and Agent training both stay in the code domain, so the model learns to carry a multi-step task through to the end. |
| Weight ablation | After that vertical pass, the weights are ablated. |
| Light alignment | A short supervised pass at the end settles the behavior. |

## 📌 Notes

After the code-domain pass and the ablation, only a light alignment remains. General conversation, everyday knowledge, and ordinary tasks may be narrower, and answers may be less steady. Use it on the work it was trained for.

I built this model for laboratory research and teaching demonstrations. Do not use it for unauthorized access or other illegal activity.

The license follows the upstream **Apache-2.0** terms. If the repository page states otherwise, the repository page is the one to follow. The listed base model is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

## 📦 Files

| File | Size | Purpose |
| :--- | :--- | :--- |
| `Qwopus3.8-27B-Cyber-Q8_0.gguf` | 29.0 GB | Q8_0 main model, bundled MTP/NextN head kept |
| `mmproj-F32.gguf` | 1.84 GB | Vision projector (`qwen3vl_merger`) exported from the same ablated checkpoint |

The projector uses the exact filename LM Studio and the Hub look for when auto-attaching multimodal support (`pipeline_tag: image-text-to-text`), so downloading the Q8_0 model brings `mmproj-F32.gguf` along in the same step.

## 🖼️ Vision

The weight ablation only touched the language-model tensors; the vision tower is unchanged from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), so image input keeps working.

llama.cpp:

```bash
llama-mtmd-cli -m Qwopus3.8-27B-Cyber-Q8_0.gguf --mmproj mmproj-F32.gguf \
  -ngl 99 --image photo.jpg -p "Describe this image."
```

LM Studio: download `Qwopus3.8-27B-Cyber-Q8_0.gguf` and `mmproj-F32.gguf` is detected and attached automatically. If a manual pairing is needed, pick `mmproj-F32.gguf` as the projector.

The projector was exported from the ablated checkpoint with:

```bash
python convert_hf_to_gguf.py <ablated-checkpoint> --mmproj --outtype f32 --outfile mmproj-F32.gguf
```

Smoke test: llama.cpp `llama-mtmd-cli` on GB10 (CUDA, full GPU offload) read the text `VISION TEST 42` from a test image.
