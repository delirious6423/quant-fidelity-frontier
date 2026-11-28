---
license: cc-by-nc-4.0
language: [en, zh]
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-27B
pretty_name: Argentis
tags:
  - argentis
  - darkroom
  - film-photography
  - analog-photography
  - photographic-chemistry
  - multimodal
  - vision-language-model
  - domain-specific-ai
  - fine-tuned
---

<p align="center"><img src="assets/argentis-logo.png" width="320" alt="Argentis logo"></p>

# ARGENTIS

### The Darkroom Intelligence

**A Multimodal AI for the Art and Science of Film Photography.**

Domain-specific intelligence · Visual understanding · Darkroom diagnostics

## Overview

ARGENTIS is a multimodal model that takes images and text as input and returns text. It is built on **Qwen/Qwen3.8-27B** and fine-tuned for darkroom work: film development, processing chemistry, printing, and visual inspection of negatives, slides, and prints. Both the language behaviour and the visual capability come from this domain fine-tuning.

The name comes from the Latin *argentum* (silver), the metal at the centre of silver-halide photography and of the darkroom that turns a latent image into a negative.

The model is intended as a working reference rather than a general assistant. It uses standard photographic terminology, asks for missing process conditions before recommending changes, and answers in English or Chinese following the language of the request. A full bf16 checkpoint and a quantized GGUF build are published so that the model can run on a workstation or a local server.

## Key Capabilities

### Domain Knowledge Q&A

Covers black-and-white, colour negative (C-41), colour reversal (E-6), and motion-picture workflows. Topics include film stocks and formats, developers and dilutions, development time and temperature, agitation, push and pull processing, stop bath, fixing, washing, wetting agents, sensitometry and densitometry basics, contact printing and enlargement, toning, and negative and print storage.

When a question lacks the conditions needed for a specific answer, the model states its assumptions and asks for the missing ones: film stock, developer, dilution, temperature, agitation pattern, or scanner setup.

### Fault Diagnosis

Given an image of a negative, slide, print, or scan, the model describes what is visible and relates it to likely process causes: overall and local density, contrast, grain, colour balance and casts, uneven development, surge marks, drying marks, scratches, dust, light leaks, and similar artefacts.

The model returns a fixed JSON object:

```json
{
  "film_type": "black-and-white negative",
  "quality": "usable; mild uneven development",
  "observations": [
    "Density increases from the centre toward the frame edges.",
    "One faint linear mark crosses the upper third of the frame."
  ],
  "description": "35 mm black-and-white negative with edge-to-centre density variation and a single linear mark."
}
```

The four fields are `film_type`, `quality`, `observations`, and `description`. There is **no defect field**. The model reports observations; defect classification is performed by a separate rule engine that combines those observations with the stated process conditions. Applications that expect the model itself to name a defect class need to add that mapping layer.

### Image-Text Understanding

The model accepts one or more images together with a text instruction. Typical inputs are a phone photograph of a negative on a light table, a film scan, a print, or a sequence of frames. It can describe a region of interest, read visible markings and edge codes, and combine visual evidence with the conditions described in the prompt.

Answers can be free text or the structured object shown above; the shape of the response follows the instruction.

### Domain-Specific Intelligence

Beyond single questions, the model can produce development checklists, compare developers or films, walk through a process step by step, explain why a result came out the way it did, and return JSON for use in a downstream pipeline. It is instructed to distinguish what it can observe from what it is inferring, and to say when a question falls outside its domain.

## Repository Contents

| Path | Contents | Approximate size |
|---|---|---|
| `merged/` | Full bf16 weights: 15 safetensors shards, the safetensors index, and the tokenizer and processor files | ~51 GiB |
| `gguf/argentis-27b-Q4_K_M.gguf` | Quantized main model for llama.cpp (Q4_K_M) | ~16 GiB |
| `gguf/mmproj-argentis-27b-f16.gguf` | Vision projector in f16; required for any image input | ~870 MB |
| `assets/argentis-logo.png` | Repository logo | ~0.7 MB |

No separate adapter repository is published. The adapter weights are already merged into `merged/`.

## Quick Start

### Transformers

Install a recent transformers build with multimodal support:

```bash
pip install -U torch transformers accelerate
```

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

repo_id = "sanqi2027/Argentis-27B"

processor = AutoProcessor.from_pretrained(
    repo_id, subfolder="merged", trust_remote_code=True
)
model = AutoModelForImageTextToText.from_pretrained(
    repo_id,
    subfolder="merged",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "negative_frame_07.jpg"},
            {
                "type": "text",
                "text": (
                    "35 mm black-and-white negative, developed in ID-11 1+1 at 20 C "
                    "for 9 minutes with 30 s initial agitation. Return the standard JSON "
                    "object and explain any density or uniformity issue you can see."
                ),
            },
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,  # required, see the note below
).to(model.device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)

answer = output_ids[0][inputs["input_ids"].shape[-1]:]
print(processor.decode(answer, skip_special_tokens=True))
```

**Always pass `enable_thinking=False`.** Without it the model first writes a reasoning trace, which can consume the token budget before the answer or the JSON object is produced. With thinking enabled, a short `max_new_tokens` setting frequently returns an unfinished thought instead of a structured response. The same flag applies when prompts are built with the tokenizer's chat template directly.

The bf16 checkpoint needs roughly 52 GiB of accelerator or unified memory; `device_map="auto"` can offload, or use the GGUF build below.

### llama.cpp

Use a llama.cpp build with multimodal (`mtmd`) support. Image input needs **both** files: the quantized main model and the vision projector. Loading only the main model gives text-only behaviour. The commands below assume the two GGUF files have been downloaded into a local `gguf/` directory.

```bash
llama-server \
  -m gguf/argentis-27b-Q4_K_M.gguf \
  --mmproj gguf/mmproj-argentis-27b-f16.gguf \
  -c 16384 \
  --host 127.0.0.1 \
  --port 8080
```

For a one-shot request from the command line:

```bash
llama-mtmd-cli \
  -m gguf/argentis-27b-Q4_K_M.gguf \
  --mmproj gguf/mmproj-argentis-27b-f16.gguf \
  --image negative_frame_07.jpg \
  -p "Inspect this negative and return the standard JSON object."
```

`--mmproj` is not optional when an image is part of the request. It maps the image encoder output into the language model's embedding space; without it, the image cannot be represented and the model answers as if no image was supplied.

## Model Architecture and Training

| Item | Detail |
|---|---|
| Model type | Multimodal vision-language model; image and text input, text output |
| Base model | Qwen/Qwen3.8-27B |
| Fine-tuning | Supervised domain fine-tuning of the language and vision components, merged into the released bf16 checkpoint |
| Input modality | Image (one or more) plus text |
| Primary domain | Analog photography, film processing, and darkroom practice |
| Main tasks | Technical Q&A, visual fault diagnosis, structured description, JSON generation |
| Context length | 262,144 tokens |
| Distribution | bf16 merged weights under `merged/`; GGUF Q4_K_M plus f16 mmproj under `gguf/` |

Training focused on darkroom procedure and on the visual appearance of common film and processing outcomes. The published checkpoint is the merged result; no adapter files are distributed.

## Intended Use

- Answering technical questions about film development, processing chemistry, printing, and darkroom equipment.
- Inspecting images of negatives, slides, prints, and scans, and returning observations that a rule engine or a human operator can act on.
- Producing structured JSON descriptions for cataloguing, quality triage, or retrieval in a larger application.
- Local and offline deployment through the GGUF build on a workstation.
- Research on domain-specific vision-language models and on human-in-the-loop inspection workflows.

## Limitations

- The model is not a measuring instrument. It cannot replace a densitometer or a colour analyser, and density or colour judgements made from a photograph depend on the capture setup.
- Results depend on image quality. Lighting, white balance, flare, resolution, and the scan or camera profile can change what the model reports.
- Film, chemistry, and water vary between batches and locations. Recommendations are starting points that should be verified against manufacturer data sheets and a test strip.
- The model can state plausible but incorrect details. Verify any specific time, dilution, or temperature before use.
- The JSON output may be incomplete or fail to parse, especially with poor images or very short generation limits. Validate on the application side and retry when needed.
- The four output fields contain observations, not defect labels. Defect classification is the responsibility of the surrounding system.
- Coverage is strongest for common black-and-white and colour processes; uncommon stocks, historical processes, and specialised laboratory practice may receive less reliable answers.
- A large context window does not guarantee that quality on very long inputs matches that on short, focused prompts.

## Out of Scope

ARGENTIS is not intended for:

- Purchasing advice, price quotations, availability checks, or dealer and channel recommendations.
- Chemical safety dosage, exposure limits, disposal rules, or medical and legal advice.
- Commercial use of any kind.
- Replacing professional darkroom instruction, formal training, or local safety regulations.

## License

The fine-tuned weights, this model card, and the documentation in this repository are released under **CC BY-NC 4.0**, for non-commercial use only.

- **Commercial use is prohibited.** Commercial licensing requires separate written authorization from the publisher.
- Non-commercial use, modification, and redistribution are permitted under the terms of CC BY-NC 4.0, with attribution.
- The base model weights remain under their original **Apache 2.0** license. Nothing in this repository re-licenses the base model weights under more restrictive terms, and the base model's own license continues to apply to those weights.
- Darkroom work involves hazardous chemicals. Model output is technical reference material, not a safety procedure; follow local regulations and manufacturer data sheets.

ARGENTIS is meant to be consulted while the work is happening, precise about what it can see and clear about what it cannot.

**The Darkroom Intelligence**
