---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
datasets:
- christian-bick/edugraph-exercises
language:
- en
library_name: gguf
pipeline_tag: image-classification
tags:
- edugraph
- gguf
- llama-cpp
- mathematics
- education
- multi-label-classification
- vision-language
---

# EduGraph Classifier · CCSS K–12 mathematics · Q4_K_M

Classify **one image of a math question or worked solution** with [EduGraph](https://www.edugraph.io) ontology 0.40.0. The output has three lists. Areas describe the mathematics, scopes describe constraints and representations, and abilities describe what the learner is asked to do.

This is the Q4_K_M edition of the [K–12 adapter and classifier head](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B). **Download the complete repository.** The predictor uses llama.cpp to process the image and prompt, then applies the trained FP32 head to the final prompt token. Loading the two GGUF files alone in a chat client bypasses the classifier.

Applications that generate JSON with the earlier K–6 model can continue to use [revision 140480b1](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/140480b1d3893f0fb678a6f2d0f92103a60a936b). The K–12 version requires the new prediction path and vocabulary.

## Run one image

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The example builds llama.cpp for Linux with a CUDA toolkit, CMake and a C++ compiler. Use `-DGGML_CUDA=OFF` for a CPU build. Allow about 18 GB for the model download plus space for dependencies and the build. The measured H100 run used 18.12 GiB of peak GPU memory at one request at a time. Other hardware can differ.

```bash
git clone https://github.com/christian-bick/edugraph-classify.git
cd edugraph-classify
git checkout 95943f2e75b42a06c342cde154fb9d3559a4a042
uv sync --locked --python 3.12 --group training --group inference-benchmark
git clone --depth 1 --branch b11384 https://github.com/ggml-org/llama.cpp.git
test "$(git -C llama.cpp rev-parse HEAD)" = 0faee5004297c3bcfa40b7bf11750127b8c1fd7d
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --target llama-server -j 4
uv run --no-sync hf download christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF \
  --revision k12-v1 --local-dir ./edugraph-gguf
```

The following example downloads a Grade 7 exercise from the pinned dataset and verifies the image bytes. To classify your own image, set `image` to a local PNG or JPEG path instead. Keep the predictor open to classify several images without reloading the model.

```bash
uv run --no-sync python - <<'PY'
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
from edugraph_classify.multilabel_gguf import gguf_predictor

model = Path("edugraph-gguf")
example = json.loads((model / "example.json").read_bytes())
image = Path(hf_hub_download(
    "christian-bick/edugraph-exercises", example["dataset_path"],
    repo_type="dataset", revision="745936e690348c90dc1880035b1ab0cf18064bdc",
))
assert hashlib.sha256(image.read_bytes()).hexdigest() == example["sha256"]
with gguf_predictor(model, binary=Path("llama.cpp/build/bin/llama-server"),
                    log_path=Path("llama-server.log")) as predictor:
    print(json.dumps(predictor.predict(image.read_bytes()), indent=2))
PY
```

The example returned `Division`, `InverseElement` and `Multiplication` in `areas`. [example.json](./example.json) shows all 14 predicted labels alongside the reference annotations. The local predictor starts and stops its own loopback server and renders the image once at JPEG quality 75.

## Validation

The model trained on 6,002 images from [CCSS K–12 release v0.40.0-01](https://huggingface.co/datasets/christian-bick/edugraph-exercises/tree/745936e690348c90dc1880035b1ab0cf18064bdc). All three formats were scored on the same 1,362 official validation images. This split also guided model selection. No independent test set was reserved.

| Format | Exact assessed sets | Micro precision | Micro recall | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Native NF4 with adapter | 1,153 (84.65%) | 99.22% | 98.42% | 98.82% |
| BF16 GGUF | 1,145 (84.07%) | 99.22% | 98.37% | 98.79% |
| **Q4_K_M GGUF in this release** | **1,139 (83.63%)** | **99.17%** | **98.28%** | **98.72%** |

A **lens** groups optional labels. If the annotations include a member of a family, all its members are assessed. Otherwise that family is unassessed on that image. Labels outside the catalog are always assessed. The predictor returns every label scoring at least 0.5 across 1,340 outputs. It has no access to the annotations.

Every image received at least one prediction in an unassessed family. Comparing all raw predictions with the partial annotations gives zero exact sets. Extra labels may be irrelevant or incorrect. Review them before using them in an application. [Scoring rules](https://github.com/christian-bick/edugraph-classify/blob/95943f2e75b42a06c342cde154fb9d3559a4a042/docs/evaluation.md) · [Full comparison](./evaluation.json)

## Scope and limitations

The evaluation covers synthetic, English-language mathematics exercises. The K–12 designation describes the [curriculum coverage](https://coverage.edugraph.io). Only 722 distinct positive labels occurred in training and 510 in validation. No identical image bytes crossed splits. Review found three arithmetic expressions shared across splits in different question and solution views. Other semantic overlap may exist.

Performance on handwriting, classroom photographs, complete worksheets and other curricula is unknown. The model describes content and has not been evaluated for grading students or inferring mastery.

## Files and attribution

- `model-Q4_K_M.gguf` contains the merged language weights. `mmproj-BF16.gguf` supplies the vision projector. The [predictor](https://github.com/christian-bick/edugraph-classify/blob/95943f2e75b42a06c342cde154fb9d3559a4a042/src/edugraph_classify/multilabel_gguf.py) loads `source/adapter/classifier_head.safetensors` and the matching processor, label order and prompt. The source adapter is included for verification. Applying the LoRA again would change the model.
- [provenance.json](./provenance.json) and [export.json](./export.json) identify the source releases, file hashes, runtime and conversion settings. The root prompt, template and schema mirror the verified controls in `source/`.
- Distributed under [Apache License 2.0](./LICENSE). The base model is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0), copyright 2026 Alibaba Cloud. EduGraph fine-tuned and merged the language adapter, converted the weights to GGUF, quantized the language model to Q4_K_M and trained the classification head.
