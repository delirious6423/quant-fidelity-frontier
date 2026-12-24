---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen3_5
- ascend
- ascend-910b2
- vllm-ascend
- quantized
- safetensors
- multimodal
- w4a8
---

# Qwen3.8-27B · Ascend Mixed W4A8 + W8A8

**This revision is C-H (`main`).** Layers 8–55 use optimized W4A8. The first and last eight use W8A8. All five revisions keep the vision encoder in BF16. They run with vLLM-Ascend on one 64 GiB Ascend 910B2.

## Choose a checkpoint

The default **C-H** used **5.81 GiB less peak device memory** than our W8A8 checkpoint B. It answered **336/400** multiple-choice questions correctly, against **340/400** for B. On 160 additional text questions excluded from selection, the two scored 136 and 134. These small differences do not establish equivalent accuracy.

Compared with [neusemi MLP W4A8](https://modelscope.cn/models/neusemi/Qwen3.8-27B-MLP-W4A8-Ascend), C-H used **3.34 GiB less peak memory** and took **7.94% less time for a fixed 16-token response**. In natural short replies, it took 30.17% longer. **For short answers, choose B** if memory allows.

| Branch | Checkpoint | Files, GB | MLP layers at 4 bits | Best use |
|---|---|---:|---:|---|
| [main](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/main) | C-H | 26.40 | 48 | Default for memory-constrained inference |
| [w4a8](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w4a8) | C | 24.27 | 64 | Smallest footprint with the original scales |
| [w8a8](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w8a8) | B | 32.80 | 0 | Highest BF16 agreement and short-answer score in this family |
| [mixed-baseline](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/mixed-baseline) | D | 26.40 | 48 | Same layer choices as C-H, original scales |
| [w4a8-mse](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w4a8-mse) | C-S | 24.27 | 64 | Optimized scales in the middle 48 layers at the size of C |

## Quick start

Download a **single** revision into a fresh directory. Set `REV` to any branch in the table. Keep each revision in its own directory because the weight filenames overlap.

```bash
REV=main
hf download Twu31/Qwen3.8-27B-Ascend --revision "$REV" --local-dir "./qwen38-$REV"
cd "./qwen38-$REV"
sha256sum -c SHA256SUMS
```

Use a working Linux ARM64 environment with one visible Ascend 910B2. The tests used torch 2.10.0, torch-npu 2.10.0.post7, vLLM 0.32.0, vLLM-Ascend 0.32.0rc1 and Transformers 5.19.0. The example uses the [exact engine and sampling settings](ascend_runtime.json) from the short-answer test. The tested context limit is 1,024 tokens. Keep the image and text inputs within that budget.

```bash
python3 -B - <<'PY'
import json, os
from pathlib import Path

cfg = json.loads(Path("ascend_runtime.json").read_text())
os.environ.update(cfg["environment"])
from vllm import LLM, SamplingParams

engine = LLM(model=str(Path.cwd()), **cfg["engine"])
question = "What is the capital of Italy? Reply with the city name alone."
content = [{"type": "text", "text": question}]
request = {}
# Optional single image. Set IMAGE_PATH in the shell and use a suitable question.
if os.getenv("IMAGE_PATH"):
    from PIL import Image
    content = [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}]
    with Image.open(os.environ["IMAGE_PATH"]) as im:
        request["multi_modal_data"] = {"image": im.convert("RGB")}
request["prompt"] = engine.get_tokenizer().apply_chat_template(
    [{"role": "user", "content": content}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
outputs = engine.generate([request], sampling_params=SamplingParams(**cfg["sampling"]), use_tqdm=False)
print(outputs[0].outputs[0].text)
PY
```

The example caps generation at 32 tokens. Inspect the finish reason or raise the limit for longer answers. These are Ascend integer weights. Choose `quantization="ascend"` and use the layer descriptions shipped with the selected revision. Generic AWQ, GPTQ and bitsandbytes loaders expect different formats.

## Single-card measurements

| Checkpoint | Correct / 400 | Extra / 160 | BF16 top-1 | Peak MiB | Fixed ms | Natural ms | Short / 26 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [C-H](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/main) | 336 | 136 | 90.75% | 31,914 | 787.0 | 726.2 | 10 |
| [C](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w4a8) | 322 | — | 89.25% | 29,742 | 785.0 | 607.1 | 12 |
| [B](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w8a8) | 340 | 134 | 95.25% | 37,865 | 773.8 | 561.8 | 15 |
| [D](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/mixed-baseline) | 325 | 134 | 88.00% | 31,913 | 771.2 | 641.0 | 12 |
| [C-S](https://huggingface.co/Twu31/Qwen3.8-27B-Ascend/tree/w4a8-mse) | 323 | 132 | 88.75% | 29,742 | 782.8 | 654.5 | 13 |
| neusemi MLP W4A8 | 328 | — | 90.75% | 35,333 | 854.9 | 557.9 | 13 |
| yangjiayi1 W8A8 | 336 | — | 94.00% | 37,655 | 770.8 | 532.5 | 11 |
| Eco-Tech W8A8 | 335 | — | 93.00% | 36,001 | 751.1 | 557.7 | 12 |
| BF16 | 340 | — | 100.00% | 59,625 | 1037.2 | 672.2 | 11 |

* **Accuracy.** We scored the first unconstrained greedy token on 160 [MMLU](https://huggingface.co/datasets/cais/mmlu), 132 [C-Eval](https://huggingface.co/datasets/ceval/ceval-exam), 60 [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) and 48 synthetic image questions. Only the exact correct A–D token counts. BF16 top-1 agreement measures how often the first token matched the reference, including its errors. These are fixed subsets, not full benchmark scores.
* **Selection.** We used 48 separate development questions. We designed C-H and C-S after examining the first 400 results, and that set informed the choice of default. The additional 160 text prompts were held out of selection. The paired 95% bootstrap interval for the C-H minus B accuracy difference on those prompts was −1.88 to +5.00 percentage points. A dash means the checkpoint was not tested on that set.
* **Timing.** One 910B2, one request at a time, separate model loads, warmed full decode graphs, 2 GiB KV cache, no prefix caching, no speculative decoding or thinking. The same tokenizer, processor and prompt template were used for all rows. The two latency columns average two passes over 16 text and 10 image prompts. Fixed runs always generated 16 tokens. Natural runs stopped at EOS or 32 tokens. The final column counts strictly correct natural responses, with truncations scored as failures.
* **Natural output length.** Across 52 requests, C-H generated 708 tokens and neusemi generated 370. C-H hit the cap on six more prompts per pass. This accounts for the gap between equal-length and natural timing. The prompts are short and format-sensitive. The measurements do not establish throughput under concurrent load.
* **Memory.** We sampled whole-device HBM usage during initialization and inference, including runtime overhead. Short peaks can be missed. GB is decimal and GiB is binary. The other community controls are [yangjiayi1](https://modelscope.cn/models/yangjiayi1/Qwen3.8-27B-W8A8-Ascend910B2) and [Eco-Tech](https://modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8).

## Quantization

Each branch uses dynamic INT8 activations. Attention projections and the selected gated DeltaNet inputs use per-output-channel INT8 weights. For C-H and D, MLP layers 0–7 and 56–63 stay at 8 bits. C and C-S quantize the MLPs at both ends to 4 bits as well. The W4A8 projections use signed integer weights packed along the output dimension. Other tensors, including embeddings, the language head and vision backbone, retain upstream precision.

The original 4-bit recipe divides each row's absolute peak by seven. The optimized version searches peak and RMS multipliers, uses the full signed INT4 range and refines each scale twice against squared weight reconstruction error. The comparisons with D and C-S isolate those choices. Per-layer descriptors determine the actual precision, even when the top-level quantization label indicates W8A8.

See the [recipe](recipe.json), [evaluation aggregates](evaluation.json), [checksum list](SHA256SUMS), [license](LICENSE) and [change notice](NOTICE). This independent conversion is derived from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). Follow the upstream usage guidance and check generated answers.
