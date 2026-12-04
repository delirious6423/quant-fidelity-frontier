---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: waeq
pipeline_tag: text-generation
tags:
- waeq
- weights-as-equations
- quantization
- pchip
- 4bit
- 6bit
---

# Qwen3.8-27B stored as equations (waeq)

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (Qwen), a vision-language model, encoded with [waeq](https://github.com/auRose94/waeq) at two widths. Each archive holds the whole checkpoint, 27.78B parameters: the text model (26.9B: 64 layers of hidden size 5120, 48 linear-attention and 16 full-attention layers, a 248,320-entry vocabulary), the vision tower (333 tensors) and a one-layer prediction head (15 tensors). waeq runs the text model from it; the vision tower and the prediction head are stored and not run. No weight matrix is stored as numbers: every 512-weight page is a small monotone curve plus bit-packed coordinates, and each layer group also has a continuous depth trajectory.

| Archive | Size | bits/param | vs BF16 | PPL | PPL ratio | dNLL vs source | Logit cosine | Top-1 agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 checkpoint (`Qwen/Qwen3.8-27B`) | 51.77 GiB | 16 | 1x | 2.5889 | 1.000x | | | |
| `Qwen3.8-27B-waeq-pchip-4bit.waeq` | 13.78 GiB | 4.25 | 3.76x | 2.6610 | 1.028x | +0.0275 +/- 0.0122 | 0.9737 | 88.1% |
| `Qwen3.8-27B-waeq-pchip-6bit.waeq` | 20.24 GiB | 6.25 | 2.56x | 2.6179 | 1.011x | +0.0111 +/- 0.0047 | 0.9962 | 94.7% |

## Measured quality

Teacher-forced on 8 fixed passages (1,040 tokens under this tokenizer), paired per token against the bf16 source, on CPU in bf16,
nearest rounding. The passages are few: differences under two standard errors should be read as "no difference measured".
Perplexity across models is not comparable, because the tokenizers differ. Every number is in `metrics.json`.

- **4 bits costs +0.0275 +/- 0.0122 nats (2.3 standard errors), perplexity x1.028**: less than anywhere else measured with this encoder (the hybrid Qwen3.5-9B of the same family: +0.080 +/- 0.020; the dense Qwen2.5-32B: +0.066 +/- 0.015).
- **6 bits costs +0.0111 +/- 0.0047 nats (2.3 standard errors): a small loss that this set resolves**, perplexity x1.011, logit cosine 0.9962, top-1 agreement 94.7%. At 6 bits Qwen2.5-32B measured +0.005 +/- 0.004 and Qwen2.5-1.5B-Instruct +0.010 +/- 0.008.
- Paired, 6-bit against 4-bit: -0.0163 +/- 0.0118 nats.
- **It runs on two transformers versions.** Under 5.15 the archive reproduces the benchmark's per-token NLL exactly. Under 5.25.1 the source and the archive both move (single tokens up to 0.18 nats apart): the two versions compute this architecture differently, and the archive's excess over its source is the same on both.

Greedy continuation of `Explain in two concise sentences why cubic splines avoid Runge oscillations compared to high-degree polynomials:`

*4-bit:*

> Cubic splines avoid Runge oscillations because they are **piecewise low-degree polynomials** (degree 3), which inherently limit local complexity and prevent the global instability that causes high-degree polynomials to wildly oscillate near the boundaries of the interpolation interval. By enforcing **continuity of the first and second

*6-bit:*

> Cubic splines avoid Runge oscillations because they are piecewise polynomials of low degree (degree 3) rather than a single high-degree polynomial, which inherently limits the potential for wild oscillatory behavior between data points. By enforcing continuity of the first and second derivatives at the knots, splines maintain smooth

## Integrity

Each archive carries its payload's SHA-256 in its manifest; `waeq inspect FILE --verify` recomputes it.

- `Qwen3.8-27B-waeq-pchip-4bit.waeq`: payload `a08a88da1eb4931927b2835d55e6e3577c18f58da34f82995ae3ff87b771da99`, file `c093abeed12fc9642b0324c2843911a8c1637f5193dc9a77010f2ad6b6f5ef12`
- `Qwen3.8-27B-waeq-pchip-6bit.waeq`: payload `e252fbbc646b92d37ce4f8fa016e72623a269dcb4a3df5cf2d5c6458f5b99cc6`, file `58ffc6c917e713bbcf4cd11938ed9fc07639c8cbb615f35013eb3cade67e156c`

Contents common to both: 17 trajectory groups, 547 standalone tensors; `spline_quantile` page codec,
an 8-knot monotone PCHIP quantile curve per 512-weight page with a spline depth trajectory.

## Use
```bash
pip install "waeq @ git+https://github.com/auRose94/waeq.git@v0.8.0"
hf download auRose94/Qwen3.8-27B-waeq Qwen3.8-27B-waeq-pchip-6bit.waeq --local-dir .
waeq inspect Qwen3.8-27B-waeq-pchip-6bit.waeq --verify
```

Tested with transformers 5.15 and 5.25.1, both of which build the text model from this checkpoint's config.
The stored width does not change what the model needs while it runs: the text model's weights are materialized in bf16
as its layers first run, about 52 GiB with weight caching, with the payload streamed from disk. With the Python module of
its companion [WoEQ](https://github.com/auRose94/woeq) on the path and 16 load threads, on a 16-core, 32-thread CPU,
Linux, on an otherwise idle machine:

| Archive | Load | First token, load included | Generation |
|---|---:|---:|---:|
| [Qwen3.8-27B-waeq-pchip-4bit.waeq](Qwen3.8-27B-waeq-pchip-4bit.waeq) | 0.6 s | 5.6 s | 1.38 to 1.45 tokens/s |
| [Qwen3.8-27B-waeq-pchip-6bit.waeq](Qwen3.8-27B-waeq-pchip-6bit.waeq) | 0.6 s | 6.6 s | 1.39 to 1.47 tokens/s |

The experts are decoded by the load; the dense weights are synthesized when a layer first runs, which is what the first
token pays for (89 s at 4 bits before that went through the module).

```python
import torch
from waeq import EquationCausalLM

lm = EquationCausalLM.from_waeq("Qwen3.8-27B-waeq-pchip-6bit.waeq", device="cpu", dtype=torch.bfloat16, residency="disk_stream",
                                workers=16)
lm.set_weight_caching(True)
print(lm.generate("Once upon a time,", max_new_tokens=32, do_sample=False).generated_text)
lm.close()
```

The archives bundle the tokenizer and chat template (chat_template.jinja, generation_config.json, merges.txt, tokenizer.json, tokenizer_config.json, vocab.json).

To check that an archive still matches a local copy of the source checkpoint: `waeq verify /path/to/Qwen3.8-27B Qwen3.8-27B-waeq-pchip-6bit.waeq`.

## Honest limitations

- Round-to-nearest only: no GPTQ/AWQ-style error compensation and no calibration data were used.
- In bf16 on a 16-core, 32-thread CPU on an otherwise idle machine the archives generate at 1.38 to 1.47 tokens/s, where the BF16 source gives 1.42: a 27B dense model on 16 cores.
- This is not a vision-language model file. waeq has no image input; the vision tower and the prediction head are stored because the checkpoint has them and are never read: about 0.5 GiB of the 4-bit archive and 0.7 GiB of the 6-bit.
- Validation is CPU-only (the development machine's ROCm stack is unreliable); the GPU synthesis path has a unit test but no benchmark numbers yet.
- Weights are materialized per layer at run time, so this saves storage and load-time footprint, not per-token memory bandwidth or RAM.
- The evaluation set is small and fixed (1,040 tokens under this tokenizer) and it is not a task benchmark.
- The archive runs through waeq's Python runtime; it is not a file for vLLM, llama.cpp or transformers alone.

Derivative work of Qwen3.8-27B under the Apache License 2.0. The waeq code is MIT licensed.
