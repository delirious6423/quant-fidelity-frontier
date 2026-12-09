---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
pipeline_tag: text-generation
tags:
  - fitq
  - quantized
  - qwen3_5
---

# Qwen3.8-27B-FITQ-4.00bpw

The original Qwen3.8-27B BF16 checkpoint was converted to **FITQ 1.0** at a **4.00 bits-per-weight target** using the max-quality recipe on eight RTX 5060 Ti cards. Calibration used 256 sequences of 2,048 tokens. The complete FITQ file is **15.445 GB**. [Original checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B) · [FITQ converter and format](https://github.com/Morrowmake/fitq)

## Held-out evaluation

FITQ A8 predictions were compared with the original BF16 checkpoint across **33,890 assistant-token positions** in **32 held-out conversations**.

| Metric vs. BF16 | Result |
| --- | ---: |
| Top-1 agreement | **95.47%** |
| BF16 top prediction in FITQ’s top 5 | **99.96%** |
| Mean KLD | **0.017642 nats/token** |
| Perplexity, BF16 → FITQ | 1.4370 → 1.4533 (+1.14%) |
| High-confidence flips at BF16 probability ≥ 90% | 16 of 17,147 (0.0933%) |

## Files

Load `Qwen3.8-27B-FITQ-4.00bpw.fitq` in a FITQ 1.0 runtime that supports Qwen3.8-27B. Keep the configuration and tokenizer files alongside the weights. Run this command in the download folder to check the file.

```sh
sha256sum -c Qwen3.8-27B-FITQ-4.00bpw.fitq.sha256
```

The Qwen team developed the original model. This conversion is distributed under the upstream Apache 2.0 license. [LICENSE](LICENSE)
