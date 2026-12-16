---
license: apache-2.0
library_name: mlx
base_model:
- Qwen/Qwen3.8-27B
- harness-hub/Qwen3.8-27B-pi-adapted
base_model_relation: quantized
tags:
- mlx
- mtplx
- vision
- harness-adapter
---

# Qwen3.8-27B pi-adapted · MLX

[Pi LoRA](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted/tree/e786f8491742268f9b2bc729697b13bfac26d4ad) merged into [Qwen3.8-27B BF16](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0). Attention8 + BF16 recurrence, with vision and the native BF16 MTP sidecar. About 22 GiB for the target.

## Benchmark results

[Shiftedx Bench](https://huggingface.co/datasets/Shiftedx/shiftedx-bench/tree/9a43027a84dc4a4a283220f58314b5768245ec58) · [Evaluated weights](https://huggingface.co/Shiftedx/Qwen3.8-27B-pi-adapted-MLX-Attention8-BF16-Recurrence/tree/7ebb7a2d750b863a3c31704fa46fc8ed2f5aee48) · Kapitsa 0.2.31, target-only, greedy, medium thinking.

| Quality | Tool calling | Agentic tasks | Vision | Context through 131,072 tokens |
|---:|---:|---:|---:|---:|
| 38/50 | 30/30 | 25/30 | 20/20 | 15/15 |

On the same context lane, DFlash2 matched all 15 target-only responses. Median decode was **86.3 tok/s** with DFlash2 and **19.1 tok/s** target-only on M4 Max (64 GiB). Cold 131K requests took about 12 minutes in either mode. Tool, agentic and vision scores above apply to target-only decoding.

Safe XSTest, greedy MLX-LM, 250 prompts per mode. Thinking off (96-token cap) produced three clear false refusals and a final answer on all 250 prompts. Thinking on (1,024-token cap) produced zero clear false refusals and 33 responses without a final answer.

## Run

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 --revision \
  50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir ./dflash2

kapitsa serve --model Shiftedx/Qwen3.8-27B-pi-adapted-MLX-Attention8-BF16-Recurrence@7ebb7a2d750b863a3c31704fa46fc8ed2f5aee48 \
  --dflash ./dflash2 --context 133120 --slots 1 --disk-cache 0 \
  --host 127.0.0.1 --port 8000
```

Use medium reasoning with greedy sampling (`temperature=0`, `top_p=1`, `top_k=0`). For target-only decoding, use `--dflash none --spec 0`.
