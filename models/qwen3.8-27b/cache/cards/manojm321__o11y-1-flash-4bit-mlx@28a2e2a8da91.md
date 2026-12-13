---
license: apache-2.0
base_model:
  - grafanalabs/o11y-1-flash
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
  - 4-bit
  - quantized
  - qwen3.8
  - qwen3_5
  - grafana
  - observability
  - loki
  - agents
  - mcp
  - vision-language
---

# O11y-1 Flash — 4-bit MLX

4-bit MLX quantization of **[grafanalabs/o11y-1-flash](https://huggingface.co/grafanalabs/o11y-1-flash)** (a 27B observability-specialized vision-language model fine-tuned from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)) for Apple Silicon Macs, including 24 GB unified memory systems.

* **Companion MTP Drafter:** [manojm321/o11y-1-flash-4bit-mlx-mtp](https://huggingface.co/manojm321/o11y-1-flash-4bit-mlx-mtp) (`246.52 MiB`)

## Quantization Details

| Property | Value |
| :--- | :--- |
| Source checkpoint | [`grafanalabs/o11y-1-flash`](https://huggingface.co/grafanalabs/o11y-1-flash) (BF16, `55.56 GB`) |
| Architecture | `Qwen3_5ForConditionalGeneration` (`qwen3_5`, hybrid Gated DeltaNet + full attention) |
| Converter | `mlx-vlm` (`0.8.4`) with `mlx[cpu]` |
| Quantization recipe | Affine `4-bit`, `--q-group-size 64` (`4.695` bits per weight) |
| Total repository size | **`14.97 GiB`** (`16,074,317,146` bytes across 3 shards + tokenizer/configs) |
| MTP tensors | Extracted into [`manojm321/o11y-1-flash-4bit-mlx-mtp`](https://huggingface.co/manojm321/o11y-1-flash-4bit-mlx-mtp) |

> **Note for 24 GB Apple Silicon Macs:** With weights at `14.97 GiB` and a hybrid linear/full-attention architecture (`4` KV heads on full-attention layers), this checkpoint fits on 24 GB Macs alongside modest context windows (e.g., 8k–16k). Depending on macOS memory pressure, you may need `sudo sysctl iogpu.wired_limit_mb=20480` to let Metal wire the full working set without spilling.

## Usage

### `mlx-vlm` (CLI)

```bash
pip install -U "mlx-vlm>=0.3.12" "transformers>=5.3.0"
python -m mlx_vlm generate \
  --model manojm321/o11y-1-flash-4bit-mlx \
  --prompt "Write a LogQL query to find error spikes per service over the last 1h."
```

### `oMLX` (OpenAI-compatible server on macOS)

Place the downloaded model directory in `~/.omlx/models/` (or download via Hugging Face CLI into `~/.omlx/models/o11y-1-flash-4bit-mlx`) and serve with a memory guard on 24 GB machines:

```bash
hf download manojm321/o11y-1-flash-4bit-mlx --local-dir ~/.omlx/models/o11y-1-flash-4bit-mlx
omlx serve --memory-guard-gb 19
```

## Notes & Limitations

* This repository only converts and quantizes the upstream BF16 weights to 4-bit MLX format; behavior and accuracy can differ slightly from the upstream BF16 checkpoint ([`grafanalabs/o11y-1-flash`](https://huggingface.co/grafanalabs/o11y-1-flash)).
* See the upstream model card for training methodology, `o11y-bench 1.1` benchmarks, Grafana MCP integration, and safety limitations.

## License & Attribution

Distributed under the **Apache 2.0 License**, matching [`grafanalabs/o11y-1-flash`](https://huggingface.co/grafanalabs/o11y-1-flash) and [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B).
