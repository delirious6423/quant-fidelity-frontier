---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - auto-round
  - compressed-tensors
  - deepseek_v41
  - mxfp4
  - mxfp8
  - moe
  - vllm
arxiv: "2309.05516"
---

# DeepSeek-V4.1-Flash-1017-MXFP4-Mixed-CT-AutoRound

## Model Details

This is a mixed-precision export of DeepSeek-V4.1-Flash-1017 created with AutoRound's model-free mode and saved in compressed-tensors format. Routed experts use MXFP4 and other quantized linear layers use MXFP8, both with dynamic activations and groups of 32. Engram embeddings retain their source FP8 format. The checkpoint is **510.52 GB**. [Base model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [Intel recipe](https://huggingface.co/intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound)

## How to Use

Text generation and tool calling were validated on **2 × NVIDIA B200** with vLLM 0.33.0, CUDA 13, TP=2, and Engram CPU offload. Engram uses about **189 GiB of pinned host memory**. Save the compatibility hook below before launching the server.

```bash
MODEL=DeepSeek-V4.1-Flash-1017-MXFP4-Mixed-CT-AutoRound

CUDA_VISIBLE_DEVICES=0,1 \
PYTHONPATH="$PWD/vllm_compat" \
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_PLUGINS="" NCCL_NVLS_ENABLE=0 \
vllm serve "./$MODEL" \
  --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 2 --language-model-only \
  --max-model-len 196608 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.94 \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
  --default-chat-template-kwargs '{"thinking":true,"enable_thinking":true}' \
  --kernel-config '{"enable_flashinfer_autotune":false}'
```

<details>
<summary>vLLM 0.33.0 compatibility hook</summary>

Save this as `vllm_compat/sitecustomize.py` in the launch directory to enable the grouped MXFP8 projection. [Intel BMM patch](https://huggingface.co/intel-ai/Qwen3.8-Flash-Next-MXFP4-BF16Attn-MXFP8MTP-PLEMXFP8-CT-AutoRound/blob/b7f252e9bae7b6039566593b887d41c623052d1f/patches/v41-ct-mxfp8-is-bmm.patch)

```python
from vllm.model_executor.kernels.linear import init_mxfp8_linear_kernel
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
    CompressedTensorsW8A8Mxfp8,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import MXFP8_BLOCK_SIZE

original_create_weights = CompressedTensorsW8A8Mxfp8.create_weights
original_process_weights = CompressedTensorsW8A8Mxfp8.process_weights_after_loading


def create_weights(self, layer, *args, **kwargs):
    original_create_weights(self, layer, *args, **kwargs)
    layer.weight_block_size = [1, MXFP8_BLOCK_SIZE]


def process_weights_after_loading(self, layer):
    batch_size = getattr(layer, "bmm_batch_size", None)
    if getattr(layer, "is_bmm", False) and batch_size:
        self.kernel = init_mxfp8_linear_kernel(
            weight_shape=tuple(layer.weight.shape),
            bmm_batch_size=batch_size,
        )
    original_process_weights(self, layer)


CompressedTensorsW8A8Mxfp8.create_weights = create_weights
CompressedTensorsW8A8Mxfp8.process_weights_after_loading = process_weights_after_loading
```

</details>

## Evaluation

| Benchmark | Original | Mixed MXFP4 |
|---|---:|---:|
| AIME26 (10 repeats) | 99.67% | 99.00% |
| GPQA Diamond (5 repeats) | 92.22% | 91.62% |
| MATH-500 | 95.40% | 95.20% |
| PIQA | 95.43% | 96.14% |
| HellaSwag | 90.74% | 90.79% |
| MMLU | 93.17% | 93.24% |
| GSM8K | 96.97% | 97.04% |
| SWE-bench Verified Mini (7 rounds) | 70.00% | 71.14% |

Text evaluations used thinking mode and up to 131,072 output tokens. The quantized AIME26 score includes 32 predictions from the initial eager run. [EvalScope](https://github.com/modelscope/evalscope)

SWE-bench scores are mean resolve rates across seven 50-instance rounds with native tool calling. Four Sphinx instances had test errors in every round and counted as unresolved for both models. [Evaluation runner](https://github.com/intel/neural-compressor/blob/3abc49108350b4c440e9c043650c26bf97bf2ad7/benchmark/agent_benchmarks/run_swe_verified.sh)

## Generate the Model

Run this from the directory containing the original checkpoint. This export used the linked [AutoRound revision](https://github.com/intel/auto-round/tree/cfd4f7338a855e8132d982e4657ef149e243e853) and [base model snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).

```bash
auto-round \
  --model_name ./DeepSeek-V4.1-Flash-1017 \
  --model_free \
  --scheme MXFP8 \
  --ignore_layers "compressor,indexer.weights_proj,indexer.wk,engram.embed,vision,aligner" \
  --layer_config "{ffn.experts:{bits:4,data_type:mx_fp}}" \
  --format llm_compressor \
  --output_dir ./DeepSeek-V4.1-Flash-1017-MXFP4-Mixed-CT-AutoRound
```

## License

MIT, inherited from the base model. [License](LICENSE)

## Cite

```bibtex
@article{cheng2023optimize,
  title = {Optimize Weight Rounding via Signed Gradient Descent for the Quantization of LLMs},
  author = {Cheng, Wenhua and Zhang, Weiwei and Shen, Haihao and Cai, Yiyang and He, Xin and Lv, Kaokao and Liu, Yi},
  journal = {arXiv preprint arXiv:2309.05516},
  year = {2023}
}
```

[AutoRound paper](https://arxiv.org/abs/2309.05516) · [AutoRound repository](https://github.com/intel/auto-round)

Signed-off-by: Chang, Wang <chang1.wang@intel.com>
