---
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
license: apache-2.0
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - gptq
  - 4-bit
  - w4a8
  - gptq-gs128
  - qwen3_5
  - amd
  - gfx906
---

# Qwen3.8-27B W4A8 GPTQ (g128)

4-bit GPTQ quantisation of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

64 layers · hidden 5120 · multimodal, vision tower retained · 6 shards · 2,399 tensors · 19.6 GB

## Quantisation

| | |
|---|---|
| Method | GPTQ (`gptqmodel`) |
| Weight bits | 4 |
| Group size | 128 |
| Symmetric | yes |
| `desc_act` | false |
| `lm_head` | not quantised |
| Scales | fp16 |
| Format | standard `gptq` |


## Precision map

400 layers are 4-bit GPTQ (`qweight` / `qzeros` / `scales` / `g_idx`). The rest of the model is BF16.

**4-bit**

| Module | Layers |
|---|---|
| `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj` | all 64 |
| `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj` | 48 linear-attention layers |
| `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | 16 attention layers |

**BF16**

| Tensors | Where |
|---|---|
| `embed_tokens`, `lm_head`, `norm` | once each |
| `input_layernorm`, `post_attention_layernorm` | every layer |
| `linear_attn.A_log`, `conv1d`, `dt_bias`, `in_proj_a`, `in_proj_b`, `norm` | in the 48 linear-attention layers |
| `self_attn.q_norm`, `k_norm` | in the 16 attention layers |
| vision tower: `patch_embed`, 27 blocks (`attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`, `norm1`, `norm2`), `merger` | all |
| MTP: `fc`, `pre_fc_norm_*`, one layer, `norm` | all |

Layers 3, 7, 11 … 63 are attention (16 total); the other 48 are linear-attention (Gated DeltaNet).

### Every layer

`lin_` = `linear_attn.`, `attn.` = `self_attn.`, `_proj` dropped.

| Layer | Attention | 4-bit | BF16 |
|---|---|---|---|
| 0 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 1 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 2 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 3 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 4 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 5 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 6 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 7 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 8 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 9 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 10 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 11 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 12 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 13 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 14 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 15 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 16 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 17 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 18 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 19 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 20 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 21 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 22 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 23 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 24 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 25 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 26 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 27 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 28 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 29 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 30 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 31 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 32 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 33 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 34 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 35 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 36 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 37 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 38 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 39 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 40 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 41 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 42 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 43 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 44 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 45 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 46 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 47 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 48 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 49 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 50 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 51 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 52 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 53 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 54 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 55 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 56 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 57 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 58 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 59 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |
| 60 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 61 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 62 | linear-attn (GDN) | lin_in_qkv,lin_in_z,lin_out,down,gate,up | input_layernorm,lin_A_log,lin_conv1d,lin_dt_bias,lin_in_a,lin_in_b,lin_norm,post_attention_layernorm |
| 63 | self-attn (GQA) | down,gate,up,attn.k,attn.o,attn.q,attn.v | input_layernorm,post_attention_layernorm,attn.k_norm,attn.q_norm |

## Usage

vLLM:

```bash
vllm serve <this-repo> --quantization gptq --max-model-len 262144 --tensor-parallel-size 4
```

Transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("<this-repo>")
model = AutoModelForCausalLM.from_pretrained("<this-repo>", device_map="auto")
```

Weights are 4-bit; activations are quantised to INT8 at runtime.

## Files

```
config.json                       model configuration
generation_config.json            generation defaults
quantize_config.json              quantisation recipe
model.safetensors.index.json      shard index
model-0000{1..6}-of-00006.safetensors
tokenizer.json / tokenizer_config.json / chat_template.jinja
processor_config.json             vision preprocessor
LICENSE
```

## Licence

Apache-2.0, following the [base model](https://huggingface.co/Qwen/Qwen3.8-27B).
