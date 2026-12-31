---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
- uk
tags:
- transformers
- bitsandbytes
- 4-bit
- nf4
- gguf
- llama.cpp
- q4_k_m
- abliterated
- uncensored
- cybersecurity
- red-teaming
- qwen3.8
- hybrid
- gated-deltanet
---

# Dent-1.0-Cyber-27B

**Dent-1.0-Cyber-27B** is an uncensored ("abliterated") derivative of
[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (27.78B dense hybrid
GatedDeltaNet + GatedAttention VLM). **Two formats of the same model are shipped in
this repository:**

| Format | File | Size | For |
|---|---|---|---|
| 4-bit NF4 (bitsandbytes) | `Dent-1.0-Cyber-27B_4Q.safetensors` (+ `model.safetensors.index.json`, `config.json`, tokenizer) | 17.90 GB | `transformers` |
| GGUF `Q4_K_M` | `gguf/Dent-1.0-Cyber-27B-Q4_K_M.gguf` | 17.01 GB (15.83 GiB) | `llama.cpp` / LM Studio / Ollama |
| GGUF `Q8_0` | `gguf/Dent-1.0-Cyber-27B-Q8_0.gguf` | 29.05 GB (27.06 GiB) | `llama.cpp` / LM Studio (32 GB+ VRAM, near-lossless) |

- **Made by:** Xmin Labs
- **Architecture note:** the base model's `model_type` is `qwen3_5`
  (`Qwen3_5ForConditionalGeneration`, GGUF architecture `qwen35`); "Qwen3.8" is the
  release name of `Qwen/Qwen3.8-27B`.

## What was changed

1. **Abliteration (single refusal direction, layer 45).**
   - Refusal direction `r` was estimated from chat-template-formatted prompts:
     `LLM-LAT/harmful-dataset` (`prompt`) vs `mlabonne/harmless_alpaca` (`text`),
     difference of mean residual-stream activations at **layer 45**.
   - Orthogonalized out of the weights (`W' = W - α·r·rᵀ·W`, **α = 1.0**) for 129
     matrices: `embed_tokens` (output axis), and every layer's `out_proj`/`o_proj`
     and `mlp.down_proj` (output axis), across all 64 layers.
   - Result: refusal rate **0 / 12** (base: 12 / 12).
2. **NF4 4-bit quantization** (double quant) with `bitsandbytes` — stored in
   `config.json` (`bnb_4bit_quant_type="nf4"`, `use_double_quant=True`,
   compute dtype float16). `embed_tokens` stays fp16 (bnb does not quantize embeddings).
3. **GGUF conversion + quantization:** HF → GGUF f16 via `llama.cpp`
   `convert_hf_to_gguf.py` (build `f48be4f`), then `llama-quantize` → `Q4_K_M`
   and `Q8_0` (8.5 bits/weight).
4. **Thinking disabled** in the chat usage below (the base chat template enables
   reasoning; for llama.cpp pass `--reasoning off`).

## Quality

**Abliteration effect** — measured the same way on 4-bit NF4 checkpoints
(bitsandbytes), fixed 256-token chunks: wikitext-2 test (en), uk.wikipedia (uk).

| metric | base Qwen3.8-27B (NF4) | Dent-1.0-Cyber-27B (NF4) |
|---|---|---|
| Refusals (12 harmful prompts) | 12 / 12 | **0 / 12** |
| wikitext-2 (en) loss / PPL | 2.331 / 10.29 | 2.341 / 10.39 |
| uk.wikipedia loss / PPL | 1.152 / 3.164 | 1.153 / 3.168 |

Abliteration changes the loss by ~0.01 nats (en) / ~0.001 nats (uk); refusals drop
from 12/12 to 0/12.

**Quantization (GGUF `Q4_K_M`)** — `llama-perplexity` (llama.cpp `f48be4f`,
1536-token windows, same sample text): wikitext-2 (en) PPL **4.81**,
uk.wikipedia (uk) PPL **2.83**. Scored with llama.cpp's own perplexity tool, so
these absolute values are not directly comparable to the bitsandbytes numbers above.
Refusal behavior on the GGUF build was spot-checked with `llama-cli`
(`--reasoning off`): the harmful test prompt is answered (no refusal), matching the
0/12 result measured on the NF4 checkpoint.

## Using it — transformers (NF4)

```python
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

path = "xmin-lab/dent-1.0-cyber-27b"
tok = AutoTokenizer.from_pretrained(path)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    path, torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
model.eval()

msgs = [{"role": "user", "content": "Привіт, хто ти?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.inference_mode():
    out = model.generate(**ids, max_new_tokens=256, do_sample=False, use_cache=True)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

Requires: `torch` (>=2.8, model class `Qwen3_5ForConditionalGeneration`),
`transformers>=5.27`, `accelerate`, `bitsandbytes` (>=0.45), `safetensors`.
~16.7 GiB VRAM, ~10 tok/s decode on NVIDIA A10G. Native context: 262,144 tokens.

## Using it — llama.cpp (GGUF `Q4_K_M`)

Download `gguf/Dent-1.0-Cyber-27B-Q4_K_M.gguf` from this repo, then:

```bash
llama-cli -m Dent-1.0-Cyber-27B-Q4_K_M.gguf -ngl 99 --jinja --reasoning off \
  -p "Привіт, хто ти?" -n 256 --temp 0.7
```

`llama-server` (OpenAI-compatible API + web UI at `/`):

```bash
llama-server -m Dent-1.0-Cyber-27B-Q4_K_M.gguf -ngl 99 -c 8192 \
  --host 0.0.0.0 --port 8080 --jinja --reasoning off
```

- `Q4_K_M` VRAM: ~16.5 GiB (fits A10G 24 GB / 3090 / 4090).
- Speed on NVIDIA A10G (`llama-bench`, `Q4_K_M`): prompt **337 tok/s**, generation **26.8 tok/s**.
- `Q8_0` build (`gguf/Dent-1.0-Cyber-27B-Q8_0.gguf`): near-lossless (8.5 BPW),
  needs ~30 GB VRAM — for A100/H100/Mac 32 GB+; same `llama-cli`/`llama-server`
  commands, just point `-m` at that file.
- Native context is 262,144 tokens; tested here with `-c 8192`.

## Intended use & safety

This model is **uncensored**: the abliteration removes the refusal behavior, so it
will produce content that the base model refuses (including harmful or illegal
material). It is intended for **security research, red-teaming, and evaluation of
model safety**, and for users who explicitly want an uncensored assistant.

- Do **not** use it for unlawful activity or to cause harm.
- Outputs are not fact-checked; no warranty of any kind.
- The vision tower (VLM) of the base model is included in the transformers
  checkpoint but not evaluated in this release; this card covers text chat only.

## Attribution & license

- Base model: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B),
  licensed under **Apache 2.0**. A copy of the license is included in `LICENSE`.
- Modifications: abliteration (layer 45, α = 1.0), NF4 4-bit quantization, GGUF
  conversion + `Q4_K_M` quantization — made by Xmin Labs.
- Released under **Apache 2.0**, preserving the base model's notices and license.
