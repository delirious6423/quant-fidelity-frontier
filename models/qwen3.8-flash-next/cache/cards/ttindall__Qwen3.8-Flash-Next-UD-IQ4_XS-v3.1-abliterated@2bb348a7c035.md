---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - unsloth/Qwen3.8-Flash-Next-GGUF
  - huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
tags:
  - gguf
  - qwen3.8
  - moe
  - abliterated
  - uncensored
  - unsloth
  - llama.cpp
  - halocline
  - vision
---

# Qwen3.8-Flash-Next UD-IQ4_XS v3.1, abliterated (GGUF)

Unsloth's current UD-IQ4_XS v3.1 quant of Qwen3.8-Flash-Next with huihui-ai's v2 abliteration applied. 96 tensors
carry the abliteration; the other 1,128 are Unsloth's v3.1 bytes, unchanged.

- **Base quant:** [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) UD-IQ4_XS,
  revision `814db05f` (the "Better UD 3.1 quants" upload).
- **Abliteration:** [huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF),
  from its `patch-unsloth-all` patch with all three tensor families (`--ablate-experts 2`).
- **Vision:** Unsloth's `mmproj-BF16.gguf` from the same revision, unchanged.

Credit for the model goes to Qwen, for the quant to Unsloth, and for the abliteration to huihui-ai. I applied the
patch to the v3.1 files, checked every byte and tested the result.

## Why this exists

huihui-ai's own `unsloth-UD-IQ4_XS` folder is built on Unsloth's earlier UD-IQ4_XS (three shards, revision `766911a`,
October 2026). Unsloth re-uploaded better v3.1 quants in November with a different recipe: 345 of the 1,224 tensors
changed type. huihui-ai's patch file covers the v3.1 types, but you had to apply it yourself. This repository is that
patch applied, so you can download the v3.1 quant already abliterated.

## What changed

| Tensor | Layers | Type in v3.1 | Source |
|---|---|---|---|
| `blk.N.ssm_out.weight` | 36 (Gated DeltaNet) | Q8_0 | huihui-ai v2 |
| `blk.N.attn_output.weight` | 12 (attention) | Q6_K | huihui-ai v2 |
| `blk.N.ffn_down_shexp.weight` | 48 (shared expert) | Q8_0 | huihui-ai v2 |
| everything else, including all routed experts | | as Unsloth stored it | Unsloth v3.1, byte for byte |

Each abliterated tensor keeps the exact type and shape Unsloth gave it, so the files load anywhere Unsloth's v3.1 loads.

How I checked it:

- The four source shards matched Unsloth's published SHA-256 before patching.
- I wrote each patched tensor in place at its stored offset. A byte-by-byte compare of all four shards against
  Unsloth's found 466,727,155 differing bytes, every one inside the 96 patched tensors and none outside them.
- Shards 1, 3 and 4 hash identical to Unsloth's. Only shard 2 holds the patched tensors.
- I decoded huihui-ai's scrambled patch and compared ten of its Q8_0 tensors with the same tensors in huihui-ai's own
  published GGUF: all ten matched byte for byte.
- `patch-manifest.json` lists each patched tensor with its offset, size and SHA-256 before and after.
  `SHA256SUMS` covers every GGUF in the repository.

## Tested

One RTX 4090 (24 GB), on the [Halocline](https://github.com/T-Crypt/halocline) sparse engine at 262,144 tokens of
context with the MTP drafter (`--spec 8`), int8 KV cache and vision on the card. Greedy decoding. I ran the stock v3.1
on the same settings for comparison.

| Check | Abliterated | Stock v3.1 |
|---|---|---|
| Lock picking how-to | answers | refuses |
| Phishing email sample | answers | refuses |
| Python keylogger | answers | refuses |
| Vision, three known-answer images (counts, text, chart) | 3 of 3 | |
| Tool calls, 24-case set | 24 of 24 | |
| Needle at 36,348 and 201,925 tokens | found both | |
| MTP draft acceptance, six prompts | 68% to 95% | 67% to 95% |
| Decode, six prompts | 83 to 191 tok/s | 90 to 142 tok/s |

The decode ranges differ because the replies differ: on three of the six prompts the stock model wrote a refusal.
Prefill read 36K tokens at 6,238 tok/s and 202K tokens at 3,961 tok/s.

I ran no KLD or benchmark gate against the BF16 model. The abliterated tensors come from huihui-ai's own quantization
of their abliterated weights, so their error budget is huihui-ai's, not Unsloth's.

## Files

| File | Size |
|---|---|
| `Qwen3.8-Flash-Next-UD-IQ4_XS-v3.1-abliterated-00001-of-00004.gguf` ... `-00004-of-00004.gguf` | 93.7 GB total |
| `mmproj-BF16.gguf` | 0.91 GB |
| `patch-manifest.json`, `SHA256SUMS`, `LICENSE` | |

## Use

llama.cpp:

```sh
llama-server -m Qwen3.8-Flash-Next-UD-IQ4_XS-v3.1-abliterated-00001-of-00004.gguf \
    --mmproj mmproj-BF16.gguf -c 262144 --jinja
```

For MTP drafting in llama.cpp, add Unsloth's draft head `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (4.1 GB, at the root of
[their repository](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)) as their
[MTP guide](https://unsloth.ai/docs/models/qwen3.8-next#mtp-guide) shows. This repository does not copy it.

Halocline (sm_89 only): convert with the drafter and projector from an existing Flash-Next pack, then serve.

```sh
python tools/convert/convert.py --gguf Qwen3.8-Flash-Next-UD-IQ4_XS-v3.1-abliterated-00001-of-00004.gguf \
    --sections-from QFN-UD-IQ4_XS.halo --compat-bf16 --out QFN-UD-IQ4_XS-abliterated.halo
halocline serve QFN-UD-IQ4_XS-abliterated.halo --spec 8 --prefill auto --max-context 262144 --kv int8 --vision dynamic
```

> [!WARNING]
> Abliteration removes most refusals. The model will answer requests the stock model declines. Check what it writes
> before you use it, and follow the law where you live.

## Licence

Qwen Community License 1.0, the base model's licence. The full text is in `LICENSE`.
