---
base_model: Qwen/Qwen3.8-Flash-Next
license: apache-2.0
library_name: transformers
tags:
  - auto-round
  - quantized
  - w4a16
  - symmetric
  - xedeek
  - intel-arc
  - w3a16-g64
  - mixed-precision
---

# Qwen3.8-Flash-Next — Intel AutoRound (`w3gu-w4dn`)

Standard HuggingFace **Intel AutoRound** (`auto_round:auto_gptq`, symmetric) quantization of
[`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `812d96e10a0dd82b69d749e68693698cf6c36daa`).

Compatible with **XeDeek** (lossless bit-repack into `W3GuW4Dn` fitting all 10,240 experts in 16 GB Arc A770 VRAM) and standard Intel AutoRound (`auto_round:auto_gptq`) loaders.

## Quantization Recipe

| Parameter | Value |
|---|---|
| **Upstream Model** | [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`812d96e10a0dd82b69d749e68693698cf6c36daa`) |
| **Preset** | `w3gu-w4dn` — Mixed W3A16-G64 (gate/up) + W4A16-G128 (down) + BF16 dense |
| **Packing Format** | `auto_round:auto_gptq` (`sym=True`, `scale_dtype=torch.float16`) |
| **SignSGD Tuning** | `iters=50`, `nsamples=128`, `seqlen=2048`, `batch_size=4` |
| **Architecture Mode** | `MoE (routed experts quantized, dense BF16)` |
| **Modules Classified** | `1289` total (`48` W4A16-G128, `48` W3A16-G64, `1193` BF16 protected) |

### Protected BF16 Modules
All critical layers remain unquantized (`bits=16`, BF16) to preserve reasoning, coding, and
multimodal accuracy: `embed_tokens`, `lm_head`, Vision tower (`model.visual.*`), native MTP
(`mtp.*`), Hyper-Connections, PLE/Engram, MoE routers, and (on MoE models) dense `linear_attn`
(GDN), `self_attn` (QSA), and `mlp.shared_expert`.

## Running with XeDeek

Pull and serve this standard HuggingFace Safetensors repository directly with **XeDeek**
(zero format conversion — symmetric AutoRound weights are bit-repacked losslessly on load):

```bash
xedeek pull <your-org>/<this-repo> --name qwen3.8-flash-next
xedeek daemon start
xedeek use qwen3.8-flash-next
```

## License & Attribution

Quantized weights derived from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), licensed
under the upstream **Apache-2.0** license. Generated with XeDeek's reproducible
`tools/quantize_autoround.py` recipe.
