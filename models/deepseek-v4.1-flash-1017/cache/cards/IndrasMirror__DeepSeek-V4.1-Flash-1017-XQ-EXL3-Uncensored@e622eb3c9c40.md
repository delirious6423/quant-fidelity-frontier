---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
tags:
- deepseek
- deepseek-v4.1
- moe
- quantized
- exl3
- trellis-quant
- mixed-precision
- uncensored
- strata
- consumer-gpu
library_name: xolotl
---

<div align="center">

# DeepSeek-V4.1-Flash-1017 · XQ-EXL3: EXL3 trellis experts

**Same quality as the XQ v4 build, 17 % fewer bytes, ~30 tok/s decode on an RTX 4090 + RTX 3060**

Runs on **[Xolotl](https://github.com/Indras-Mirror/Xolotl)** (formerly Strata-DSV4.1), an engine built for exactly
this model and this class of machine, on top of [Strata](https://github.com/Niko1221/Strata).

</div>

> **Complete (uploaded 14 Dec 2026):** the GGUF (4 parts), all 10 `experts.exl3` parts, `SHA256SUMS`, `reassemble.sh`,
> the tokenizer, `rank-1017-v4.bin` and the MTP / vision sidecar are all here. Check `SHA256SUMS`, then run `reassemble.sh`.

> **Coming next: [DeepSeek-V4.1-Flash-1214 XQ-EXL3](https://huggingface.co/IndrasMirror/DeepSeek-V4.1-Flash-1214-XQ-EXL3-Uncensored)**,
> the same recipe on DeepSeek's December checkpoint, target the weekend of 19-20 Dec 2026.

> **This is not a llama.cpp / Ollama / LM Studio GGUF.** 13,347 of its routed experts are EXL3 trellis tensors
> (type 254) that live in a sidecar directory. Use it with Xolotl.

## What it is

The XQ build of DeepSeek-V4.1-Flash-1017 (v4: mixed ternary / 2-bit / 3-bit / native-FP4 experts, Q8_0 dense, the
uncensored 1017 edit) with **13,347 of its 15,360 routed experts re-encoded as EXL3** - exllamav3's trellis format,
a mixed per-expert codebook depth K 1.5-3 with a `mul1` codebook - and the rest left native. **136 GiB instead of
v4's 163 GB, at v4-level quality:**

| 1017 API set (238 cases / 20,376 positions, one card) | XQ-EXL3 | v4 |
| --- | ---: | ---: |
| NLL | **0.7123** | 0.7182 |
| top-1 | 81.93 % | 82.17 % |
| paired dNLL (mean +- se) | **-0.0059 +- 0.0042** | - |
| KL to v4 / top-1 agreement with v4 | 0.085 / 91.8 % | - |

## Files

| File | Size | |
| --- | ---: | --- |
| `V41-XQ-EXL3-1017.gguf` (4 byte-range parts) | 37.4 GiB | dense half + native experts; the EXL3 experts are type-254 stubs |
| `V41-XQ-EXL3-1017.exl3/experts.exl3` (10 parts) | 99 GiB | the trellis expert blob |
| `V41-XQ-EXL3-1017.exl3/exl3_experts.txt` | 214 KB | which experts are in the blob, in blob order |
| `SHA256SUMS`, `reassemble.sh` | | part checksums + join |

```bash
hf download IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-EXL3-Uncensored --local-dir V41-XQ-EXL3
cd V41-XQ-EXL3 && sha256sum -c SHA256SUMS && ./reassemble.sh && cd -
```

Keep the `.exl3/` directory next to the GGUF with that name: the engine finds it as `<stem>.exl3` (no
`STRATA_EXL3` needed).

## Run it

Same flags and sidecars as the XQ v4 file; `--remote-device 1` puts the overflow experts on a second card:

```
STRATA_WIDE_PROMPT=1 STRATA_KV_GATHER=1 GGML_CUDA_FA512_NCOLS2=32 \
STRATA_INDEXER_NVIS=1 GGML_CUDA_MXFP4_WMMA=1 \
  ds41_generate -m V41-XQ-EXL3-1017.gguf --backend cuda --experts gpu \
    --engram ... --rank ... --ctx 524288 --kv-fp4 --prompt-batch 32768 --serve --remote-device 1 --vision
```

On a file with EXL3 experts the engine turns on the EXL3 paths by themselves: S4c (arena misses always cross PCIe in
the multi-token tier path), `STRATA_D3_DMA_STREAM` (copies on their own stream) and `STRATA_EXL3_COOP` (exllamav3's
fused decode MoE kernels). `=0` turns each off. Needs Xolotl from 14 Dec 2026 or newer (the kv_gather / FA512
switches of 13 Dec, the drafter-eviction fix of 14 Dec).

## Speed (13 Dec, RTX 4090 + RTX 3060, 90 GB DDR4, Ryzen 7 5700X)

Decode, short prompts, greedy:

| | tok/s | ms / pass |
| --- | ---: | ---: |
| before | 13-16 | 100-150 |
| S4c (EXL3 misses over PCIe) | 26.0-26.3 | 56-58 |
| + `STRATA_D3_DMA_STREAM` | 27.7-28.3 | 51-53 |
| + `STRATA_EXL3_COOP` | **29.7** | **48.6** |

Real workloads at the defaults: math 41-55 tok/s, code 37-43, edits 52-56, prose 22-29.

Prefill, serving config, 9K / 36K / 70K prompts: base 372 / 517 / ~573 -> wide prompts 435 / 788 / 836 (131K: 866) ->
`STRATA_KV_GATHER=1` 463 / 807 / 931 -> `+ GGML_CUDA_FA512_NCOLS2=32` 498 / 907 / 1014 -> `+ STRATA_INDEXER_NVIS=1
GGML_CUDA_MXFP4_WMMA=1` (the indexer on the tensor cores, bit-equal) and the 14 Dec drafter-eviction fix **605 / 953 / 1134**
tok/s (131K: **1158**), greedy answers identical apart from near ties. `--ppl` on 9,001 tokens: NLL 2.1875 vs 2.1904, top-1 0.541 vs 0.543.

The remaining decode wall is the PCIe copy of ~1.3 VRAM-cache misses per layer call; the prefill wall is the expert
sweep off NVMe (the file tier, ~5 GB/s). Measurements and the engine work behind them:
[docs/DEEPSEEK_V41.md](https://github.com/Indras-Mirror/Xolotl/blob/main/docs/DEEPSEEK_V41.md).

## Credits

- turboderp for [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT): the EXL3 format, the encoder this
  build used and the fused MoE kernels vendored in Xolotl.
- DeepSeek for DeepSeek-V4.1-Flash-1017.
