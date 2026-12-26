---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash
  - deepseek-ai/DeepSeek-V4.1-Flash-1017
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
tags:
  - gguf
  - deepseek
  - metal
---

# DeepSeek V4.1 Flash GGUF for DwarfStar

DeepSeek V4.1 Flash weights for [DwarfStar](https://github.com/antirez/ds4).
The current TQ2, Q2 and MXFP4 downloads use the 1214 checkpoint.
These are not interchangeable with DeepSeek V4 Flash weights or its DSpark drafter.

| Download target | File size | Main weights |
| --- | ---: | ---: |
| `ds41f-tq2` | 340.60 GiB | 151.77 GiB |
| `ds41f-q2` | 340.60 GiB | 151.77 GiB |
| `ds41f-mxfp4` | 467 GiB | 278 GiB |

The language GGUFs each include 188.83 GiB of native FP8 Engram tables.
DwarfStar reads the needed rows directly from disk. It never makes the whole
table resident. Keep the GGUF on a fast local SSD. The main-weight sizes above
do not include context or runtime buffers.

## Download and Run

For a two-bit file I recommend TQ2 on one machine or two Macs. It gave us
lower perplexity at exactly the same size as Q2. Check that
`./download_model.sh --help` lists `ds41f-tq2` and rebuild DwarfStar first.
If you are using an older build or running on two DGX Sparks, use
`./download_model.sh ds41f-q2`.

On a single 128 GB Mac, run

```sh
./download_model.sh ds41f-tq2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-TQ2-TQ2_5-layer.gguf --ssd-streaming --ctx 32768
```

On two 128 GB Macs, put the same file on each and use
[tensor parallelism](https://github.com/antirez/ds4/blob/main/docs/DISTRIBUTED.md)
to keep the experts in memory. Leave `--ssd-streaming` off.

The Q4 parts in this repository belong to the original checkpoint.
They are kept here for older installations.

## Vision on Metal

Use a DwarfStar build with [checkpoint matching](https://github.com/antirez/ds4/pull/1225).
Match the date in the language filename to the date in the encoder filename.
All formats from the same release share one encoder. If you already have the
language GGUF, you only need the matching 0.90 GiB encoder.

| Language GGUF | Vision GGUF | DeepSeek checkpoint |
| --- | --- | --- |
| 1214 TQ2, Q2 or MXFP4 | [DeepSeek-V4.1-Flash-1214-Vision.gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/resolve/main/DeepSeek-V4.1-Flash-1214-Vision.gguf) | [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) |
| 1017 Q2 or MXFP4 | [DeepSeek-V4.1-Flash-1017-Vision.gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/resolve/main/DeepSeek-V4.1-Flash-1017-Vision.gguf) | [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) |
| Original release, including Q4 | [DeepSeek-V4.1-Flash-Vision.gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/resolve/main/DeepSeek-V4.1-Flash-Vision.gguf) | [Original](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/df42c109f1defefcbfcedbe7d905718a12266e40) |

For example, to use images with 1214 Q2, run

```sh
hf download antirez/deepseek-v4.1-flash-gguf DeepSeek-V4.1-Flash-1214-Vision.gguf --local-dir gguf
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf \
  --ssd-streaming --vision gguf/DeepSeek-V4.1-Flash-1214-Vision.gguf
```

Type `/read image.png` in the CLI. The same `--vision` option works with
`ds4-agent` and `ds4-server`. Each encoder contains the 266 original BF16 tensors
from the corresponding checkpoint, copied byte for byte.

## Quantization

TQ2 uses trellis codes for the routed experts and keeps the original two-bit
encoding where it scores better. We adjusted the down projection scales once
per layer. The adjustments are included in the file. TQ2 uses DwarfStar
tensor types 128 and 129.

Q2 uses IQ2_XXS routed gate/up experts and Q2_K down experts. Q4 uses Q4_K for
all routed experts. Both retain Q8 attention projections, shared experts and
output, with F16/F32 tensors elsewhere and unchanged native Engram data.
The original Q2 and Q4 files were calibrated from the same 8,192-token sample.
MXFP4 preserves the original routed expert weights.

See the included upstream MIT license.
