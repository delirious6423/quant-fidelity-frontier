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
The current Q2 and MXFP4 downloads use the 1214 checkpoint. Q4 uses the original release.
These are not interchangeable with DeepSeek V4 Flash weights or its DSpark drafter.

| Download target | File size | Main weights |
| --- | ---: | ---: |
| `ds41f-q2` | 340.60 GiB | 151.77 GiB |
| `ds41f-q4` | 482.98 GiB | 294.15 GiB |
| `ds41f-mxfp4` | 467 GiB | 278 GiB |

The language GGUFs each include 188.83 GiB of native FP8 Engram tables.
DwarfStar reads the needed rows directly from disk. It never makes the whole
table resident. Keep the GGUF on a fast local SSD. The main-weight sizes above
do not include context or runtime buffers.

## Download and Run

Run these commands from a DwarfStar checkout with V4.1 support.

```sh
./download_model.sh ds41f-q2
./ds4 -m gguf/DeepSeek-V4.1-Flash-1214-IQ2_XXS-Q2_K-imatrix.gguf --ssd-streaming --ctx 32768
```

Use SSD streaming on a single 128 GB Mac. Q2 also fits resident tensor
parallelism across two 128 GB Macs with RDMA, or full residency on a larger
Mac. Q4 needs SSD streaming on smaller Macs. The resident target is a 512 GB Mac.
It does not fit resident TP across two 128 GB Macs.

```sh
./download_model.sh ds41f-q4
```

Q4 exceeds Hugging Face's single-file limit, so it is stored in two binary
parts. The downloader joins them into `DeepSeek-V4.1-Flash-Q4.gguf`, verifies
the complete file and removes the temporary parts. Allow another 37 GiB of
free disk space while joining. Rerun the command after an interruption.
The individual parts are not runnable GGUFs.

## Vision on Metal

Use a DwarfStar build with [checkpoint matching](https://github.com/antirez/ds4/pull/1225).
Match the date in the language filename to the date in the encoder filename.
Q2 and MXFP4 from the same release share one encoder. If you already have the
language GGUF, you only need the matching 0.90 GiB encoder.

| Language GGUF | Vision GGUF | DeepSeek checkpoint |
| --- | --- | --- |
| 1214 Q2 or MXFP4 | [DeepSeek-V4.1-Flash-1214-Vision.gguf](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/resolve/main/DeepSeek-V4.1-Flash-1214-Vision.gguf) | [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe) |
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

Q2 uses IQ2_XXS routed gate/up experts and Q2_K down experts. Q4 uses Q4_K for
all routed experts. Both retain Q8 attention projections, shared experts and
output, with F16/F32 tensors elsewhere and unchanged native Engram data.
The original Q2 and Q4 files were calibrated from the same 8,192-token sample.
MXFP4 preserves the original routed expert weights.

See the included upstream MIT license.
