---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - gguf
  - qwen
  - moe
  - quantized
  - hypalogos
---

# Qwen3.8-Flash-Next Hypalogos Q4 (GGUF)

**A 4-bit-expert, 8-bit-dense quantisation of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next),
built and measured for the [Hypalogos Inference Engine](https://hypalogos.ai).** Within 8% (short context) and 3% (long
context) of Unsloth's UD-Q4_K_XL in KL divergence against BF16, while **9.2 GB smaller on the GPUs and 5%
lighter to read per token**, using only common GGUF tensor types.

Using the model commercially may require a licence from Qwen (see its `LICENSE`).

| | Hypalogos Q4 (this file) | Unsloth UD-Q4_K_XL |
|---|---|---|
| Weights on the GPUs | **72.6 GB** | 81.9 GB |
| Read per generated token | **6.00 GB** | 6.34 GB |
| KL divergence vs BF16, 2K context (healthy chunks) | 0.107 (0.095) | 0.099 (0.086) |
| KL divergence vs BF16, 16K context (healthy chunks) | 0.384 (0.355) | 0.373 (0.350) |
| Top-1 agreement with BF16, 2K / 16K | 88.2% / 79.9% | 88.8% / 80.6% |
| Tensor types | Q4_K, IQ4_NL, Q6_K, Q8_0, F32, BF16 | adds Q5_1, Q5_K |

## Why this file exists

Flash is a mixture-of-experts model: 48 layers, 512 routed experts a layer of which 10 are active per token,
plus a shared expert, hyper-connections, gated-delta-net and attention layers. That shape pulls the
quantisation in two directions:

- **The routed experts are about 90% of the weights, but only 10 of 512 a layer are read per token.** Their
  bytes mostly sit in memory, so they can be small.
- **The dense parts (attention, GDN, shared expert, hyper-connections) are a small share of the weights but
  are read for every token**, and their error compounds through 48 layers. They should be precise.

Unsloth's UD-Q4_K_XL already follows this idea (8-bit dense parts). We wanted to know which of its choices
actually pay for themselves on our workload (many coding agents, long contexts), so we rebuilt the candidates
from the BF16 weights and measured each change on its own:

1. **Expert down-projections as IQ4_NL instead of Q5_1** saves 6.8 GB on the GPUs for +8% / +4% KL
   divergence (short / long). IQ4_NL stores 32 weights in 18 bytes with a non-linear 16-level table; Q5_1
   uses 24. Q5_0 was no better than IQ4_NL.
2. **Unsloth's per-layer extra precision** (five layers of 8-bit down-projections, one layer of Q5_K
   gate/up, an 8-bit output head) costs 2.5 GB and **measured as nothing**: dropping it left KL divergence
   unchanged to the third decimal.
3. **Dense precision is what matters.** llama.cpp's stock Q4_K_M mix applied to Flash (dense parts at Q4_K)
   doubles the KL divergence of the UD layout. Q6_K dense recovers about 90% of that gap; Q8_0 all of it.
   Keeping the GDN decay gates at F32 is free (18 MB) but was not the cause.

Hypalogos Q4 is the result: UD's dense precision, IQ4_NL down-projections throughout, no special layers. On a
four-GPU machine with 32 GB cards the 9 GB saved is room for sessions, and it lets Flash run on three GPUs
with every expert resident.

## What is in it

| Tensor family | Type |
|---|---|
| Routed experts, gate and up (`ffn_gate_exps`, `ffn_up_exps`) | Q4_K |
| Routed experts, down (`ffn_down_exps`) | IQ4_NL |
| Attention and GDN projections (`attn_qkv`, `attn_gate`, `attn_q/k/v/output`, `ssm_out`) | Q8_0 |
| Shared expert (`ffn_*_shexp`) | Q8_0 |
| Hyper-connection mixes (`hc_*_down`, `hc_*_up`) | Q8_0 |
| N-gram projections (`ple_key`, `ple_value`) | Q8_0 |
| Output head | Q6_K |
| Token embedding | Q8_0 |
| N-gram embedding table (`per_layer_token_embd`) | IQ4_NL |
| GDN decay and beta gates (`ssm_alpha`, `ssm_beta`), routers (`ffn_gate_inp`), hyper-connection injects, conv weights, norms | F32 |
| Indexer projections (sparse attention) | BF16 (as in the source) |

Files: the model in three parts (`Qwen3.8-Flash-Next-Hypalogos-Q4-00001-of-00003.gguf` to `-00003-of-00003.gguf`;
download all three into one folder and point your runtime at the first), the vision file for images and PDFs
(`mmproj-Qwen3.8-Flash-Next-F16.gguf`, see "Running it"), `SHA256SUMS`, the recipe
(`recipe/Hypalogos-Q4.txt`, `recipe/BUILD.md`), where every input came from (`PROVENANCE.md`), Qwen's `LICENSE`
and a `NOTICE`.

Memory: about 72.6 GB of weights for the GPUs, plus about 29 GB (token embedding and n-gram table) that a
runtime can keep in host RAM. The drafter is not included: the Hypalogos Flash recipes use Unsloth's
[`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/blob/766911a6b7369840a91dbcd95f9f997acaab6cd6/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf)
(2.8 GB, SHA-256 `5ff54097406a905cf3a724c709124ceb0e3e10235ee862298969e91c96fa96e6`), saved in the same folder as
the model.

## How we measured it

**Quantisation quality** (llama.cpp `llama-perplexity --kl-divergence` against the BF16 model's logits):

- Two evaluation texts built from a software repository, matching the workload this file is for: **short**,
  agent transcripts (tasks, tool calls with real file contents and diffs), source code and design documents,
  scored at positions 1,024-2,047 of 2,048-token chunks; **long**, whole 16K-token agent transcripts scored at
  positions 8,192-16,383. 65,536 scored tokens each.
- "Healthy chunks" leave out the chunks where llama.cpp's own tokenisation scores chat markers
  (`<|im_start|>` etc.) as plain text, which upsets some models (the dense Qwen3.8-27B in particular; Flash
  moves by only a few percent). Both columns are shown.
- All candidates were built the same way: Unsloth's BF16 GGUF, Unsloth's importance matrix, the same
  `llama-quantize` build.

All candidates, same method:

| Recipe | GPU GB | GB a token | KLD 2K (healthy) | Top-1 2K | KLD 16K (healthy) | Top-1 16K |
|---|---|---|---|---|---|---|
| UD-Q4_K_XL (Unsloth) | 81.85 | 6.34 | 0.099 (0.086) | 88.8% | 0.373 (0.350) | 80.6% |
| UD layout with IQ4_NL downs | 75.09 | 6.21 | 0.107 (0.095) | 88.3% | 0.389 (0.365) | 79.9% |
| **Hypalogos Q4 (this file)** | **72.62** | **6.00** | **0.107 (0.095)** | **88.2%** | **0.384 (0.355)** | **79.9%** |
| Dense Q6_K variant (recipe published) | 71.94 | 5.32 | 0.117 (0.104) | 87.8% | 0.401 (0.375) | 79.5% |
| llama.cpp's Q4_K_M mix | 71.29 | 4.67 | 0.223 (0.207) | 83.0% | 0.665 (0.626) | 71.8% |

For scale, the dense Qwen3.8-27B at Q4_K_M measured the same way against its own BF16: 0.030 (2K, healthy)
and 0.682 (16K, healthy). No 4-bit Flash file we tested, Unsloth's included, reaches the 27B's low error at
short context (the 4-bit experts carry most of it); at long context every file in the Hypalogos Q4 / dense Q6_K / UD class has
about half the 27B Q4_K_M's.

**Serving accuracy** (Hypalogos against llama.cpp on this file, teacher-forced logits): we judge an
implementation against llama.cpp's own noise floor on the same rows (llama.cpp with f16 KV against itself with
q8_0 KV), passing when the mean KL is at most 3x that floor, top-1 agreement is within 2 rows in 16 of the
floor's, and prompt and decode paths agree within the floor with the same top token. On this file, with
q8_0 KV:

| Test | Floor (llama.cpp vs itself) | Hypalogos vs llama.cpp | Result |
|---|---|---|---|
| 50 chat prompts x 64 generated tokens | KL 0.0028 | 1.36x the floor; top-1 98.6% | pass |
| Long text at 2K / 4K / 8K / 32K / 131K tokens, 64 rows each | KL 0.009-0.022 | 1.36-2.17x the floor | pass at every length |

## Running it

- **[Hypalogos Inference Engine](https://hypalogos.ai)**, which this file was made for: one to four AMD Radeon
  AI PRO R9700 GPUs, contexts up to 1M tokens, many agents at once. Its compatibility check prints the command
  for your machine (`hypalogos-check --recipe flash-4gpu`); see [Getting started](https://hypalogos.ai/getting-started.html)
  and the measured speeds on the [benchmarks page](https://hypalogos.ai/benchmarks.html).
- **llama.cpp** with Qwen3.8 Flash support: `llama-server -m Qwen3.8-Flash-Next-Hypalogos-Q4-00001-of-00003.gguf ...`
  (it finds the other parts).
- **Images and PDFs:** `mmproj-Qwen3.8-Flash-Next-F16.gguf` (0.9 GB), the model's vision encoder in F16, converted
  from Qwen's checkpoint with llama.cpp's converter (its tensors are identical to Unsloth's `mmproj-F16.gguf`).
  Save it beside the model: the Hypalogos Inference Engine 1.1.0 or later finds it by itself and reads images and
  PDF documents with it (the one-GPU recipe starts with them off; remove `--vision off`). Without it, or with an
  earlier version, the model reads text only. With llama.cpp, pass it with `--mmproj`.
  SHA-256 `2b285c2a5e2ac5ff3e5011bfddf5bda33346212b511f7010850af893e2363085`; `PROVENANCE.md` gives its source and converter.

## Building it yourself

```
llama-quantize --imatrix imatrix_unsloth.gguf_file --token-embedding-type q8_0 \
  --tensor-type-file recipe/Hypalogos-Q4.txt Qwen3.8-Flash-Next-BF16.gguf Qwen3.8-Flash-Next-Hypalogos-Q4.gguf Q4_K_M 16
```

Inputs from [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/766911a6b7369840a91dbcd95f9f997acaab6cd6)
(revision `766911a6b7369840a91dbcd95f9f997acaab6cd6`): the BF16 GGUF and `imatrix_unsloth.gguf_file`. About 20 minutes on 16 CPU threads. `recipe/BUILD.md` names the llama.cpp
build used and the split into parts; `recipe/Hypalogos-Q4-dense-Q6_K.txt` is the dense-Q6_K variant (0.7 GB
smaller, 11% fewer bytes a token, ~9% / 4% more KL divergence).

## Licence

This is a derivative of Qwen3.8-Flash-Next and is distributed under the **Qwen Community License 1.0**
(`LICENSE`, unchanged from Qwen's repository); `NOTICE` and `PROVENANCE.md` say what was changed. In short, and
not as legal advice:

- Keep the copyright notice and licence with any copy.
- Products above 100 million monthly active users or US$20 million monthly revenue must display the model
  name prominently.
- **Anyone running a Model-as-a-Service or AI Work Assistant business needs a separate licence from Qwen**
  before commercial use (internal use that exposes nothing to third parties is exempt). Contact:
  model-business@notice.qwencloud.com.

## Credits

The model: the Qwen team. The BF16 GGUF conversion and the importance matrix: Unsloth. Quantisation:
llama.cpp's `llama-quantize`; the vision file: llama.cpp's converter. Recipe, measurements and serving: Hypalogos Inference Engine.

Hypalogos is a trade mark of Token Forge Ltd. The Hypalogos Inference Engine is proprietary software, sold
separately; these model files are free to use under the licence above.

## Hypalogos 1.1.0 downloads

The Hypalogos Inference Engine is downloaded from [hypalogos.ai](https://hypalogos.ai/download.html). The SHA-256 checksums of the 1.1.0 release files, also published on the download page, so a download can be checked against two independent places:

```
26854a1c8f56e1531df128df6cdf9f2fff5c7f23b1d0224d27120a32bad8476c  hypalogos-1.1.0-linux-x86_64-rocm7.2.4.tar.gz
aee04c8dde8b5c662770754a4b681cdcae6cfdd9ae6f3913f639a98bfc589744  hypalogos-check-1.0.24-linux-x86_64-rocm7.2.4.tar.gz
```
