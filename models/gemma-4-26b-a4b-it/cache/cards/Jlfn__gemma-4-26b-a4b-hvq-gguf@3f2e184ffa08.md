---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
language:
- en
- multilingual
tags:
- gemma
- gemma-4
- google
- gguf
- hvq
- second-moment
- codebook
- mixture-of-experts
- moe
- 262k-context
- ds4
---

# Gemma-4 26B A4B hVQ

A text-only hVQ conversion of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, built with recipe
`gemma-4-26b-a4b-hvq` using the author's own Rust and CUDA conversion tool, and
served by the ds4 Gemma 4 runtime family (CUDA only; there is no Metal path for
this family). Standard llama.cpp, Ollama and
Transformers loaders do not read this format: the release is a directory whose
`release.json` names three GGUF parts.

The routed experts carry one 13-bit hVQ stage: an E4M3FN codebook of 8,192
words, coded as a 12-bit stream plus a 1-bit plane, plus one f16 gain per row.
Reconstruction is `bf16(gain * C[i])`. There is no residual stage. The code
indices and the row gains are refitted through each expert's input second
moment, so the approximation minimises the activation-weighted error rather
than the plain weight error. Gate and up share the input `x` and one book per
layer; down reads `a = gelu_tanh(gate) * up` and has its own book. That is two
books per layer, 60 books in the release. Attention and the dense FFN
projections stay Q4_K, the dense down matrices Q8_0, and the norms, the
per-layer `layer_scalar` tensor, router and token table BF16. The hVQ refit
changes only the routed experts' code indices and row gains; the skeleton,
embedding, head and drafter are untouched.

The release is 7.29 GiB, 12,225 tensors, release format 1, at 1.6377 bits per
weight on the routed experts. Weight-space reconstruction error over the 60
routed-expert stacks is 39.91 percent mean relL2, cosine 0.9170. The refit
optimises the activation-weighted error: H(t=1) relMSE is 0.052932, 0.097841
and 0.098503 on layers 0, 15 and 29. These are weight-space figures, not
logits or quality verdicts; no reference-forward or held-out gate was run for
this artifact.

| Part | Role | Tensors | Bytes | SHA-256 |
|---|---|---:|---:|---|
| `gemma4-hvq8-trunk.gguf` | 30 layers, tokenizer, chat template | 12,176 | 5,730,270,592 (5.34 GiB) | `5249442a70491fab66ae8d092777ccb40916a612c5d99858f44766fc4c2d77ee` |
| `gemma4-hvq8-embedding.gguf` | BF16 token table, 262,144 x 2,816, read in rows from the host | 1 | 1,476,395,648 (1.38 GiB) | `57154d1991fca3d97a04a05bd169bade340387f10d98e6410e87d9e44ef7ada0` |
| `gemma4-hvq8-mtp.gguf` | optional assistant drafter, Q4_K/BF16 | 48 | 621,995,136 (0.58 GiB) | `2a06ea6d9324a0744953f10691c5cfb552a0b7f92890ca436a085b2c8ddd42a6` |
| **All three parts** | | **12,225** | **7,828,661,376 (7.29 GiB)** | |

`release.json` carries the part roles, sizes, hashes and source revisions;
`files.json` and `SHA256SUMS` cover the rest. Pass the directory to the
runtime, never a single part and never a concatenation.

## At a glance

| | |
|---|---|
| Source | [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (BF16, 2 shards); drafter from [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) at `6e5aaaf4c42b98394530b8fda2e95cadd65c151c` |
| Recipe | `gemma-4-26b-a4b-hvq` ([`recipe.json`](recipe.json)) |
| Routed experts | 30 MoE layers x 128 experts x gate/up/down, plus one shared/dense FFN of 2,112 in every layer. 8-dim hVQ, one E4M3FN main book per gate_up stack and one per down stack, one F16 gain per row. **13-bit index (K=8192, 12-bit stream + 1-bit plane), no residual** - 1.6377 bits per weight on the routed experts. |
| Attention, dense FFN gate/up | Q4_K; the dense down matrices are Q8_0 because 2,112 columns are not a multiple of the Q4_K block of 256; the tied output head is the BF16 embedding |
| Kept at source precision | Router weights, norms, the per-layer `layer_scalar` tensor, token embedding and tied output head (BF16) |
| Token embedding | BF16, in its own part; `release.json` marks it `ssd-rows`. The trunk is 5.34 GiB and the embedding 1.38 GiB; the 64K lane maps both and keeps a 5,856 MiB expert pool on the card. |
| Context | **262,144 tokens**, the model's own: 25 sliding-window-1024 layers and 5 full-attention layers; no RoPE scaling. **Measured 2K-64K** on one 12 GiB card; 131,072 with the 5,856 MiB pool is refused 187.8 MiB short; the full 262,144 is not qualified. |
| Chat template | The official Gemma 4 canonical Jinja template, carried in the trunk part under `tokenizer.chat_template`; thinking is the `<|channel>thought ... <channel|>` channel; tools are `<|tool_call>...<tool_call|>` |
| Quality evidence | No logits, perplexity or benchmark gate for this artifact. Weight-space relL2 39.91 percent and cosine 0.9170 over the 60 expert stacks; H(t=1) relMSE 0.052932, 0.097841 and 0.098503 on layers 0, 15 and 29. |
| Drafter | `google/gemma-4-26B-A4B-it-assistant`, 48 tensors, Q4_K/BF16, 0.58 GiB; draft 2 runs from device memory at 72.9 tok/s against 46.4 plain on the chat prompt; present, not qualified by the family |
| Runtime | [ds4](https://github.com/Baekpica/ds4-dfm-rs) Gemma 4 family; Tensor Core WMMA expert prefill, default FP8 KV, GPU expert pool with eviction |
| RTX 4070 SUPER speed | 2K-64K full-prompt server sweep, MTP draft 2: **1,689.68 tok/s** prefill, **49.79 tok/s** decode, **21.26 s** mean TTFT (median of three pass means); 64K frontier **1,496.6 / 44.7 / 43.50 s** |

## Model structure

Gemma 4 26B A4B is a hybrid-attention MoE: 30 layers, 25 sliding-window
(1,024) and 5 full-attention, with a dense FFN and 128 routed experts in every
layer. Total parameters are 25.2B, active 3.8B; the routed-expert stacks are
90.5% of the encoded elements, so that is where the encoded budget goes. The
source's vision tower (~550M parameters) is not included in this release.

The split is visible in the weights: the 60 routed-expert stacks hold
22,837,985,280 weights (22.84B), so the dense skeleton is about 2.36B. With 8
of 128 experts active per layer (1.43B), the active set is the source's 3.8B.

```
embed x sqrt(2816) -> [ rms -> GQA (sliding 1,024 or full) -> +h
                        rms -> dense FFN 2,112 -> +h
                        rms -> top-8 of 128 experts (FF 704) -> +h
                        x layer_scalar ] x 30 -> rms -> tied head -> 30*tanh(x/30)
```

| Field | Value |
|---|---|
| Layers | 30: 25 sliding at window 1,024, 5 full at layers 5/11/17/23/29 |
| Sliding layers | 16 query heads, 8 KV heads, head_dim 256, RoPE theta 1e4 on all 128 pairs |
| Full layers | head_dim 512, 2 KV heads, proportional RoPE (partial_rotary_factor 0.25, 64 of 256 pairs), theta 1e6, `attention_k_eq_v` |
| Hidden / dense FFN | 2,816 / 2,112 |
| Experts | 128 routed per layer, top-8, FF 704; one shared/dense FFN of 2,112 |
| Vocabulary | 262,144, tied to the head |
| Logit softcap | 30 |
| RMS eps | 1e-6 |
| Native context | 262,144 (`max_position_embeddings`) |

### What is quantized

| Part | Storage |
|---|---|
| Routed experts (60 stacks: 30 layers x gate_up/down) | hVQ: 13-bit index (12-bit stream + 1-bit plane) into an 8,192-word E4M3FN book, one F16 gain per row, no residual; 1.6377 bits per weight |
| Attention q/k/v/o and output-gate | Q4_K |
| Dense FFN gate/up | Q4_K |
| Dense FFN down | Q8_0 (2,112 columns are not a multiple of the Q4_K block of 256) |
| Router, norms, the per-layer `layer_scalar` tensor, token embedding and tied output head | BF16 |
| Drafter (optional) | Q4_K/BF16 |

The encoded budget goes to the 60 expert stacks because they are 90.5% of the
encoded elements. The dense skeleton and the token table stay at the cheaper
formats because they are read on every token.

## Why this size: the 12 GiB card decides it

Gemma 4 26B A4B is 25.2B parameters total and 3.8B active. The routed-expert
stacks are 90.5% of the encoded elements, so that is where the encoded budget
goes. The release is 7.29 GiB: a 5.34 GiB trunk, a 1.38 GiB embedding part and
a 0.58 GiB optional drafter. The 60 hVQ containers are 4.35 GiB; the trunk's
Q4_K/Q8_0/BF16 skeleton adds 0.98 GiB. The hVQ refit does not change the byte
count; it changes which codeword each block uses and what gain each row
carries.

On a discrete 12 GiB card there is no pageable memory access, so the engine
maps the trunk and embedding and keeps the expert pool in VRAM. The measured
64K lane uses a 5,856 MiB expert pool (3,840/3,840 slots, 4.35 GiB), 2.35 GiB
of resident tensor spans, a 299.25 MiB staging ring and 990 MB of FP8 KV at
65,536 tokens. That is the lane the speed rows use.

The full 262,144-token context is the model's own, but it is not qualified on
this card. A 131,072 context with the same 5,856 MiB pool refuses to allocate
the serial session: it needs 1.82 GiB (1.55 GiB KV plus 235.1 MiB workspace)
plus the 384 MiB free-memory floor against 2,056.50 MiB free, a 187.8 MiB
deficit. Lower the pool, the prefill chunk or the context to fit a longer
lane; the 64K sweep is the measured one.

## hVQ method

- **Routed experts.** Every 8 consecutive weights of an expert row become one
  index into an E4M3FN codebook, times one F16 row gain. The index is 13 bits
  (K=8192): a 12-bit stream plus a 1-bit plane. There is no residual stage.
  Reconstruction is `W[r, 8j+d] = gain[r] * C[i][d]`, rounded to the runtime's
  BF16 storage.
- **Two books per layer.** Gate and up both consume the pre-FFN norm output,
  so they share one input second moment and one book; down consumes
  `a = gelu_pytorch_tanh(gate) * up`, whose second moment and 704 channels are
  different, so it gets its own book and its own factorization. The release
  carries 60 main books over 30 layers.
- **The refit.** A 131,072-token calibration pass records, per layer, one `x`
  row per token and one `a` row per routed slot. Each expert's rows are
  normalised by their own mean square and accumulated into an FP64 input
  second moment. The assignment and the row gains are then fitted through that
  moment with a regularised factorization, a weighted codebook, error feedback
  over two passes and a gain refit. The adaptive diagonal used `t_max 0.95`,
  `kappa 2.0`, `damp 0.01` and `shrink 4096`; the column profile used power
  0.75, floor 0.02 and shrink 256; the weighted codebook ran 32 Lloyd
  iterations with a 2,000,000-vector cap and an E4M3 freeze. H(t=1) is
  evaluated at `t = 1`, independent of the build's adaptive diagonal.
- **What stays uncompressed.** Attention q/k/v/o and output-gate, and the dense
  FFN's gate/up are Q4_K; the dense down matrices are Q8_0; norms, the
  per-layer `layer_scalar` tensor, router weights and the token embedding are
  BF16, and the tied output head reads the same BF16 table. The embedding is a
  separate part. The source's FP32 router logits, tanh-GELU expert activation
  and tanh-30 vocabulary cap stay in the runtime. The drafter is a whole
  separate checkpoint with no codebook; hVQ never touches it.

## Measured on the converted bytes

### Weight-space check

An independent decode of the release's 60 expert stacks measures 39.9095%
pooled relL2, cosine 0.917042, 1.6377439 bits per encoded weight over
22,837,985,280 values in 60 tensors. The per-role split is 40.8786% on gate_up
and 39.0381% on down.

The 60 books are fully used: 8,192 of 8,192 codewords per book, 0 dead
codewords, index entropy 12.9173 to 12.9453 of 13 bits, and the most-used
codeword takes 0.000286 of the segments. The row gains span 0.0053 to 0.3799.
That band is expected here: the hVQ rows are normalised and their scale lives
in the gain, so the health check's 0.5-2 band does not apply.

### H(t=1)

A 1,024-row sample per container reports the activation-weighted error at
t=1, the objective the refit trains against. Lower is better.

| Layer | Weight relMSE | Importance relMSE | H(t=1) relMSE |
|---:|---:|---:|---:|
| 0 | 0.179914 | 0.145959 | **0.052932** |
| 15 | 0.158110 | 0.154074 | **0.097841** |
| 29 | 0.158546 | 0.139770 | **0.098503** |

The refit lowers the objective it trains against; the plain weight relMSE on
the same sampled rows is 0.158 to 0.180. Layer 29 has the highest H(t=1) error
of the three; the spread is real, and one layer is not the verdict.

No reference-forward logits gate, held-out KL, perplexity or benchmark was run
for this artifact. The figures above are weight-space and activation-weighted
reconstruction errors, not a logits or quality verdict.

### Speed

The 2K-64K campaign is three full-prompt server passes over one corpus, one
server process, with MTP draft 2 and a unique nonce per request (zero cached
prompt tokens). It was measured on one NVIDIA GeForce RTX 4070 SUPER 12,282
MiB, driver 610.43.03, CUDA 13.3.73, `sm_89`, SM clock median 2,775 MHz
(2,505-2,790), not pinned. Serial lane, context 65,536, prefill chunk 512,
5,856 MiB expert pool, FP8 full-layer KV, top-k 64, temperature 0, at most 128
generated tokens per request. The 64K point uses a 64,000-token prompt so 128
generated tokens still fit.

| Frontier | Input tokens | Prefill tok/s | Decode tok/s | TTFT |
|---:|---:|---:|---:|---:|
| 2K | 2,072 | 1,858.3 | 51.6 | 1.16 s |
| 8K | 8,265 | 1,861.5 | 55.5 | 4.49 s |
| 16K | 16,481 | 1,815.1 | 52.0 | 9.14 s |
| 32K | 33,201 | 1,693.5 | 49.1 | 19.68 s |
| 48K | 49,812 | 1,582.0 | 50.9 | 31.59 s |
| 64K | 64,929 | 1,496.6 | 44.7 | 43.50 s |

The summary row is the median of the three pass means: **1,689.68 tok/s**
prefill, **49.79 tok/s** decode, **21.26 s** mean TTFT. The per-frontier cells
above are medians of the three passes, not the pass means.

The drafter runs from device memory: draft-2 decode measures 72.91 tok/s
against 46.36 plain on a 40-token chat prompt with 64 greedy tokens (1.57x).
On the 2K frontier with 128 greedy tokens, draft 2 measures 65.68 against
49.34. The greedy token stream matches plain decode. The 64K campaign above was
run with draft 2, not against a matched no-MTP 64K campaign.

## Runtime

The release is served by the ds4 Gemma 4 runtime family (CUDA only; there is
no Metal path for this family). It is a format-1 `gemma-4-26b-a4b-hvq`
artifact: every part's `part_recipe_id` equals the release's `recipe_id`. The
engine opens the directory, reads the three parts and generates. Standard
llama.cpp, Ollama and Transformers loaders do not read this format; pass the
release directory, never a single part.

The runtime path is the family's: Tensor Core WMMA expert prefill, default
E4M3 FP8 full-layer KV, a GPU expert slot pool with eviction, and the MTP
drafter. The drafter part is copied to device memory once at MTP create. The
server parses the thinking channel (`<|channel>thought ... <channel|>`) and the
tool framing (`<|tool_call>...<tool_call|>`) and streams SSE responses. The
trunk carries the official Gemma 4 canonical Jinja template under
`tokenizer.chat_template`.

## Files

| Path | Contents | Size |
|---|---|---:|
| `gemma4-hvq8-trunk.gguf` | The text model: 11,520 hVQ matrices + 60 codebooks, 175 Q4_K, 30 Q8_0, 391 BF16; 12,176 tensors | 5,730,270,592 B (5.34 GiB) |
| `gemma4-hvq8-embedding.gguf` | BF16 token table, 262,144 x 2,816, one tensor | 1,476,395,648 B (1.38 GiB) |
| `gemma4-hvq8-mtp.gguf` | The assistant drafter, 48 tensors, Q4_K/BF16 | 621,995,136 B (0.58 GiB) |
| **All 3 parts** | | **7,828,661,376 B (7.29 GiB)** |
| `release.json` | Entry point: every part with role, size and SHA-256 | |
| `files.json` | Index of every release file with its size and SHA-256 | |
| `config.json` | The checkpoint config, byte-identical to the copy the runtime validates | |
| `recipe.json` | The recipe's machine-readable form | |
| `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `processor_config.json` | Original files from the source revision, unchanged | |
| `FORMAT.md`, `SOURCE.md` | Byte format and provenance | |
| `SHA256SUMS` | Hashes of every file in this repository | |
| `LICENSE` | Apache-2.0 | |

The Hub's GGUF panel parses one `.gguf` file at a time. Its "Model size" comes
from the BF16 embedding part (0.7B), not the 25.2B text model, and its variant
selector reads the filenames. The names here are the emitter's and
`release.json` depends on them; the release is the directory and `release.json`,
and the panel's selector is not the runtime. The hardware line is the viewer's
suggestion for the selected file, not a requirement; the release runs on a
12 GiB RTX 4070 SUPER at 64K.

## Limits

- **No logits or held-out quality gate.** The release is measured in weight
  space and on H(t=1). It has no reference-forward probe, teacher-forced NLL,
  perplexity or benchmark. The 39.91 percent relL2 and 0.9170 cosine are not a
  logits verdict.
- **The plain weight error is not the objective.** 39.91 percent relL2 and
  cosine 0.9170 are the plain weight-space numbers; the refit optimises the
  activation-weighted error, so relL2 alone reads the refit backwards. H(t=1)
  relMSE is 0.052932, 0.097841 and 0.098503 on layers 0, 15 and 29. No
  held-out or logits gate exists to say what that buys in model quality.
- **Zero-token experts are not refitted.** 4 to 6 experts per layer receive no
  routed tokens in the 131k calibration pass and fall back to the shrink floor
  (t_e 0.400 gate/up, 0.707 down). They are about 1.6 percent of the routed
  weights; their refit is not improved.
- **Qualified context is 64K, not 262,144.** The 2K-64K sweep is measured on
  one 12 GiB card with the 5,856 MiB pool. A 131,072 boot on the same lane is
  187.8 MiB short of the serial session and is refused. The full 262,144 is the
  model's native context but is not qualified here. The 64K point is a
  64,000-token prompt, not the nominal 65,536.
- **MTP is present and profitable, but not qualified.** The family's serving
  log prints `MTP execution is present but not qualified (mtp_unverified)`.
  Draft 2 is the measured setting; the 64K campaign uses draft 2, not a matched
  no-MTP campaign.
- **Speed is one serial text workload.** One server process, three passes, one
  corpus, no clock pinning, no competing GPU job, at most 128 generated tokens
  per request. It does not establish concurrent banks, partial prefix reuse
  with the drafter, disk KV, snapshots, other sidecars or long-context answer
  quality. It is not a matched cross-model comparison.
- **Text-only.** The vision tower is a sidecar part, inventoried and refused,
  never encoded; audio is declared but unbacked. The source checkpoint is
  image-text-to-text; this release is not.
- **Lossy.** The routed experts are compressed 6.59x against the BF16
  checkpoint (51,611,872,412 bytes to 7,828,661,376 bytes). The release is a
  quantization, not the original model.
- **The gain band note is expected.** The health check flags row gains 0.0053
  to 0.3799 outside its 0.5-2 band. The hVQ rows are normalised and their scale
  lives in the gain; this is not a defect.

## License

Apache-2.0, as the source model. The release includes a copy of the
Apache-2.0 license. Gemma is a trademark of Google; this is an unofficial
quantization, not a Google release.
