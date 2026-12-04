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

A text-only 13-bit build of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. It is 7.29 GiB on
disk, needs one NVIDIA GPU, and serves up to the model's own 262,144-token
context. It is not an original checkpoint and not a Google release: it is a
quantization of the source model, produced with recipe `gemma-4-26b-a4b-hvq`
and served by the ds4 Gemma 4 runtime family, which this release ships as
prebuilt binaries for two hosts.

Three things a reader usually needs first:

- **It fits a 12 GiB card.** On one RTX 4070 SUPER it serves 131,072 tokens at
  60.3 tokens/s decode at that frontier, with MTP draft 2.
- **It fits the whole native window on a DGX Spark.** One process prefills all
  262,144 tokens at 929.37 tokens/s, 6.41 GiB of session beside the 7.29 GiB
  of weights.
- **It is lossy, and not yet quality-gated.** Weight-space reconstruction is
  39.91 percent mean relL2, cosine 0.9170 over the 60 routed-expert stacks;
  no logits, perplexity or benchmark gate was run for this artifact.

It is a GGUF release in a directory, not a single file: `release.json` names
three parts, and the runtime is passed the directory. Standard llama.cpp,
Ollama and Transformers loaders do not read this format.

The short version of the method is that the routed experts carry one 13-bit
hVQ stage (an E4M3FN codebook of 8,192 words, a 12-bit stream plus a 1-bit
plane, one f16 gain per row, no residual; reconstruction is
`bf16(gain * C[i])`), with the code indices and row gains refitted through
each expert's input second moment. Attention and the dense FFN projections
stay Q4_K, the dense down matrices Q8_0, and the norms, `layer_scalar`,
router and token table BF16. [hVQ method](#hvq-method) has the full account,
including the activation-weighted objective and the H(t=1) figures.

## Contents

New here: [User guide](#user-guide) gets you to a running server; the rest is
reference.

1. [User guide](#user-guide) - deploy lanes, step-by-step setup, per-host serving, overrides
2. [Technical description](#technical-description) - model structure, quantization, hVQ method, runtime
3. [Performance](#performance) - measured rates and reconstruction figures
4. [History](#history) - format provenance and acknowledgments
5. [Reference](#reference) - file inventory, limits and license

## User guide

Everything needed to run the release on a fresh machine: the two deploy lanes,
the step-by-step setup, the per-host serving recipes and the overrides. Read
it in order; each host has its own lane and its own defaults.

### Quick setup

Two self-contained bundles ship in this repository, one per host: a DGX Spark
and a 12 GiB GeForce card. Each has its own engine binary, a launcher and a
requirements README; the weights are shared. Pick the row that matches your
machine.

| Host | Lane | Default |
|---|---|---|
| DGX Spark (GB10), Linux aarch64, CUDA sm_121 | `deploy-linux-aarch64-sm121/` | native 262,144, BF16 full-layer rows, draft 2, disk KV, port 8100 |
| 12 GiB GeForce, Linux x86-64, CUDA sm_89 | `deploy-linux-x86_64-sm89/` | 128K, E4M3 full-layer rows, FP8 gate/up, draft 2, port 8099 |

Neither binary is generic. The aarch64 one carries sm_121a cubins and the
x86-64 one carries sm_89 cubins; each launcher prints the host architecture and
the card's compute capability, and `start` refuses a mismatch. For any other
target, build the engine from source with the matching architecture.

### Step by step

1. Install the downloader.

    ```sh
    python3 -m pip install --user -U "huggingface_hub[cli]"
    ```

    Or download the repository from the Files tab of this page; keep its layout.

2. Download the release.

    ```sh
    hf download Jlfn/gemma-4-26b-a4b-hvq-gguf --local-dir gemma4-hvq
    cd gemma4-hvq
    ```

    This fetches the three GGUF parts (7.29 GiB), the manifests and both deploy
    lanes. The parts stay at the top level; never pass a single part to the engine.

3. Check the host.

    DGX Spark: `./deploy-linux-aarch64-sm121/start.sh check`

    12 GiB GeForce: `./deploy-linux-x86_64-sm89/start.sh check`

    `check` reports the host architecture, the GPU and its compute capability, the
    driver, the CUDA libraries, the three parts and the shape. It changes nothing.

4. Start the server.

    DGX Spark: `./deploy-linux-aarch64-sm121/start.sh start`

    12 GiB GeForce: `./deploy-linux-x86_64-sm89/start.sh start`

    The Spark boots at 262,144 tokens with BF16 rows; the GeForce lane at
    131,072 with E4M3 rows and the FP8 gate/up. Both run MTP draft 2 and hold
    the drafter on the device. A boot takes 14 to 20 seconds and ends with
    `listening on`.

5. Verify and use. The OpenAI-compatible endpoint answers at
   `http://<host>:8100/v1` on the Spark and `http://<host>:8099/v1` on the
   GeForce card, model id `gemma-4-26b-a4b-hvq`; the context is `262144` and
   `131072` respectively.

    ```sh
    ./deploy-linux-aarch64-sm121/start.sh status   # or the x86-64 path
    ./deploy-linux-aarch64-sm121/start.sh chat "Say ready."
    ```

6. Stop.

    ```sh
    ./deploy-linux-aarch64-sm121/start.sh stop
    ```

### Overrides

Every knob is an environment variable. The common ones:

| Variable | Lane | Effect |
|---|---|---|
| `CTX` | both | `131072` or `262144`; the Spark defaults to the native window |
| `FULL_KV` | both | `bf16` (faster prefill) or `fp8` (half the full-layer KV) |
| `VQ_FP8` | GeForce | `1` runs the routed gate/up on the E4M3 tensor cores; `0` restores the BF16 arm |
| `PORT` | both | default 8100 on the Spark, 8099 on the GeForce lane |
| `KV_DISK_DIR` | Spark | disk-KV checkpoints, default `$HOME/models/gemma4-hvq/kv`; empty disables |
| `DRAFT` | both | MTP drafts per verify, default 2 |
| `PREFILL` | both | 2048-row chunks on the Spark, 512 on the GeForce lane |

The full list, the shape table and the limits are in each lane's README.

### Build from source instead

The lanes above carry prebuilt binaries for their two targets. To build the
engine yourself, from this branch, at the host's architecture:

```
git clone -b gemma4-hvq-new https://github.com/JLFN/ds4-dfm-rs.git
# DGX Spark (GB10)
make -C ds4-dfm-rs -j2 CUDA_ARCH=sm_121 ds4-server
# 12 GiB GeForce (Ada)
make -C ds4-dfm-rs -j2 CUDA_ARCH=sm_89 ds4-server
```

Then serve the release directory with the flags in
[Serving on one DGX Spark](#serving-on-one-dgx-spark) or
[Serving on one 12 GiB RTX 4070 SUPER](#serving-on-one-12-gib-rtx-4070-super).
The two prebuilt lanes are built from `gemma4-hvq-new` at `c9b9bacf`.

### Serving on one DGX Spark

Build from this branch at GB10's `sm_121` target and serve the release
directory. The release is a directory whose `release.json` names the three
GGUF parts; never pass a single part. Only one ds4 process may own the device
at a time, so stop a resident server before a bench or a second server.

```
hf download Jlfn/gemma-4-26b-a4b-hvq-gguf --local-dir models/gemma4
git clone -b gemma4-hvq-new https://github.com/JLFN/ds4-dfm-rs.git
make -C ds4-dfm-rs -j2 CUDA_ARCH=sm_121 ds4-server
ds4-dfm-rs/ds4-server --cuda -m models/gemma4 --max-seqs 1 --mem-floor-gb 2 --check-config
ds4-dfm-rs/ds4-server --cuda -m models/gemma4 --max-seqs 1 --mem-floor-gb 2 \
  --host 0.0.0.0 --port 8100 -c 262144 \
  --mtp models/gemma4/gemma4-hvq8-mtp.gguf --mtp-mode on --mtp-draft 2
```

`--check-config` opens nothing it should not: it identifies the GGUF family,
prints the requested and effective plan, the qualified line and a JSON quote,
and exits non-zero if the artifact cannot load.

The 2K–128K rows in this card were produced with

```
env DS4_GEMMA4_PREFILL_CHUNK=2048 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_DRAFTER_DEVICE=1 \
  ./ds4-bench --cuda -m models/gemma4 --prompt-file speed-bench/promessi_sposi.txt \
    --ctx-start 131072 --ctx-max 131072 --gen-tokens 128 \
    --mtp models/gemma4/gemma4-hvq8-mtp.gguf --mtp-draft 2 --csv row.csv
```

and the native frontier above with `--gen-tokens 0 --dump-frontier-logits-dir`.
On the Spark, `--mem-floor-gb 2` is a reservation policy, not a need: the
128K sweep leaves over 100 GiB available. The 262,144 window is a capacity
decision here, and the same window is not qualified on a 12 GiB card.

### Serving on one 12 GiB RTX 4070 SUPER

The same release on a 12 GiB card needs the E4M3 full-layer lane, a bounded
expert pool and a smaller prefill chunk. Build for `sm_89`:

```
hf download Jlfn/gemma-4-26b-a4b-hvq-gguf --local-dir models/gemma4
git clone -b gemma4-hvq-new https://github.com/JLFN/ds4-dfm-rs.git
make -C ds4-dfm-rs -j2 CUDA_ARCH=sm_89 ds4-server
```

Serve at 128K, the qualified lane, with the placement and fast-path set the
card was measured with:

```
env DS4_GEMMA4_FULL_KV=fp8 \
    DS4_GEMMA4_PREFILL_CHUNK=512 DS4_GEMMA4_Q8_DOWN_TOK=32 \
    DS4_GEMMA4_MOE_CACHE_MIB=4457 DS4_GEMMA4_MOE_STAGING_MIB=0 \
    DS4_GEMMA4_MOE_MISS=evict DS4_SESSION_GRAPH_HEADROOM_MB=0 \
    DS4_GEMMA4_ATTN_FAST=1 DS4_GEMMA4_ATTN_MMA=1 DS4_GEMMA4_ATTN_PREFILL=1 \
    DS4_GEMMA4_ATTN_SPLIT=1 DS4_GEMMA4_ATTN_SPLIT_MMA=1 \
    DS4_GEMMA4_ATTN_SPLIT_SPAN=64 DS4_GEMMA4_FUSE_ROPE=1 \
    DS4_GEMMA4_HEAD_GEMV=1 DS4_GEMMA4_MOE_PERSIST=1 DS4_GEMMA4_Q8_BATCH=1 \
    DS4_GEMMA4_ROUTER_DOT=1 DS4_GEMMA4_ROUTER_PAR=1 DS4_GEMMA4_VQ_PREFILL=1 \
    DS4_GEMMA4_VQ_FP8=1 \
  ds4-dfm-rs/ds4-server --cuda -m models/gemma4 --max-seqs 1 --mem-floor-gb 0 \
    -c 131072 --top-k 64 \
    --mtp models/gemma4/gemma4-hvq8-mtp.gguf --mtp-mode on --mtp-draft 2
```

Four settings carry the lane and are worth naming. `DS4_GEMMA4_FULL_KV=fp8`
stores the five full-attention layers' rows as E4M3, 1.65 GiB at 128K against
2.89 GiB bf16, and the drafter reads them through the trunk's split FP8
attention; `bf16` keeps the earlier arm, which needs the pool near 2.7 GiB.
`DS4_GEMMA4_MOE_CACHE_MIB=4457` is the capture threshold: all 3,840 expert
records stay bound, the 8K run logs 1,966,080 hits against 0 misses, and the
captured decode graph keeps its persistent tables. A 4,096 MiB pool binds
3,529 records and falls back to direct decode. `DS4_GEMMA4_PREFILL_CHUNK=512`
is the 128K-safe chunk; 1,024 rows wants more workspace than the card has left
beside the 4,457 pool. `DS4_GEMMA4_VQ_FP8=1` feeds the routed gate/up
codewords to the E4M3 tensor cores (`cuda/gemma4_mma8w.cuh`), which takes the
2K-128K prefill median from 2,153.06 to 2,784.41; the layer-0 GLU reads 2.1
percent relL2 against the BF16 arm, and `VQ_FP8=0` restores that arm.

`--mem-floor-gb 0` and `--max-seqs 1` are the 12 GiB admission: the drafter
executes only on the serial lane, so the server runs one sequence and MTP
drafts inside it. The hidden `--cont-width 0` is the same control as
`--max-seqs 1` for scripts that predate the flag.

Measured on one RTX 4070 SUPER 12,282 MiB: median of three run means
**2,784.41 prefill / 80.64 decode** tok/s over 2K-128K, decode **91.5 at 8K**
and **60.3 at 128K**, and a warm 72,174-token prompt decoding 64.3 tok/s with
2.14 tokens per step. The FP8 gate/up lifts prefill and costs draft acceptance
at short context. `--serving-check` passes six of the eleven items here and
fails the five bank items on free memory at two sequences, a placement limit
rather than a capability gap.

Not qualified on this card: 262,144 with the drafter. The E4M3 lane reaches
128K at 1.65 GiB of full-layer rows; past that the window and the pool compete.

The launcher lane carries the same shape as one command:

```sh
./deploy-linux-x86_64-sm89/start.sh start
```

which is `DS4_GEMMA4_FULL_KV=fp8`, `DS4_GEMMA4_MOE_CACHE_MIB=4457`,
`DS4_GEMMA4_PREFILL_CHUNK=512`, `DS4_GEMMA4_VQ_FP8=1`,
`DS4_GEMMA4_Q8_DOWN_TOK=32`, `-c 131072`,
`--mtp-draft 2` and the fast-path set above. The server reports
`ctx=131072 chunk=512 KV=1.55 GiB workspace=247.5 MiB session=1.79 GiB`. A
warm 72,174-token request decodes 128 tokens at 64.3 tok/s with 2.14 tokens
per step; the same context with bf16 full-layer rows costs 2.89 GiB, fits only
with the expert pool trimmed to about 2.7 GiB, and decodes 48.6 tok/s. Expect
one resident session: a second concurrent session does not fit beside it.

`DS4_GEMMA4_Q8_DOWN_TOK=32` is the record arm and reassociates the dense-down
sum by rel-RMS 0.10 at 8K; omit it for the bit-identical tile 4 default.

## Technical description

What the artifact is, which tensors are compressed and by how much, why the
release is this size, and how the runtime executes it.

### Model structure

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

### hVQ method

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

### Why this size: the 12 GiB card decides it

Gemma 4 26B A4B is 25.2B parameters total and 3.8B active. The routed-expert
stacks are 90.5% of the encoded elements, so that is where the encoded budget
goes. The release is 7.29 GiB: a 5.34 GiB trunk, a 1.38 GiB embedding part and
a 0.58 GiB optional drafter. The 60 hVQ containers are 4.35 GiB; the trunk's
Q4_K/Q8_0/BF16 skeleton adds 0.98 GiB. The hVQ refit does not change the byte
count; it changes which codeword each block uses and what gain each row
carries.

On a discrete 12 GiB card there is no pageable memory access, so the engine
maps the trunk and embedding and keeps the expert pool in VRAM. The measured
2K-16K lane uses a 4,096 MiB (4.3 GB) expert pool, a 2,048-row prefill chunk
and bf16 full-layer KV. For 128K the server stores the five full-attention
layers as E4M3 rows (`DS4_GEMMA4_FULL_KV=fp8`): 1.65 GiB at that context
against 2.89 GiB bf16, which returns 1.25 GiB to the expert pool. That lane
uses a 4,457 MiB pool, a 512-row chunk and the FP8 gate/up; a warm 72,174-token
prompt decodes 64.3 tok/s with draft 2 against 48.6 on the bf16 arm.

The full 262,144-token context is the model's own, but it is not qualified on
this card. On one DGX Spark it is measured for prefill and the last-row
distribution. Lower the context first, then the pool or the chunk, and measure
before calling a longer lane qualified.

### Runtime

The release is served by the [ds4](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq)
Gemma 4 runtime family (CUDA only; there is no Metal path for this family);
the family page is [`docs/gemma4-vq.md`](https://github.com/JLFN/ds4-dfm-rs/blob/gemma4-hvq/docs/gemma4-vq.md).
It is a format-1 `gemma-4-26b-a4b-hvq`
artifact: every part's `part_recipe_id` equals the release's `recipe_id`. The
engine opens the directory, reads the three parts and generates. Standard
llama.cpp, Ollama and Transformers loaders do not read this format; pass the
release directory, never a single part.

The runtime path is the family's: Tensor Core expert prefill (BF16 WMMA, or
E4M3 for the routed gate/up), packed FP8
compressed KV by default (`DS4_CUDA_FP8_KV=0` restores F32-primary), optional
E4M3 full-layer rows (`DS4_GEMMA4_FULL_KV=fp8`) that the drafter reads through
the same split FP8 attention, a GPU expert slot pool with eviction, and the
MTP drafter. The drafter
part is copied to device memory once at MTP create. The server parses the
thinking channel (`<|channel>thought ... <channel|>`) and the tool framing
(`<|tool_call>...<tool_call|>`) and streams SSE responses. The trunk carries
the official Gemma 4 canonical Jinja template under `tokenizer.chat_template`.

MTP drafts on the server's serial lane whenever the drafter part is bound and
`--mtp-mode on` is passed; the caps declare it present, so auto mode leaves it
off. Temperature and tool use do not gate it. The drafter is copied to device
memory at MTP create. E4M3 full-layer rows and MTP arm together: the drafter
reads those rows through the same split FP8 attention, so the 128K lane costs
no extra drafter pass. `ds4 --serving-check` passes all 11 items with draft 2
and E4M3 rows on GB10 (-c 8192), including the lossless check; the decode
figures above are with drafting active.

## Performance

### At a glance

| Field | Value |
|---|---|
| Source | [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`; drafter from [`google/gemma-4-26B-A4B-it-assistant`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) at `6e5aaaf4c42b98394530b8fda2e95cadd65c151c` |
| Recipe | `gemma-4-26b-a4b-hvq` ([`recipe.json`](recipe.json)) |
| Size | 7.29 GiB in three GGUF parts; 12,225 tensors; release format 1 |
| Routed experts | 13-bit hVQ index (K=8192, 12-bit stream + 1-bit plane) into an E4M3FN book, one F16 gain per row, no residual; 1.6377 bits per weight |
| Context | **262,144 tokens**, the model's own; no RoPE scaling |
| Chat template | The official Gemma 4 canonical Jinja template, in the trunk under `tokenizer.chat_template` |
| Runtime | [ds4](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq) Gemma 4 family, CUDA only ([family page](https://github.com/JLFN/ds4-dfm-rs/blob/gemma4-hvq/docs/gemma4-vq.md)) |
| Drafter | `google/gemma-4-26B-A4B-it-assistant`, 48 tensors, Q4_K/BF16, 0.58 GiB; copied to device at MTP create |

### Measured envelope

| Host | Workload | Prefill | Decode |
|---|---|---:|---:|
| RTX 4070 SUPER 12 GiB | 2K-16K, MTP draft 2, BF16 rows | 2,446.61 | 87.36 |
| RTX 4070 SUPER 12 GiB | 2K-128K, MTP draft 2, E4M3 rows, FP8 gate/up | 2,784.41 | 80.64 |
| DGX Spark (GB10) | 2K-128K, MTP draft 2, BF16 rows | 1,540.02 | 44.30 |
| DGX Spark (GB10) | 2K-128K, MTP draft 2, E4M3 rows | 1,354.26 | 44.06 |
| DGX Spark (GB10) | 2K-16K, MTP draft 2, E4M3 rows | 1,554.92 | 52.80 |
| DGX Spark (GB10) | native 262,144 frontier, BF16 rows | 929.37 | not applicable |

Median of three run means; peaks and per-frontier rows are in
[Speed](#speed). The native frontier is prefill-only: a generated token would
need position 262,145.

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

![Gemma-4 26B A4B hVQ prefill and decode on one RTX 4070 SUPER](throughput.png)

Three fresh processes per frontier at commit `c9b9bacf` (branch
`gemma4-hvq-new`), one process and one whole prompt per frontier, no
`--ssd-streaming` flag, a 4,096 MiB device expert cache, MTP draft 2 and 128
greedy tokens. Decode peaks at **109.0 tok/s at 8K**; the median of the three
run means is **2,446.61 tok/s prefill / 87.36 tok/s decode**, the same lane
within run noise: the BF16 expert path is unchanged, and the FP8 gain is the
other chart. It was measured on one NVIDIA GeForce RTX 4070 SUPER 12,282 MiB,
driver 610.43.03, CUDA compiler 13.3.73, `sm_89`; SM clocks were not pinned.
The 8K run logs 1,996,343 cache hits against 3,337 misses, so the routed
experts are served from the card: 2.35 GiB of resident spans plus the 4 GiB
pool hold the 6.7 GB release.

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2K | 1,791.8 | 96.0 |
| 4K | 2,267.8 | 70.9 |
| 8K | 2,646.6 | 109.0 |
| 12K | 2,751.2 | 83.7 |
| 16K | 2,801.7 | 78.9 |

Every row prefills its whole prompt with zero reused tokens. The 4K decode dip
is draft acceptance on that continuation, not a kernel change. The bench lane
is bf16 full-layer KV; the server adds E4M3 full-layer rows and the FP8
gate/up for 128K with the 4,457 MiB pool and a 512-row chunk, where a warm
72,174-token prompt decodes 64.3 tok/s with draft 2. The native 262,144 is not
qualified on a 12 GiB card with the drafter; on one DGX Spark the whole
frontier prefills at 929.37 tok/s.

**128K lane, 2K–128K.** Running the shipped binary at commit `c9b9bacf` with
E4M3 full-layer rows, the FP8 gate/up, the 4,457 MiB pool and the 512-row
chunk through the whole sweep gives a median of three run means of
**2,784.41 prefill / 80.64 decode** tok/s, with decode **91.5 at 8K** and
**60.3 at 128K**, where prefill is 1,698.5. The 21 run rows and the host
receipt are in [throughput-fp8-128k.csv](throughput-fp8-128k.csv) and
[throughput-fp8-128k.meta.txt](throughput-fp8-128k.meta.txt). The E4M3 rows and the FP8
gate/up have no quality verdict yet: the family's paired long-context NLL and
top-1 gate is not recorded.

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV](throughput-fp8-128k.png)

On one DGX Spark / GB10 the whole release is resident and no `--ssd-streaming`
flag is used. The 2K–128K sweep, three fresh processes per frontier, gives a
median of three run means of **1,540.02 prefill / 44.30 decode** tok/s; decode
peaks at **62.4 at 8K** and reads **22.9 at 128K**, where prefill is 1,236.9.
Busy SM clocks held 2,190 MHz under the 300–2,200 MHz policy. Draft 6 is
faster at 8K (67.57) and slower at 32K (42.20), so the server runs draft 2.

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2K | 1,390.8 | 45.9 |
| 4K | 1,585.2 | 59.6 |
| 8K | 1,696.2 | 62.4 |
| 16K | 1,717.4 | 40.1 |
| 32K | 1,652.2 | 47.5 |
| 64K | 1,494.3 | 31.7 |
| 128K | 1,236.9 | 22.9 |

![Gemma-4 26B A4B hVQ prefill and decode on one DGX Spark](throughput-spark-128k.png)

### DGX Spark with E4M3 rows, 2K–128K

The same sweep with E4M3 full-layer rows, three fresh processes per frontier:
median of run means **1,354.26 prefill / 44.06 decode** tok/s, peaks of
**1,636.0 prefill at 8K** and **59.9 decode at 4K**, and **799.2 / 21.5 at
128K** ([record](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq/docs/benchmarks/gemma4-hvq-spark-fp8-128k-2026-11-29)).
The rows save 1.34 GB at 128K (1.98 against 3.32 GB) and cost prefill against
bf16 (128K 1,236.9), so the Spark serves bf16 rows and E4M3 remains the 12 GiB
enabler rather than a GB10 gain.

| Frontier | Prefill tok/s | Decode tok/s |
|---:|---:|---:|
| 2K | 1,387.0 | 53.4 |
| 4K | 1,570.3 | 59.9 |
| 8K | 1,636.0 | 43.7 |
| 16K | 1,572.7 | 52.7 |
| 32K | 1,396.7 | 43.2 |
| 64K | 1,122.1 | 33.8 |
| 128K | 799.2 | 21.5 |

![Gemma-4 26B A4B hVQ 2K-128K with E4M3 full-layer KV on one DGX Spark](throughput-spark-fp8-128k.png)

### DGX Spark at the native 262,144 frontier

The native context is `max_position_embeddings` = 262,144. One process
prefills exactly that many tokens, in 128 chunks of 2,048, and writes the
logits of the last row: **929.37 tok/s prefill** for 262,144 tokens, about
282 s, with the whole release, the drafter and the MTP weights resident in
121 GiB of unified memory and no expert pool. The engine plans a 6.41 GiB
session beside the 7.29 GiB release (KV 5.59 GiB, workspace 839.1 MiB), and
104.5 GiB was still available at the end of the run.

```
ctx_tokens,prefill_tokens,prefill_tps,gen_tokens,gen_tps,gen_tps_ss,first_token_sec,kvcache_bytes
262144,262144,929.37,0,0.00,0.00,0.0000,5999951924
```

The last row's distribution is sharp over the full 262,144-token vocabulary:
argmax 21793 at -1.59375, then -2.969, -3.203, -3.625, -4.219. That is the
[record](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq/docs/benchmarks/gemma4-hvq-spark-native-262k-2026-11-30),
with the CSV and the frontier receipt.

Generation is off in this record by design: a generated token does not fit
beside a 262,144-token prompt, because the window is exactly 262,144 and the
engine refuses a session whose context plus generation exceeds it. Decode at
this width is therefore unmeasured, and so is answer quality at the frontier.
Through the server at the same `-c 262144`, a 78,412-token prompt prefilled
cold at 1,456.7 tok/s and decoded 30.9 tok/s with draft 2.

## History

Where the GVQ1 format, the hVQ refit and this build come from, and who
they build on.

### Acknowledgments and sources

hVQ are based on Baekpica's work. The GVQ1 format, the 13-bit
codebook experts and the runtime this release is built on come from
[ds4-dfm-rs](https://github.com/Baekpica/ds4-dfm-rs) and
[baekpica.github.io](https://baekpica.github.io/). Thank you for starting hVQ
and for holding the quality bar that lets a 26B A4B model work at this size.

The runtime work in this release, which upstream has not accepted at the
time of writing, is a branch of that project:
[JLFN/ds4-dfm-rs, branch `gemma4-hvq`](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq),
with its draft pull requests
[Baekpica#163](https://github.com/Baekpica/ds4-dfm-rs/pull/163) and
[JLFN#9](https://github.com/JLFN/ds4-dfm-rs/pull/9). The hardware build
report for a 12 GiB card is
[Baekpica#164](https://github.com/Baekpica/ds4-dfm-rs/issues/164).

| Source | What it provides |
|---|---|
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | The BF16 checkpoint, tokenizer, config and the canonical Jinja chat template |
| [Baekpica/ds4-dfm-rs](https://github.com/Baekpica/ds4-dfm-rs) | The GVQ1 container, the 13-bit codebook expert format and the C/CUDA engine this release is built on |
| [baekpica.github.io](https://baekpica.github.io/) | Baekpica's write-ups of the hVQ method |
| [JLFN/ds4-dfm-rs `gemma4-hvq`](https://github.com/JLFN/ds4-dfm-rs/tree/gemma4-hvq) | The Gemma 4 family: recipe binding, the activation-weighted refit, the group prefill, MTP verify widths, the FP8 drafter read and the output protocol |
| [transformers](https://github.com/huggingface/transformers) at `cc1451df` | The reference Gemma 4 modeling and configuration used to check shapes and the chat template |
| `speed-bench/` records in that branch | Every rate in this card, each with its CSV, binary SHA-256, artifact hashes, host and clocks |

The GVQ1 container, the quantized expert kernels and the compressed-KV layout
are Baekpica's design; the refit that makes this release 13 bits per routed
weight, the prefill and verify-width kernels, and the native-width measurement
are this release's contribution, measured on one DGX Spark and one 12 GiB
RTX 4070 SUPER.

## Reference

File inventory, the known limits, and the license.

### Files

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
| `deploy-linux-x86_64-sm89/` | 12 GiB GeForce lane: x86-64 sm_89 `ds4-server`, launcher, requirements README, digests | 77 MB |
| `deploy-linux-aarch64-sm121/` | DGX Spark lane: aarch64 sm_121a `ds4-server`, launcher, requirements README, digests | 55 MB |
| `LICENSE` | Apache-2.0 | |

The Hub's GGUF panel parses one `.gguf` file at a time. Its "Model size" comes
from the BF16 embedding part (0.7B), not the 25.2B text model, and its variant
selector reads the filenames. The names here are the emitter's and
`release.json` depends on them; the release is the directory and `release.json`,
and the panel's selector is not the runtime. The hardware line is the viewer's
suggestion for the selected file, not a requirement; the release runs on a
12 GiB RTX 4070 SUPER, where the measured lane is 2K-128K and the server
qualifies 128K with a 4,457 MiB pool.

### Limits

- **No logits or held-out quality gate.** The release is measured in weight
  space and on H(t=1). It has no reference-forward probe, teacher-forced NLL,
  perplexity or benchmark. The 39.91 percent relL2 and 0.9170 cosine are not a
  logits verdict. The 12 GiB lane's FP8 gate/up adds its own E4M3 activation
  stage; its layer-0 GLU reads 2.1 percent relL2 against the BF16 arm and has
  no teacher-forced NLL/KL gate either, so `VQ_FP8=0` restores the BF16 arm.
- **The plain weight error is not the objective.** 39.91 percent relL2 and
  cosine 0.9170 are the plain weight-space numbers; the refit optimises the
  activation-weighted error, so relL2 alone reads the refit backwards. H(t=1)
  relMSE is 0.052932, 0.097841 and 0.098503 on layers 0, 15 and 29. No
  held-out or logits gate exists to say what that buys in model quality.
- **Zero-token experts are not refitted.** 4 to 6 experts per layer receive no
  routed tokens in the 131k calibration pass and fall back to the shrink floor
  (t_e 0.400 gate/up, 0.707 down). They are about 1.6 percent of the routed
  weights; their refit is not improved.
- **Qualified context is 16K in this bench and 128K in the server.** Measured
  on one 12 GiB card with E4M3 full-layer rows, a 4,457 MiB pool and a
  512-row chunk. On one DGX Spark the native 262,144 frontier is measured
  for prefill and the last-row distribution (929.37 tok/s); generation at that
  width does not fit the window and is unmeasured, and the 12 GiB card is not
  qualified past 128K with the drafter.
- **MTP runs and is the fast decode path.** Draft 2 is the record arm: 109.0
  tok/s at 8K on the 4070 SUPER against 63.47 plain (BF16 expert arm; the FP8
  gate/up lane reads 91.5 at 8K), and 62.87 against 38.58 on GB10. The drafter part is copied to device memory at MTP create and the
  server drafts on the serial lane; start it with `--mtp-mode on`. The runtime
  still declares the family's MTP support as `present` rather than `qualified`,
  so `--mtp-mode auto` leaves drafting off and the boot log prints
  `mtp_unverified`; that label is the conservative serving-caps declaration,
  not a statement that drafting is unavailable.
- **Speed is one serial text workload.** Full-prompt prefill with zero KV
  reuse, 128 greedy tokens per request, no clock pinning, no competing GPU
  job. It does not establish concurrent banks, partial prefix reuse with the
  drafter, disk KV, snapshots, other sidecars or long-context answer quality.
  It is not a matched cross-model comparison.
- **Text-only.** The vision tower is a sidecar part, inventoried and refused,
  never encoded; audio is declared but unbacked. The source checkpoint is
  image-text-to-text; this release is not.
- **Lossy.** The routed experts are compressed 6.59x against the BF16
  checkpoint (51,611,872,412 bytes to 7,828,661,376 bytes). The release is a
  quantization, not the original model.
- **The gain band note is expected.** The health check flags row gains 0.0053
  to 0.3799 outside its 0.5-2 band. The hVQ rows are normalised and their scale
  lives in the gain; this is not a defect.

### License

Apache-2.0, as the source model. The release includes a copy of the
Apache-2.0 license. Gemma is a trademark of Google; this is an unofficial
quantization, not a Google release.
