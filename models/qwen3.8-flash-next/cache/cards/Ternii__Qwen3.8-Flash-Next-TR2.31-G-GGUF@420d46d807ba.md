---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
language: [en]
datasets: [nvidia/OpenCodeInstruct, EleutherAI/hendrycks_math, openai/gsm8k, OpenAssistant/oasst2]
tags: [tr-quantisation, qwen, qwen3.8, moe, trit, ternary, quantized, gguf, llama.cpp, apple-silicon, macbook, metal, macos, 16gb]
inference: false
---

# Qwen3.8-Flash-Next TR2.31-G (GGUF) — from a 16 GB MacBook Air to a 128 GB Mac

**Qwen3.8-Flash-Next at about 73 tokens/s on a 128 GB M5 Max, and about 12 tokens/s on a 16 GB MacBook Air.** Same file, same one-line installer: on 128 GB Macs the whole model sits in memory and a small extra file drafts the next token with Qwen's own multi-token-prediction layer ([below](#macs-with-128-gb-and-the-dgx-spark-the-whole-model-in-memory)). This is Qwen's 180B MoE model (this file holds 177B: the 4B multi-token-prediction head
is left out; 6B active per token) translated with TR Quantisation: the routed experts at 2 trits
(9 levels), the other linear layers at 3 trits (27 levels), one 16-bit scale per group of 128 weights; the n-gram embedding table
rounded to 3-trit values and stored exactly in a Q5_0 container; hyper-connection weights at 8 bits. 89.8 GB on disk; the experts
stay on the SSD and a fixed cache in memory holds the busy ones. No retraining. **It needs our patched llama.cpp**
(release `llama.cpp-tr-b11721-r3` or later): the tensor types `TQ9_128` / `TQ27_128` do not exist in upstream llama.cpp, so stock builds, LM Studio
and Ollama cannot load it. [r4](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r4) adds a Linux arm64 build with CUDA for the DGX Spark;
there the tensor-core prompt path changes outputs, with GSM8K level (92.80 vs 93.25 with `GGML_CUDA_TQ_MM=0`, n = 1,319, not significant). [r5](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r5) makes that path about 3 % faster, with the same GSM8K score (92.80). [r6](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r6) also stops the 16 GB / SSD expert-cache mode aborting when a larger `-ub` is requested (for example by Ollama; the micro-batch is lowered to the limit, with byte-identical output to `-ub` at the limit) and stops `llama-bench` aborting in that mode (no output change), and decodes 9 % faster on the DGX Spark (33.5 → 36.5 tokens/s, same output) and reads prompts 5 % faster (826 → 864 tokens/s at 2,048 tokens) with a new prompt path that changes outputs; GSM8K 92.87 vs 92.80, not significant (`GGML_CUDA_TQ_MM_V2=1` gives r5's path back). The one-line installer now uses
[r7](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r7): on the 16 GB MacBook Air it gives this file the same output as r4
(top-8 log-probabilities bit-identical on five prompts of 12 to 4,180 tokens; 64 of 64 answers word-for-word the same) at the same speed
(×0.99, range ×0.94–1.02, four interleaved passes; 12.0 tokens/s in the clean-install test). With the whole model in memory (128 GB Macs) r7 decodes
16 % faster than r4 with the same output (top-8 log-probabilities bit-identical; 64 of 64 answers the same). Since 2026-11-28 the installer uses
[r8](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r8), which adds two expert-cache settings that it turns on
below 48 GB. They change nothing in the output (top-8 log-probabilities bit-identical to r7, also on the 4,180-token prompt). On the 16 GB
MacBook Air, decode is ×1.03 and prompts of 2,048 tokens read about 1.5× faster ([below](#speed-macbook-air-m5-16-gb)); 12.6 tokens/s in
the clean-install test, with all 16 answers word-for-word the same as r7's. The installer now uses
[r9](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r9), which also reads ahead the experts the predictor expects
for prompts of 64 to 1,023 tokens: on the 16 GB MacBook Air, 512-token prompts read at 95 instead of 75 tokens/s and 1,024-token prompts at
170 instead of 113, with the same output (top-8 log-probabilities bit-identical to r8; 16 of 16 answers the same; 12.8 tokens/s in the
clean-install test). Since [r10](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r10) the installer's Metal decode needs fewer GPU barriers and dispatches per token, with the same output
(top-8 log-probabilities, answers and draft counts identical to r9). On a 128 GB M5 Max with the installer's settings it decodes ×1.03 faster
(73.9 → 75.9 tokens/s) and ×1.14 without drafting ([below](#macs-with-128-gb-and-the-dgx-spark-the-whole-model-in-memory)); on the 16 GB MacBook Air ×1.01.
The installer now uses [r11](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r11), which below 48 GB also sets `LLAMA_MOE_SSD_OVERLAP=1` (below), with the same output as r10. [r12](https://github.com/ternii-ai/tritq-vllm/releases/tag/llama.cpp-tr-b11721-r12) changes only CUDA: on the DGX Spark prompts read faster
(2,048 tokens: 891 → 1,327 tokens/s at `-ub 2048`, ×1.49; ×1.36 at the default `-ub 512`) with the same output as r11 ([below](#macs-with-128-gb-and-the-dgx-spark-the-whole-model-in-memory));
the macOS binaries are unchanged, so the installer stays on r11.

**Measured on a real 16 GB Mac:** MacBook Air, Apple M5, 16 GB, macOS, on mains power, nothing else open. Speed and accuracy figures
below; an independent re-test on the same machine reproduced them.

- Base model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `de4b8e4d`), Qwen Community License
  1.0, by the Qwen team. Built from Qwen's BF16 weights; not derived from any NVIDIA checkpoint.
- Same calibration and the same non-expert tensors as [Qwen3.8-Flash-Next-TR3-G-GGUF](https://huggingface.co/Ternii/Qwen3.8-Flash-Next-TR3-G-GGUF)
  (1,080 of 1,224 tensors byte-identical); only the 144 routed-expert tensors differ (2 trits instead of 3). Sparse attention on
  (`compress_ratios` 4 on the 12 full-attention layers), as in that repo's 2026-11-13 shard 1.
- `Qwen3.8-Flash-Next-TR2.31-G.trpw` (115 MiB): a small learned predictor that the runtime uses to read the next layer's experts from
  the SSD early. It never changes the output (byte-identical text with it on or off); it only makes decode faster. Keep it next to the
  shards; without it the runtime falls back to the model's router for read-ahead and decode is about 5 % slower (measured with 10 experts).
- Runtime: patch series on ggml-org/llama.cpp @ff5a233, [github.com/ternii-ai/tritq-vllm/tree/main/runtime/llama.cpp](https://github.com/ternii-ai/tritq-vllm/tree/main/runtime/llama.cpp)
  (patch 0007 = the 16 GB defaults). Metal (Apple silicon) only for this file.
- Text model only (no vision encoder). Qwen's multi-token-prediction layer is a separate optional file, `Qwen3.8-Flash-Next-TR2.31-G-MTP-Q4_K_M.gguf`
  (2.7 GB; the layer at Q4_K with this model's embedding and output head), used for drafting on 128 GB Macs and the DGX Spark.
- Name: TR2.31-G = TR Quantisation, 2.31 trits per weight on average over the 176.2B translated weights (experts 120.8B at 2 trits;
  other linear layers 4.2B and the 51.2B n-gram table at 3), codes calibrated with GPTQ (-G).
- Publisher: Wai Chung.

## Quick start: one line

Open Terminal and paste:

```bash
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen38-16gb.sh | bash
```

It checks the Mac (Apple silicon, macOS 13.3+, 16 GB+, free disk), downloads the ready-built llama.cpp-tr and this model (about 75 GB packed, 90 GB once unpacked; [below](#smaller-download-75-gb))
into `~/qwen38-tr`, checks every file's SHA-256, starts a local chat server and opens it in the browser. Run the same line again to
restart; finished downloads are kept and interrupted ones resume. Read the script first if you like:
[`mac/qwen38-16gb.sh`](https://github.com/ternii-ai/tritq-vllm/blob/main/mac/qwen38-16gb.sh). Everything runs on the Mac; nothing is
sent anywhere.

Below 48 GB the installer uses a 32k context by default (`TR_CTX` changes it, up to 262144). It reads prompts in batches of 2,048 tokens
and makes the expert cache smaller as the context grows (6,600 MiB at 32k, 5,950 at 64k, 4,750 at 128k), so that every layer stays on
the GPU. Measured on the MacBook Air M5 16 GB with 9k-23k-token prompts (before r8): at 32k, prompts read at 118-123 tokens/s and decode runs at
10.9-11.8 tokens/s (13.4 GB wired); at 128k, a 64k-token prompt reads at 113 tokens/s and decodes at 6.8 tokens/s.
Since r8 the installer also sets `LLAMA_MOE_SLRU=0.7` (a segmented cache: experts that were used again are kept longer) and
`LLAMA_MOE_PF_ALL=1024` (while the GPU reads a prompt batch of 1,024 tokens or more through one layer, the next layer's missing experts
are read from the SSD). Both are exact, and the memory use is the same. On the MacBook Air: decode ×1.03, 2,048-token prompts 152 → 234 tokens/s,
a 4,180-token prompt 33.4 → 24.0 s. Long prompts at 9k-23k tokens have not been re-measured with r8.
Since r9 it also sets `LLAMA_MOE_PF_PRED=64`: for prompt batches of 64 to 1,023 tokens (below `LLAMA_MOE_PF_ALL`), the experts the learned
predictor expects in the next layer are read from the SSD while the GPU runs this one. Exact as well; MacBook Air, r9 vs r8 in the same session
(4 interleaved passes × 2): 512-token prompts 75 → 95 tokens/s (time ×0.79), 1,024-token prompts 113 → 170 tokens/s (time ×0.67); 2,048 tokens
and up and decode unchanged. Contexts above 32k have not been measured with it.
Since r11 it also sets `LLAMA_MOE_SSD_OVERLAP=1`: the experts a token needs are read without waiting for the read-ahead still in flight.
Exact as well (top-8 log-probabilities bit-identical to r10, every cache decision the same); MacBook Air, the installer's settings with its
n-gram drafting, 4 runs per setting, each after an 8-minute rest: decode ×1.027 (12.71 → 13.05 tokens/s), prompts level.

### Smaller download (75 GB)

The eight GGUF files are also published packed, losslessly, in [`packed/`](https://huggingface.co/Ternii/Qwen3.8-Flash-Next-TR2.31-G-GGUF/tree/main/packed): **75.1 GB to download instead of 89.8 GB**.
A small tool, `tr-expand`, unpacks each file into the same GGUF, byte for byte, and checks it against the SHA-256 listed for that
GGUF here. The one-line setup above does this automatically (unpacked size on disk: the usual 90 GB), and downloads the plain GGUF
for any file where a step fails. `TR_PACKED=0` downloads the plain files instead.

Unpacking and checking all eight files takes about 1.4 minutes on a MacBook Pro M5 Max and about 2 minutes on a 16 GB MacBook Air M5
(download time not included), and needs at most the eight finished files plus 1.9 GB of disk while it runs. The unpacked model is
the same file as the plain download, so speed and answers are the same.

| | unpack + check, all 8 files |
|---|---|
| MacBook Pro M5 Max | 83 s |
| MacBook Air M5, 16 GB | 123 s |

## Quick start: by hand

```bash
curl -LO https://github.com/ternii-ai/tritq-vllm/releases/download/llama.cpp-tr-b11721-r11/llama.cpp-tr-macos-arm64.tar.gz
tar xzf llama.cpp-tr-macos-arm64.tar.gz && cd llama.cpp-tr-macos-arm64
hf download Ternii/Qwen3.8-Flash-Next-TR2.31-G-GGUF --local-dir qwen38
caffeinate -ims env LLAMA_MOE_SSD=1 LLAMA_MOE_CACHE_MIB=6750 LLAMA_MOE_CACHE_MAX_BATCH=512 LLAMA_MOE_ASYNC=1 \
  GGML_SCHED_COPY_CB_FIRST=1 GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1 \
  ./llama-server -m qwen38/Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf -c 4096 -fa on --jinja -np 1 --cache-ram 0 --reasoning off
# then open http://127.0.0.1:8080
```

- `caffeinate -ims` matters: without a power assertion the base M5's GPU clocks down while it waits for the SSD and decode is much
  slower.
- With `LLAMA_MOE_SSD=1` the runtime uses **8 routed experts per token** instead of the model's 10 (measured accuracy-neutral, below)
  and loads the `.trpw` next to the first shard. `LLAMA_MOE_EXPERTS=0` keeps the model's 10; `LLAMA_MOE_PRED_W=` (empty) turns the
  predictor off.
- **Bigger cache, optional:** add `-fit off` and set `LLAMA_MOE_CACHE_MIB=8100` for about 5 % more speed. It leaves under 1 GB free on
  a 16 GB Mac, so only with nothing else open.
- r8 adds two optional switches for this mode: `LLAMA_MOE_SLRU=0.7` (decode ×1.03) and `LLAMA_MOE_PF_ALL=1024` (prompts of 1,024 tokens or
  more read faster; useful only with `-ub 2048 -b 2048 LLAMA_MOE_CACHE_MAX_BATCH=2048`, as in the installer). The output is the same with or without them.
  r9 adds `LLAMA_MOE_PF_PRED=64` (prompts of 64 to 1,023 tokens read faster; same output). r11 adds `LLAMA_MOE_SSD_OVERLAP=1` (decode
  ×1.027 with the installer's settings; same output).
- `--reasoning off` gives direct answers; drop it to let the model think first (much longer replies at the same tokens/s).
- **No MTP drafting on 16 GB.** We built a draft file from Qwen's multi-token-prediction layer (as for the 35B) and measured it on the
  MacBook Air: it is **slower here**, ×0.90 of n-gram drafting alone with 1 draft token and ×0.51 with 2, although 79 % of single draft
  tokens are accepted. Each check is a two-token step that reads the second token's experts from the SSD while the GPU waits (the
  read-ahead only covers one-token steps), and the draft also takes about 1.4 GB of GPU memory from the expert cache. The installer
  keeps n-gram drafting only on Macs below 128 GB. With the whole model in memory MTP does pay (next section).
- **128 GB and larger Macs:** the installer loads the whole model into memory, uses all 10 experts and turns on MTP drafting
  (`TR_MTP=0` turns it off and skips the 2.7 GB download); measured below. **48–127 GB Macs:** the installer keeps the experts on the
  SSD behind a larger cache (22,000 MiB at 48 GB, 35,000 MiB at 64 GB+, all 10 experts, no MTP); these sizes have not been measured on real 48 or 64 GB Macs (the same settings run on a 128 GB Mac gave
  the same answers under ollama-tr as under llama-server).

## Macs with 128 GB and the DGX Spark: the whole model in memory

MacBook Pro M5 Max 128 GB, release r7 (r8 and r9 change only the SSD expert cache and give the same output here; r10 is faster with the same output: see below the table; r11, which the installer now uses, changes only the SSD expert cache), the one-line installer's 128 GB settings (whole model in memory, all 10 experts, 32k context,
`-ub 2048`), one user, thinking off; 16 prompts (maths, code edits, chat, a document, prose up to 1,024 tokens); decode tokens/s =
tokens ÷ server decode time over all 16 prompts; passes interleaved on a quiet Mac.

| configuration | decode tokens/s | note |
|---|---|---|
| **one-line installer, r7, n-gram + MTP drafting** (MTP Q4_K, 1 draft token) | **about 73** (72.7 / 74.2) | 2 passes |
| r7, n-gram drafting only (`TR_MTP=0`) | about 61 (58.7–61.4) | 6 runs |
| r4 (the previous installer), n-gram drafting only | about 52 (51.0–52.5) | 4 passes |
| r7, no drafting, `llama-bench tg128` | 60.1 (r4: 52.3) | 4 passes |

- **r7 vs r4: ×1.16** (×1.15–1.20) with the same output; most of it is patch 0022 (the next token's GPU commands are prepared while
  the current one runs), which is off in the 16 GB SSD mode.
- **MTP: ×1.23** over n-gram drafting alone (×1.19–1.26); maths ×1.38, documents ×1.31, code edits ×1.14, chat and prose ×1.21.
  80 % of draft tokens are accepted. 2 draft tokens are about 1.5 % faster on this Mac (inside the run-to-run range) but 9 % slower on
  the DGX Spark, so the installer uses 1.
- Prompts: about 1,030 tokens/s at 512 tokens (`llama-bench pp512`, r4 = r7). Memory: 60–62 GB wired, 63–65 GB with MTP; no swap.
- **r10 vs r9** (same Mac, 2026-12-01, 4 interleaved passes, 16 of 16 answers and draft counts the same in every pass): with the installer's
  n-gram + MTP drafting **×1.03** (×1.02–1.05), 73.9 → 75.9 tokens/s; without drafting ×1.14 (2 passes), 54.6 → 62.2. r10's Metal changes
  are on by default; on 128 GB Macs the installer also sets `LLAMA_SAMPLER_FAST_GREEDY=1 GGML_METAL_SYNC_SPIN=1 GGML_METAL_TRUST_SCHED=1`
  (timing only: the greedy token is taken straight from the logits, the CPU polls the GPU instead of sleeping, an unchanged command buffer
  is reused without the full re-check; `TR_FAST=0` turns them off). They are not set below 128 GB: on the 16 GB MacBook Air they made it slower.

**DGX Spark** (GB10, CUDA, r7, `-ngl 99 -fit off`, same prompts and settings, 2 passes): **about 49 tokens/s with n-gram + MTP**
(48.7 / 49.6) vs about 41 with n-gram alone (41.1 / 40.7), ×1.20; `llama-bench tg128` 36.5 (r7 = r6, same output). Prompt reading
is about 10 % slower with MTP on short prompts.
Since r12 the DGX Spark reads prompts faster with the same output: the CUDA expert mat-mat reads each expert's weights once per
48 tokens instead of 8 (`GGML_CUDA_TQ_MM_ID_NT=1` gives r11's path). `llama-bench` pp2048, r11 → r12: 891 → 1,327 tokens/s at `-ub 2048`
(×1.49, interleaved repeat, `-r 5`), ×1.36 at `-ub 512`; `tg128` unchanged (~36.5). Full logits at every prompt position and 16 greedy
steps are bit-identical to r11 (one position of a 4k-token prompt changes from run to run with either setting).

By hand (128 GB Mac; add the MTP file next to the shards):

```bash
hf download Ternii/Qwen3.8-Flash-Next-TR2.31-G-GGUF --local-dir qwen38
caffeinate -ims env GGML_METAL_TQD_MM=1 GGML_SCHED_COPY_CB_FIRST=1 GGML_METAL_OPT_GDNPREP=1 GGML_METAL_OPT_NGATED=1 GGML_TQ_NO_REPACK=1 \
  LLAMA_SAMPLER_FAST_GREEDY=1 GGML_METAL_SYNC_SPIN=1 GGML_METAL_TRUST_SCHED=1 \
  ./llama-server -m qwen38/Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf -c 32768 -fa on --jinja -np 1 --cache-ram 0 -fit off \
  --reasoning off --spec-type ngram-mod,draft-mtp -md qwen38/Qwen3.8-Flash-Next-TR2.31-G-MTP-Q4_K_M.gguf --spec-draft-n-max 1 \
  -ub 2048 -b 2048
```

**Accuracy with MTP drafting.** Drafting changes the text a little (the full model checks drafts in batches, which moves near-ties);
the scores stay level. Greedy, thinking off, paired exact McNemar, Holm-corrected:

| | no drafting | n-gram + MTP | lost / gained | p |
|---|---|---|---|---|
| M5 Max: GSM8K first 200 | 91.50 | 91.00 | 1 / 0 | 1.00 |
| M5 Max: HumanEval+ (base / base+plus) | 93.90 / 91.46 | 94.51 / 92.68 | 0 / 1, 0 / 2 | 1.00 |
| DGX Spark: GSM8K 1,319 | 93.18 | 93.18 | 7 / 7 | 1.00 |
| DGX Spark: HumanEval+ (base / base+plus) | 95.12 / 93.29 | 95.73 / 93.90 | 0 / 1, 0 / 1 | 1.00 |
| DGX Spark: MBPP+ (base / base+plus) | 91.53 / 78.04 | 91.27 / 79.10 | 3 / 2, 1 / 5 | 1.00 / 0.22 |
| DGX Spark: MGSM, 11 languages, 2,750 | 88.04 | 88.22 | 24 / 29 | 0.58 |

On the Mac 182 of 200 maths answers and 134 of 164 code answers are word-for-word the same; CUDA's batched check changes more text.

## Speed (MacBook Air M5, 16 GB)

Quick-start settings (cache 6,750 MiB, 4k context, one user, thinking off), decode tokens/s, server-side median over chat prompts
(GSM8K and general writing / code / explanation prompts, up to 512 tokens each), 180 s idle before each run.

| configuration | decode tokens/s | note |
|---|---|---|
| **this file, release defaults** (8 experts, learned predictor) | **about 12** (11.9–12.6) | 6 runs over two days, ours and an independent re-test |
| same, bigger cache (`-fit off`, 8,100 MiB) | 12.6–13.1 | 5 runs |
| one-line installer, r7 (32k context, cache 6,600 MiB, n-gram drafting), 16 mixed prompts up to 1,024 tokens | 11.3–11.7 (r4: 11.4–12.4) | 4 interleaved passes, 2026-11-27 |
| same with r8's `LLAMA_MOE_SLRU=0.7` (the installer since r8) | 11.9–12.1 (r7 in the same passes: 11.5–11.7), ×1.03 | 4 interleaved passes, 2026-11-28; 64 of 64 answers the same |
| same, 9,709-token prompt at `-c 16384` | 12.6 | one run; prefill 75 tokens/s |
| this file, model's 10 experts, router read-ahead | 9.7–10.1 | 3 runs |
| [TR3-G](https://huggingface.co/Ternii/Qwen3.8-Flash-Next-TR3-G-GGUF) with release r2 (no read-ahead) | 3.6 | same Mac, 11-10 |

- **Prompt processing is slow**: about 75–78 tokens/s on long prompts at the quick-start settings (`-ub 512`; a 4,000-token document
  takes close to a minute before the first answer token). The installer's settings (`-ub 2048`, plus r8's `LLAMA_MOE_PF_ALL=1024`) read
  2,048-token prompts at about 234 tokens/s; with r9's `LLAMA_MOE_PF_PRED=64`, 512-token prompts at about 95 and 1,024-token prompts at about 170.
- Memory: wired memory up to 12.9 GB with the defaults at 4k context (at least 1.1 GB left free); 14.2–14.3 GB with the bigger cache.
- The SSD does most of the work: about 255–265 MB is read per token; about 86 % of expert reads hit the cache.

## Accuracy

Greedy, thinking off; paired exact McNemar tests (lost / gained items, p).

**8 experts (the default here) vs the model's 10**, this file, CUDA (DGX Spark), llama-server with 4 slots; GSM8K first 400, HumanEval 164,
MBPP sanitized 257, IFEval 541 (prompt-level strict):

| | GSM8K | HumanEval | MBPP | IFEval |
|---|---|---|---|---|
| 8 experts | 96.5 | 95.1 | 91.1 | 66.0 |
| 10 experts | 95.0 | 95.7 | 91.1 | 65.8 |
| 8 vs 10 | 2 / 8, p 0.11 | 1 / 0, p 1.00 | 3 / 3, p 1.00 | 15 / 16, p 1.00 |

On the Mac (Metal), 8 vs 10 experts on 120 further GSM8K items: 92 / 120 both.

**This file vs the original and vs TR3-G** (10 experts; Metal on the 16 GB MacBook Air for this file and TR3-G; original Q8_0 on
CUDA in an earlier session):

| | GSM8K 400 | HumanEval | MBPP | |
|---|---|---|---|---|
| this file (Metal) | 95.5 | 95.1 | 89.9 | |
| TR3-G (Metal) | 95.25 | 96.34 | 90.27 | this file vs TR3-G pooled 15 / 13, p 0.85 |
| original (Q8_0) | 96.50 | 96.34 | 91.83 | this file vs original pooled 18 / 7, p 0.043 |

- **Level with TR3-G on the Mac.** Against the original the pooled loss is about one point and nominally significant (uncorrected);
  TR3-G on the Mac shows the same against the original (13 / 4, p ≈ 0.049), so most of it is Metal-vs-CUDA arithmetic, not the 2-trit
  experts.
- **At the token level the 2-trit experts do cost something:** WikiText-2 perplexity on the Mac (100 × 512 tokens) 3.69 vs 3.41 for
  TR3-G (+8 %). The task benchmarks above do not show it.
- 8 experts change the text (only 4–59 % of answers, depending on the set, are word-for-word the same as with 10) but not the scores.
- Not measured: multilingual tasks, long-context accuracy, thinking mode, and HumanEval / MBPP / IFEval with 8 experts on Metal.

## Ollama (unofficial build)

Stock Ollama cannot load this file. **ollama-tr** can: it is an unofficial build of Ollama, not made, endorsed or supported by Ollama.

```bash
# Mac (macOS 14+; tested on a 16 GB MacBook Air and a 128 GB Mac): the one-line installer in Ollama mode; model olm-qwen3.8-flash-next-tr2.31-g
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/mac/qwen38-16gb.sh | TR_OLLAMA=1 bash
# DGX Spark
curl -fsSL https://raw.githubusercontent.com/ternii-ai/tritq-vllm/main/linux/ollama-tr-spark.sh | TR_MODEL=180b bash
```

- It serves the Ollama API on port 11435 and keeps its files in ~/.ollama-tr, beside a normal Ollama, which it does not touch.
- It gives the same replies as llama.cpp-tr with the same settings.
- n-gram drafting is included, and MTP drafting with this repo's MTP head on the DGX Spark and on 128 GB Macs.
- Ollama's own library models are not the target: keep a normal Ollama for those.

Details: [runtime/ollama](https://github.com/ternii-ai/tritq-vllm/tree/main/runtime/ollama).

## Limitations

- **Experimental**, single sequence (`-np 1`), measured at 4k context (one 16k run). Concurrency and cancelled requests are untested.
- **Two Macs measured**: MacBook Air M5 16 GB and MacBook Pro M5 Max 128 GB (plus one DGX Spark). Other chips and SSDs will differ;
  older or slower SSDs will be slower. 48–127 GB Macs have not been measured.
- Close other large apps: the model uses about 13 GB of the 16 (about 65 GB of 128 in the in-memory mode with MTP).
- **Needs the patched llama.cpp** (`llama.cpp-tr-b11721-r3` or later for the 8-expert default and the predictor; earlier releases load the file but run
  at about a third of the speed).
- Not the vLLM recipe (TR2.57-G); its benchmarks against NVIDIA's NVFP4 do not apply to this file.
- Same safety properties and limitations as the base model; no additional alignment or filtering was applied.

## Licence (Qwen Community License 1.0)

Derived from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (revision `de4b8e4d`, Copyright (c) 2026 Qwen)
and distributed under the **Qwen Community License 1.0** (`LICENSE`, unmodified; changes in `NOTICE`). Two conditions pass to you:
(1) above 100,000,000 monthly active users or US$20,000,000 monthly revenue, the model name must be displayed prominently in the
product's user interface; (2) if you or your affiliates run a Model-as-a-Service or AI Work Assistant business (as defined in the
licence), you need a separate licence from Qwen before commercial use. Questions: model-business@notice.qwencloud.com. Built from
Qwen's BF16 weights; not derived from any NVIDIA checkpoint. Modified by Wai Chung; no training was performed. Calibration prompts were
drawn from NVIDIA's OpenCodeInstruct (CC BY 4.0), the MATH and GSM8K training sets (MIT) and OpenAssistant oasst2 (Apache-2.0); see
`NOTICE`. Not an official Qwen release; not endorsed by Alibaba Cloud.

**Trademarks.** Qwen is a trademark of Alibaba Cloud / Alibaba Group. Mac, MacBook Air and Metal are trademarks of Apple Inc.,
registered in the U.S. and other countries and regions. NVIDIA and CUDA are trademarks and/or registered trademarks of NVIDIA
Corporation in the U.S. and other countries. Used only to identify the products we run on or compare with. This project is independent
and is not affiliated with, sponsored or endorsed by Alibaba, Apple, NVIDIA or Hugging Face.

## Contact

hello@ternii.com (questions, bug reports, licence and takedown requests).

## Files and checksums

8 shards, 89,777,601,088 bytes in total, plus the predictor `.trpw` (120,680,652 bytes) and the optional MTP draft file. Shard 2 holds the n-gram table.

| file | size (bytes) | sha256 |
|---|---|---|
| `Qwen3.8-Flash-Next-TR2.31-G-00001-of-00008.gguf` | 2,276,151,520 | `c05ce4861f626550581bc45d587a7f23b3e4d1124d3a3466081e6e756938f124` |
| `Qwen3.8-Flash-Next-TR2.31-G-00002-of-00008.gguf` | 35,200,169,152 | `3a542dae48de68e443f2830cd081148a8298498bce178d614f33ae216e4a9022` |
| `Qwen3.8-Flash-Next-TR2.31-G-00003-of-00008.gguf` | 9,712,996,704 | `f2b7e7dbed9990754ad980f6d63a948e2a29b5d5f902e0ca257c2762c833a8c5` |
| `Qwen3.8-Flash-Next-TR2.31-G-00004-of-00008.gguf` | 9,724,274,016 | `55ccb38251247de3ba3e59a514ff65147928b32cb422dacd56504c196f0d55e8` |
| `Qwen3.8-Flash-Next-TR2.31-G-00005-of-00008.gguf` | 9,719,729,728 | `82ed8c32ca773b3e0da3304193a6dca15836435bf48d456bfccc679119906eb7` |
| `Qwen3.8-Flash-Next-TR2.31-G-00006-of-00008.gguf` | 9,665,151,104 | `5e33924c0f22e192dc1168bb96e25878517cda244b78117e3f1542cd25a73c91` |
| `Qwen3.8-Flash-Next-TR2.31-G-00007-of-00008.gguf` | 9,687,572,416 | `29236756f165e5159f2443b5ecab2af1d5fc7292babb19626135da2b1615a740` |
| `Qwen3.8-Flash-Next-TR2.31-G-00008-of-00008.gguf` | 3,791,556,448 | `84a0cdc9a06010aedacd2801c1183e65ac128e85d10e09623ef31f577e0290bf` |
| `Qwen3.8-Flash-Next-TR2.31-G.trpw` | 120,680,652 | `79cc1c8258622362688196b1832bd352339d4c3b51e152126888a23aaa866ddf` |
| `Qwen3.8-Flash-Next-TR2.31-G-MTP-Q4_K_M.gguf` (optional, 128 GB Macs / DGX Spark) | 2,701,776,192 | `d37fb5f2086f7dce3ebf17faffd17feb08846c0acc7f030660fc105b8ab07d94` |
| `SHA256SUMS` | | all of the above, for `shasum -a 256 -c SHA256SUMS` |

Check a download with `shasum -a 256` on each file.
