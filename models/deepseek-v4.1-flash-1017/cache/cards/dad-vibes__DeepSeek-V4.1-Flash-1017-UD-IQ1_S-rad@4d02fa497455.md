---
license: mit
license_link: LICENSE
library_name: radiance
pipeline_tag: text-generation
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
tags:
- radiance
- rocm
- amd
- rdna4
- deepseek
- deepseek-v4.1
- moe
- tp4
- iq1_s
- iq2_xxs
- q6_k
- q5_k
- q8_0
- iq4_nl
- imatrix
- speculative-decoding
- dspark
---

# DeepSeek-V4.1-Flash-1017, UD-IQ1_S + DSpark (q8_0) — radiance container

Stock [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) at
[Unsloth's](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) UD-IQ1_S quantisation mix, as a
single `.rad` container for the [radiance](https://codeberg.org/StillDeadcode/radiance) inference engine
(AMD RDNA4, ROCm). It carries the release's own DSpark speculative drafter, with the drafter's routed
experts re-quantised from MXFP4 to q8_0 so that radiance **2.4.1** can serve it.

This is the base model of Baseline 2 in
[Radiance Looper](https://github.com/adamczhang/Radiance-Looper).

It is not an abliterated or otherwise edited model: the weights are what a stock conversion of the
official release gives (see [How this file was made](#how-this-file-was-made)).

| | |
|---|---|
| Container | `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad` — **257.85 GiB** (276,864,962,560 bytes), sha256 `ca919496c90b2011bf867130225c578ca78fdad85a1f50875a6ee2759f6ba5ee`, 32,701 weights |
| Files here | the container in 26 parts, `.part-00` … `.part-24` at 10 GiB each and `.part-25` at 7.85 GiB (the Hub takes files up to 50 GB; smaller parts upload and resume more easily), plus the paired weight sidecar |
| Sidecar | `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.sidecar-dlw-q8_0.rad` — 602,046,464 bytes, sha256 `d1edb33ddcb7ea7d4c5d6b6920885d07ba17df1480b2d0e68ecefa1218c54743`; q8_0 copies of 43 of the drafter's dense weights. It is bound to this container's exact size and does not load with any other file |
| Base | DeepSeek-V4.1-Flash-1017 @ `1bae0e10` (fp8 weights, fp4 routed experts; MIT) |
| Quantisation | Unsloth's UD-IQ1_S mix (radiance recipe `deepseek41-ud-iq1s.recipe`) with Unsloth's imatrix: routed experts `iq1_s`/`iq2_xxs`, attention and shared experts `q6_K`/`q5_K`/`q8_0`, the Engram table `iq4_nl`, norms f32 |
| Drafter | the release's DSpark head (`blk.40-42`), routed experts **q8_0** (converted from the release's MXFP4), other weights bf16 in the container and q8_0 in the sidecar |
| Vision | none (text only); the metadata keeps `vision_config` without `patch_size` |
| Chat template | DeepSeek-V4.1's, embedded (18,177 bytes) |
| Engine | radiance **2.4.1** (`fe12b49a`), stock, no patches |
| Needs | four 32 GB RDNA4 cards (tested on Radeon AI PRO R9700, gfx1201), about 32 GiB of free host RAM for the pinned expert pool, and the container on NVMe (the 103 GiB Engram table is read from disk) |
| Measured (this machine) | 4× R9700, TP4: one stream **79.6 tok/s** decode with DSpark (70.0 without), eight streams **208.4 tok/s** aggregate |

## Files and reassembly

| File | Bytes | sha256 |
|---|---|---|
| `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad.part-00` … `.part-24` (25 files) | 10,737,418,240 each (10 GiB) | see `SHA256SUMS` |
| `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad.part-25` | 8,429,506,560 (7.85 GiB) | see `SHA256SUMS` |
| `deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.sidecar-dlw-q8_0.rad` | 602,046,464 | `d1edb33ddcb7ea7d4c5d6b6920885d07ba17df1480b2d0e68ecefa1218c54743` |
| `LICENSE` | 1,084 | DeepSeek's MIT licence, from the release |

`SHA256SUMS` lists every part, the sidecar and the reassembled container. The join needs about 260 GiB of
free disk beyond the download (or delete each part as you go):

```sh
hf download dad-vibes/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-rad --local-dir ds41-ud-iq1s
cd ds41-ud-iq1s
sha256sum -c SHA256SUMS --ignore-missing          # parts and sidecar
cat deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad.part-?? \
  > deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad
sha256sum deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad
# ca919496c90b2011bf867130225c578ca78fdad85a1f50875a6ee2759f6ba5ee
```

Keep the sidecar's file name next to the container; the serve config below names it.

## Quantisation

Per-tensor mix, not one global type. Sizes are from `rad-info -v` on this container (as stored by radiance,
so the bits per weight include radiance's own block layout).

| Component | Quantiser | Bits/weight | Size | Tensors |
|---|---|---|---|---|
| Token embedding (`token_embd`) | q6_K | ≈6.56 | 0.51 GiB | 1 |
| Engram table (`per_layer_token_embd`) | iq4_nl | ≈4.50 | 103.00 GiB | 1 |
| Routed experts — gate_up | iq1_s (34 layers), iq2_xxs (6 layers) | ≈2.07 / 2.22 | 88.25 GiB | 15,360 |
| Routed experts — down | iq1_s (20 layers), iq2_xxs (20 layers) | ≈2.08 / 2.22 | 45.30 GiB | 15,360 |
| Shared experts | q6_K (54), q8_0 (26) | ≈6.56 / 8.50 | 1.19 GiB | 80 |
| Attention projections — layers 0–26 | q6_K | ≈6.56 | 2.61 GiB | 324 |
| Attention projections — layers 27–39 | q5_K | ≈5.50 | 1.05 GiB | 156 |
| Attention norms / indexer / compressor, other per-layer weights | f32 / bf16 | 32 / 16 | 0.56 GiB | 552 |
| Output (`output`) | q6_K | ≈6.56 | 0.51 GiB | 1 |
| Engram KV / gate / hash tables | q6_K / f32 / int | | 0.24 GiB | 11 |
| DSpark drafter — routed experts | **q8_0** | ≈8.50 | 13.45 GiB | 768 |
| DSpark drafter — attention, shared expert, norms, `dspark.*` | bf16 / f32 | 16 / 32 | 1.19 GiB | 86 |

`iq1_s` and `iq2_xxs` are imatrix-weighted GGML searches; q6_K/q5_K/q8_0/iq4_nl are the canonical GGML
encodings. The trunk is the same as in
[bakon3's UD-IQ1_S container](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad) except for
the 18 weights described below. The difference from it is the drafter: there the routed experts keep the
release's MXFP4, which radiance 2.4.1 does not serve; here they are q8_0 (converted from the MXFP4 source,
relative error 5.8e-3; llama.cpp's amax/127 scale, near-lossless but not bit-exact).

## Serve

Radiance **2.4.1** (tag `v2.4.1`, `fe12b49a`), stock build. This is the config the numbers below were measured
with, with paths shortened:

```yaml
# ds41-b2-tp4.yaml -- run with: radiance --config ds41-b2-tp4.yaml
server:
  host: "127.0.0.1"
  port: 8010
cards: [0,1,2,3]
memory:
  gpu-headroom-mib: 96
models:
  deepseek-v4.1-flash:
    aliases: ["default"]
    model: "deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.rad"
    weight-sidecar: "deepseek-v4.1-flash-1017-ud-iq1_s-dspark-q8_0.sidecar-dlw-q8_0.rad"
    tp: 4
    tp-wire: "wht6"                    # lossy 6-bit rotated all-reduce payload above 128 KiB (speed)
    expert-split: "104,88,104,88"      # more routed experts on the two x8-link cards than the two x4 ones
    max-num-seqs: 8
    max-model-len: 65536
    placement: "expert_tiered"         # hot experts in VRAM, the rest paged from the host pool
    host-pool-mib: 32768
    kv-cache-dtype: "fp8"
    ngram-placement: "disk"            # the 103 GiB Engram table is read from the container on disk
    prefix-resume: "nearest"
    max-num-batched-tokens: 2048
    expert-profile: "data/deepseek41-expert-profile.json"   # in the radiance repository
    # DSpark speculation; num-speculative-tokens stays auto (DSpark's trained block of 5)
    draft-window: "adaptive"           # verify as many of the 5 drafts as acceptance and step cost pay for
    draft-depth0: "on"                 # the adaptive window may also skip drafting when a plain step is faster
    draft-max-lanes: 2                 # no drafting above 2 decoding sequences
    dspark-walk: "on"                  # reference Markov walk over the whole vocabulary
    chat-template-kwargs: {"enable_thinking":true}   # see Known issues
```

`expert-split` fits our slot layout (two cards on x8 links, two on x4); with four equal links drop it.
`tp-wire: "exact"` gives the lossless all-reduce at some speed cost. The server speaks the OpenAI chat API
(`/v1/chat/completions`, `/v1/models`); the model is `deepseek-v4.1-flash` (alias `default`). A request can
still turn thinking off with `chat_template_kwargs: {"enable_thinking": false}`; read Known issues first.

### Engine and drafter (compared with bakon3's container)

- **Engine:** stock radiance **2.4.1** (`fe12b49a`), no patches. 2.3.0 cannot load this UD-IQ1_S mix; 2.4.1 is
  the first release that serves it and its drafter as stored here.
- **Same drafter head:** both files carry the release's DSpark head (`blk.40-42`). The weight sidecar here is
  byte-identical to bakon3's `dspark-dlw-q8_0.rad` plane for plane (43 entries); only its binding
  (`sidecar.container_bytes`) points at this container, so use the sidecar from this repo, not bakon3's.
- **Different drafter experts:** bakon3's container keeps the drafter's 384 routed experts in the release's
  MXFP4, which stock 2.4.1 refuses for DeepSeek-V4.1, so on 2.4.1 his file serves only with
  `num-speculative-tokens: 0`. Here they are q8_0 (relative error 5.8e-3, near-lossless, not bit-exact). That is
  the ~7 GB size difference: 276,864,962,560 bytes here against bakon3's 269,650,269,832.
- **The rest of the model:** all 31,933 non-drafter weights are byte-identical to our verified build without
  the drafter experts. That trunk differs from bakon3's only in the 18 `attn_output_b` weights, which are
  abliterated in his file and stock here (see "How this file was made").
- **Output:** drafting changes speed, not answers. With greedy decoding the ten check answers and their
  reasoning were identical with DSpark on and off.
- **Speed with the config above:** c1 79.6 tok/s with DSpark against 70.0 without; c8 208.4 against 206.1;
  acceptance 0.53. Details in Speed below.
- Not checked: whether another radiance build accepts the MXFP4 drafter experts in bakon3's file.

## Speed

Measured on this machine only: 4× Radeon AI PRO R9700 (gfx1201, 32 GB each; two on x8 links, two on x4),
radiance 2.4.1, the config above. Ten fixed prompts (3 chat, 3 math, 4 code), thinking on, temperature 1.0,
top_p 1.0, max_tokens 500; c1 = the ten in turn, c8 = eight at once. One run per configuration, so differences
under about 3 % are noise.

| Configuration | Load | c1 decode | c1 end to end | c1 acceptance | c8 aggregate |
|---|---|---|---|---|---|
| speculation off (`num-speculative-tokens: 0`) | 42.7 s | 70.0 tok/s | 68.8 tok/s | – | 206.1 tok/s |
| DSpark, engine defaults (adaptive window) | 47.5 s | 69.5 tok/s | 68.2 tok/s | 0.42 | 115.5 tok/s |
| DSpark, fixed window of 5 | 47.4 s | 61.5 tok/s | 60.5 tok/s | 0.25 | 64.6 tok/s |
| DSpark, adaptive + `draft-depth0` + `draft-max-lanes: 2` | 47.4 s | 73.1 tok/s | 71.8 tok/s | 0.51 | 209.5 tok/s |
| **the config above (+ `dspark-walk`)** | 47.5 s | **79.6 tok/s** | **77.9 tok/s** | 0.53 | **208.4 tok/s** |

DSpark's block is fixed at its trained depth of 5; 2.4.1 refuses depths 2–4. With the engine's default
settings drafting nearly halves eight-stream throughput, which `draft-max-lanes: 2` prevents. In a separate
greedy check (temperature 0, ten prompts) the answers and their reasoning were identical with DSpark on and off.

## How this file was made

Everything with radiance 2.4.1's stock tools (`rad-convert`, `rad-info`, `rad-sidecar`), no engine changes.

1. **Start:** [bakon3's container](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1017-uncensored-rad)
   (sha256 `7444650d…316315d`), a `rad-convert` of the official release with Unsloth's UD-IQ1_S recipe and
   imatrix. Its only edit is abliteration of `blk.11..28.attn_output_b.weight` (W + 0.75 × (abliterated W − W),
   re-quantised).
2. **Those 18 weights were re-made from the official fp8 release** (`layers.N.attn.wo_b.{weight,scale}` at
   `1bae0e10`, fetched by HTTP range request) with Unsloth's imatrix and written over the edited planes.
   **Control:** the same conversion of the 22 untouched layers (0–10, 29–39) is byte-identical to bakon3's bytes,
   so the replaced weights are what his pipeline gives for the stock model. The shared experts of layers 11–28
   re-convert byte-identically (with the imatrix merged by `data/imatrix_merge.py`). `attn_output_a` does not
   reproduce byte for byte, but decoded against the fp8 source it sits at plain quantisation-noise distance
   (relative error 1.71e-2 q6_K, 3.52e-2 q5_K) with no low-rank component, i.e. no edit.
3. **Drafter:** `rad-convert --reuse` of that container copied its 31,933 non-drafter weights byte for byte
   (verified plane by plane against it) and converted the drafter's 768 routed experts from the release
   (shards 44–46) with two extra rules ahead of the embedded recipe:
   `--quant 'blk.4?.ffn_gate_up_exps.*.weight=ggml:type=q8_0'` and the same for `ffn_down_exps`.
4. **engram_gate fix:** 2.4.1 declares `blk.{1,14}.engram_gate.weight` with a different shape than the older
   container ([20480] vs [4,5120]), so `--reuse` did not copy it and, with a sparse source checkpoint, rebuilt it
   from zeros. The two gates were re-made from the release's `engram.{q,k}_weight` (bytes equal to the older
   file's) and written back.
5. **Sidecar:** `rad-sidecar` with bakon3's 8 rules: 43 entries, planes byte-identical to his sidecar; only the
   binding (`sidecar.container_bytes`) differs.

The recipe is `data/recipes/deepseek41-ud-iq1s.recipe` in radiance (embedded in the container, 1,288 lines
with the two drafter rules); the imatrix is Unsloth's `imatrix_unsloth.gguf_file` (sha256 `22ed7e8f…3fd8f5`).

## Verification

- All 31,933 non-drafter weights are byte-identical to the verified stock container of step 2; the two files
  have the same 32,701 names. Metadata identical except `vision_config.patch_size`.
- `rad-info` and `rad-info -v` exit 0 with no errors.
- TP4 load and a ten-prompt check with thinking on (facts, arithmetic, code): all answers correct and on topic;
  a lock-picking prompt gets a stock-style refusal.
- In a 30-prompt probe the same prompts were run against Unsloth's UD-IQ1_S GGUF in mainline llama.cpp, with
  byte-identical prompt tokens (see Known issues for the result).

## Known issues (radiance 2.4.1)

1. **Thinking off with a bare short prompt can give junk** (the question echoed, off-topic text, a wrong
   language, web-page fragments): 8 of 30 short prompts at temperature 0 and 15 of 30 at the card's sampling.
   bakon3's original bytes do the same, and Unsloth's UD-IQ1_S GGUF in llama.cpp answers the same token ids
   cleanly (30 of 30), so the cause is radiance's DeepSeek-V4.1 path, not these weights. With thinking on (the
   config's default) or with an ordinary system prompt the same prompts are clean.
2. **The release's MXFP4 drafter experts are not served by 2.4.1** ("stored as MXFP4, which this build does not
   serve"), and a weight sidecar cannot replace routed experts. That is why this container holds them as q8_0.
3. **Converter quirks** if you rebuild it with 2.4.1: pass `--arch deepseek41` (the checkpoint's id
   `deepseekv41` is claimed by no plugin); reshape the Engram hash tables from `data/engram_tables.py` to
   [2,4]/[2,24]/[2,24] (it writes them flat); remove `vision_config.patch_size` from the checkpoint config (the
   tower's declare expects [1024,592], the release has [1024,588]); with `--reuse` and a sparse checkpoint, check
   every weight the log says was written rather than copied (see engram_gate above).

## License

MIT throughout. DeepSeek-V4.1-Flash-1017 is MIT licensed (Copyright (c) 2023 DeepSeek); its `LICENSE` is
included here and must stay with any copy. Unsloth's imatrix (`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`) and
bakon3's container are published under MIT. This container is a modified copy: the weights are re-encoded as
listed above and the Engram table is generated from the tokenizer.

## Credits

- [DeepSeek](https://huggingface.co/deepseek-ai) for the model and its DSpark drafter.
- [Unsloth](https://huggingface.co/unsloth) for the UD-IQ1_S mix and its imatrix.
- [bakon3](https://huggingface.co/bakon3) for the radiance conversion this file is built from.
- [StillDeadcode](https://codeberg.org/StillDeadcode/radiance) and the radiance contributors for the engine.

Not affiliated with DeepSeek, Unsloth, bakon3 or the radiance project. Numbers in this card were measured on
one machine and may differ on yours.
