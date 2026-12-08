---
license: other
license_name: qwen-community-license-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
tags:
- gguf
- speculative-decoding
- mtp
- qwen4exp
- xyntetik
- xyntetik-runner
---

# Qwen3.8-Flash-Next MTP head, GGUF companion

<!-- BEGIN xyntetik-status -->
> **Release: built to be downloaded and served with [Xyntetik Runner](https://github.com/Joakimpalm-Zen/xyntetik-runner).**
> - **Limit first: the trunk's fidelity to its parent is unmeasured, and the same method's 27B file is a learned derivative, not a faithful quantization.** The trunk (ISTA-DASLab's GSQ-RCO IQ3_S, shipped unchanged in `trunk-with-head/`) is a learned post-training quantization: GSQ-RCO fits codes and scales on calibration data. The same method's IQ3_S of Qwen3.8-27B reads 0.5616 / 82.48% and 0.4718 / 86.36% (mean KLD / margin-qualified top-1, two windows) against Qwen's float32 reference, far outside the fidelity bar (KLD at most 0.05, top-1 at least 97%), and predicts the reference corpus better than its own parent (perplexity 53.48 against 73.29). No such read has run on this trunk: its comparison against `Qwen/Qwen3.8-Flash-Next` at `de4b8e4d` is pending. Until it runs, treat the trunk as a derivative of unknown distance from the parent. The head is the publisher's weights; it does not change what the trunk says.
> - **Measured status against the parent:** Experimental: the qwen4exp architecture is admitted with its publisher float32 comparison still unmeasured (owed, recorded as such in [coverage.json](https://github.com/Joakimpalm-Zen/xyntetik-runner/blob/main/tests/compatibility/coverage.json)), and the MTP head file runs with ISTA-DASLab's 2-part trunk (`--mtp-file`), not beside the 4-part set in `trunk-with-head/`, whose header already declares its predictor block (`--mtp-file` refuses a second head); what is measured is agreement with another engine, not fidelity: on that 2-part trunk, Runner on the CPU against llama.cpp b11433 agreed on the top-1 token at 472 of 480 positions (the eight misses are near-ties) and on 64 of 64 greedy tokens (2026-10-06). The head's drafts are accepted 69-82% of the time in llama.cpp; the text is the trunk's either way.
> - **Parent model:** [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) at revision `de4b8e4d43b9` for the head; the trunk is [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (IQ3_S)
> - **Evidence:** [qwen4exp admission evidence](https://github.com/Joakimpalm-Zen/xyntetik-runner/blob/main/docs/qwen4exp-admission-evidence/README.md) (the engine comparison above), the measured tables on this card
> - **Runner compatibility:** with part 2 republished on 2026-12-08, Runner 1.24.0 loads the 4-part set and drafts from the head inside it with `--mtp` (tested on the CPU, 2026-12-08); Runner 1.22.0 to 1.24.0 refused the set with the earlier part 2, and versions before 1.22.0 do not make that check. Runner loads the head beside the 2-part trunk with `--mtp-file`: run on Runner 1.1.1, and on Runner 1.24.0 on the CPU on 2026-12-08. llama.cpp b11433 loaded both with `--spec-type draft-mtp` (tested before the republish). Metal has no path for qwen4exp's Gated DeltaNet blocks or for MTP drafting.
> <!-- BEGIN xyntetik-validated -->
> - **Validation status (Runner support tiers):** each file's row in the Runner roster says which tier it is in, what is re-checked on a release and the date and version of the last run.
>   - `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf` (4 parts): [roster row](https://github.com/Joakimpalm-Zen/xyntetik-runner/blob/main/docs/model-support.md#qwen3.8-flash-next-gsq-rco-iq3_s-with-mtp-head)
>   - `Qwen3.8-Flash-Next-MTP-Q8_0.gguf`: [roster row](https://github.com/Joakimpalm-Zen/xyntetik-runner/blob/main/docs/model-support.md#qwen3.8-flash-next-mtp-q8_0)
> <!-- END xyntetik-validated -->
<!-- END xyntetik-status -->

**What this is and is not.** This is the multi-token-prediction (MTP, "NextN") draft head of
Qwen3.8-Flash-Next as one GGUF file, built from the publisher's BF16 checkpoint. It is not a
model and it does not run on its own: it is loaded beside the trunk GGUF and proposes draft
tokens that the trunk verifies, so the generated text is the trunk's and only the speed
changes. It was built for the ISTA-DASLab GSQ-RCO **IQ3_S** trunk
([ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
part 1 sha256 recorded in the evidence below), which ships without the head. It is a
draft head of the base model's weights, no fine-tuning, no calibration.
The trunk is not ours and is not changed here; its distance from the parent
is unmeasured (see the first status bullet).

| File | Size | sha256 |
|---|---|---|
| `Qwen3.8-Flash-Next-MTP-Q8_0.gguf` | 4,165,605,056 bytes | `cd2f837a63f0b6ea1d951976e161fc40648932ffaf59194aed3557175638000b` |

## Measured

Same box, same trunk file, same prompts, greedy, 128 new tokens, two runs each
(the one-to-one quant-recovery study, 2026-10-07; engine-reported figures).

| Engine | Setting | 512-token prompt decode | 4K prompt decode | Drafts accepted |
|---|---|---|---|---|
| llama.cpp b11433, CPU only, 24 threads | plain | 13.1, 13.2 tok/s | 12.5, 12.9 tok/s | |
| llama.cpp b11433, CPU only, 24 threads | `--spec-type draft-mtp` with this file | 18.3, 20.4 tok/s | 18.9, 17.0 tok/s | 69-82% |

On a 24 GB MIG slice of a datacenter GPU (CUDA, `--fit on -c 8192 --parallel 2`, the same launch as the plain rows):

| llama.cpp b11433, CUDA | plain | with this head | Drafts accepted |
|---|---|---|---|
| 512-token prompt, decode tok/s | 25.5, 27.2 | 39.0, 34.9 | 67-72% |
| 4K prompt, decode tok/s | 26.7, 25.2 | 37.1, 38.9 | 61-69% |
| two concurrent 512-token requests, decode tok/s each | 20.5 and 20.5 | 26.3 and 25.7 | 69-74% |
| prefill tok/s | 151-222 (512), 285 (4K) | 227-229 (512), 275-279 (4K) | |

The full tables are in the study's report, linked from the Runner repository when it lands.
Known from the same measurements: in llama.cpp the drafted run is not byte-identical to the
plain run (the 4K prompt's text diverged once). In Xyntetik Runner 1.1.1 the head runs on the
CPU and on CUDA (`--mtp-file`), drafts accepted 4.1 to 5.3 of 5 per round, and the greedy text
is byte-identical to plain decoding within one expert split; on a 24 GB device split of this
model it is still slower than plain decoding (IQ3_S: 12.0 against 13.8 tok/s on the same split,
CPU only: 7.7 against 9.3) because the verify tile runs 23 to 30 expert layers on the host one
row at a time and a tile's rows share no expert at 10-of-512 routing. The head pays where the
device holds the trunk; on this slice treat it as a correctness feature. Measured 2026-10-08,
Runner 1.1.1, one MIG 1g.24gb slice; the head's block takes the VRAM of one expert layer under
`--cpu-moe auto`, so compare against a baseline pinned to the same `--cpu-moe N`.

## Use

llama.cpp (b11433 or newer with qwen4exp MTP support):

```
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-MTP-Q8_0.gguf --spec-type draft-mtp --fit on
```

Xyntetik Runner 1.1.1 or newer:

```
runner -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --mtp-file Qwen3.8-Flash-Next-MTP-Q8_0.gguf --gpu off
```

## How it was built

`scripts/make-mtp-companion.py` in the [Xyntetik Runner](https://github.com/Joakimpalm-Zen/xyntetik-runner)
repository, from 33 tensors of `Qwen/Qwen3.8-Flash-Next` at revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540` fetched by HTTP byte range: the 31 `mtp.*` tensors,
`model.language_model.embed_tokens.weight` and `lm_head.weight` (so the file also loads alone as
a draft model). The layout is llama.cpp's MTP-only export for this architecture: `block_count`
49 with `nextn_predict_layers` 1, the block at `blk.48.*`, the head at `blk.48.nextn.*`,
`eh_proj = [fc_embedding | fc_hidden]`, the fused `gate_up_proj` split gate-first, every RMS-norm
gamma stored +1 as the converter does for this family, the hyperparameters and tokenizer copied
from the trunk's header byte for byte. Storage: norms F32; hyper-connection, router and indexer
tensors BF16 as published; attention, expert, shared-expert, embedding and LM-head matrices Q8_0.
The header carries the provenance under `xyntetik.mtp.*`: source repo, revision, the 33 source
tensor names and their sha256 as fetched, and the builder.

The head's acceptance rate on the real model (69-82% of drafts accepted, in line with the
publisher's own MTP figures) is the check that the construction is right; a wrong head drafts
nothing useful.

## The trunk with the head in one set (`trunk-with-head/`)

For anyone who wants one model directory instead of a trunk from one repository and a head from
another: `trunk-with-head/` holds a 4-part split GGUF that is ISTA-DASLab's IQ3_S trunk with its
header extended for the head (`block_count` 49, `nextn_predict_layers` 1, one more compress ratio, the
split counts) and this head as the last part; the trunk's tensor bytes are untouched (its 54.8 GB first
file is split in two for the hub's 50 GB file limit). Tested: Runner 1.1.0 `--mtp` on part 1 drafts
from the head inside the set, text byte-identical to plain decoding and to the original trunk;
llama.cpp b11433 loads it with `--spec-type draft-mtp` and no `-md` (62 of 99 drafts accepted on
the CPU-only check). Part sha256 in `trunk-with-head/SHA256SUMS`. The trunk is ISTA-DASLab's
work (Apache-2.0); the whole set is a derivative under the Qwen Community License 1.0.
The trunk's fidelity to `Qwen/Qwen3.8-Flash-Next` is unmeasured. The same
method's 27B IQ3_S reads outside the fidelity bar against its float32
reference (the figures are in the first status bullet), and a reference read of this trunk is pending.

```
llama-server -m trunk-with-head/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf --spec-type draft-mtp --fit on
runner -m trunk-with-head/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-with-MTP-head-00001-of-00004.gguf --mtp --gpu off
```

**Part 2 republished on 2026-12-08, metadata only.** Part 2 of this set still carried the header values of the
2-part trunk-only set, so Runner 1.22.0 and later refused the set (`split GGUF part 2/4 is from another set`).
Its header now agrees with part 1 in three keys, each taking part 1's value and type:

- `general.name`: from `Qwen3.8-Flash-Next GSQ-RCO` to `Qwen3.8-Flash-Next GSQ-RCO + MTP head`
- `qwen4exp.block_count`: from 48 to 49
- `qwen4exp.attention.compress_ratios`: from 48 entries to part 1's 49 (the same 48, then one more ratio, 4, for
  the head's block)

No key was added or removed, and the key order is the same. The tensor bytes are unchanged: everything from byte
10,985,696 to the end is identical in the old and the new part 2 (sha256 of that range
`1e1cc8f83a82aa4ea5174bd3eecfebb01e1c0c09aa64a90622f760f5db8bc644` in both), and the file size is the same.
Old part 2 sha256 `f82cc8f151e15b73bbb84c75baf78f179df1b9b368437d7c75d8b3a7618cb8c8`, new part 2 sha256
`1bf19aeb071d34889f4a2a0b176fe7be85f2d3dafcb7192a4f5414a94af6e337`; `trunk-with-head/SHA256SUMS` lists the
new one. Parts 1, 3 and 4 are unchanged. Who needs the new part 2: anyone who loads this set with Runner 1.22.0
or later. Runner versions before 1.22.0 do not make this check. Tested on 2026-12-08 with the new part 2 and
Runner 1.24.0 on the CPU: the set loads as one 4-part set and answers the roster's 48-token smoke request with the same
223 bytes as the 2-part trunk with the standalone head on the same build (sha256
`d10ba25da7047454a710e0cf7bbbf5fea726c9a13aaa2faee515da122abaa13c`); with `--mtp` it drafts from the head inside
the set (32 of 60 drafts accepted) and the text is the same.

## License and attribution

The weights are Qwen's, redistributed as a derivative under the
[Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)
with this notice: built from Qwen/Qwen3.8-Flash-Next by Xyntetik (Zenova AB), 2026-10-07.
The trunk this companion was built for is ISTA-DASLab's quantization, published under
Apache-2.0 by its authors; it is not included here.

<!-- xyntetik-program -->
## About Xyntetik

This repository is published by [Xyntetik](https://xyntetik.com), the Zenova AB program for running capable language models on hardware you own and proving what they did. Its released engine is [Xyntetik Runner](https://github.com/Joakimpalm-Zen/xyntetik-runner): a free, single-binary GGUF engine in C for CPU, CUDA and Metal that serves, scores and trains through the quantized file it deploys and records every run as a receipt. The measurements behind the program's claims are collected at [xyntetik.com/evidence](https://xyntetik.com/evidence/). The program's organization on Hugging Face is [Xyntetik](https://huggingface.co/Xyntetik).
