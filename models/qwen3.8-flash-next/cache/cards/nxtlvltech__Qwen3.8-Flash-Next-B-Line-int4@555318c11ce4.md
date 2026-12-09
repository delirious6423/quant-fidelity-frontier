---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen3.8
- moe
- int4
- 4-bit
- autoround
- intel
- arc-pro
- b70
- b65
- battlemage
- b-line
- xenithium
---

# Qwen3.8-Flash-Next, B-Line 4-bit (int4 g128, GPU-calibrated)

B-Line 4-bit bake of [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (base revision `812d96e1`) for
four Intel Arc Pro B70 / B65 cards.

**Made for B-Line** ([github.com/nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line)), our modified fork of
Niluthon's Xenithium engine; not yet tested on upstream Xenithium. It does not load in transformers, vLLM, SGLang or llama.cpp. B-Line is not endorsed by
Niluthon, Qwen or Intel.

## What is in it

| Part | Format | Files |
|---|---|---|
| Routed experts (48 layers) | int4, group 128, symmetric, GPU-calibrated (AutoRound-style). Rotation off (`rotate 0`), activations 16-bit (`act bits 16`) | `experts-L00..L47.safetensors` |
| Everything else: attention, Gated DeltaNet, shared expert, hyper-connection mixers, lm_head, router, norms, vision tower | BF16 on disk. B-Line runs the big dense matrices as int8 per row, converted at load | `trunk-00..02.safetensors` |
| N-gram / per-layer embedding (PLE) table | int8 per row | `ple-int8-00..07.safetensors` |
| Tokenizer, chat template, generation and image / video settings | Qwen's files, unchanged | `tokenizer.json`, `vocab.json`, `merges.txt`, `chat_template.jinja`, `*_config.json` |

`config.json` is Qwen's plus a `quantization_config` block (`"xenithium_bake": "autoround-gpu-public-g128"`) and
`"ple_embedding_dtype": "int8"`.

### Calibration data

Public data only: 30% Cosmopedia-v2, 25% Magicoder-Evol-Instruct-110K, 25% NuminaMath-CoT, 20% Tulu-3 SFT mixture
(256 samples of 2,048 tokens, 200 tuning steps per layer). A hard guard in our pipeline blocks any private data.

## Quality

Against the full BF16 model on 32,752 held-out tokens (BF16 perplexity 3.4640), same engine, 4 cards, 16-bit
activations (`tp4-w4a16/rows-4`). Source: our internal KLD run (7 Dec 2026), rechecked on 8 Dec 2026 with identical results.

| | KL to BF16 (mean, lower is better) | Same top token as BF16 |
|---|---:|---:|
| **This build** | 0.024095 | 95.20 % |
| Intel AutoRound 4-bit (`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`) | 0.045475 | 94.39 % |
| Our plain round-to-nearest int4 (no calibration) | 0.038336 | 94.47 % |

With 8-bit-activation prefill (`tp4-w4a8-prefill`): this build 0.023819 / 95.30 %, Intel AutoRound 0.050948 / 94.24 %.

Honest caveats:

- Intel AutoRound has the lower perplexity in these runs (3.3758 vs 3.4814). Our advantage is in KL and top-token
  agreement, not perplexity.
- One test set, our own tooling. We have not run public benchmark suites.

## Speed

Our own runs on the `xenithium-bench` hard bench (natural replies, thinking default), 4x Intel Arc Pro B70 in one PCIe
root complex (PCIe x8 Gen4), B-Line Qwen3.8 build, 64 decode rows. Measured 7 Dec 2026 in our internal ceiling run.

| Setting | 1 user | 16 users, total | 64 users, total |
|---|---:|---:|---:|
| Default | 288.55 tok/s | 748.78 tok/s | 951.68 tok/s |
| BF16 decode wires (`XEN_DECODE_WIRE=bf16`, `XEN_DECODE_MOE_WIRE=bf16`) | 304.50 tok/s | 775.71 tok/s | 993.61 tok/s |

Both runs passed a 3-of-3 coherence check. These are not vendor numbers and other hardware will differ.

## How it compares

B-Line is our modified fork of Niluthon's Xenithium. Same-box test on 8 Dec 2026, 4 cards, Qwen3.8 Flash-Next, B-Line rc3 vs upstream Xenithium v0.1.0: for normal answers, B-Line gave 37-53% more total tok/s at 8-16 users (579 vs 378 at 8, 685 vs 499 at 16), and was about the same at 1-4 users. Each side ran its own thinking setting, so the normal-answers rows are not a like-for-like thinking comparison. Our test box has 12 cards in one machine, so each card runs on PCIe x8 Gen4. Desktops with x16 slots may read higher. All numbers are from our own tests on that box.

## B-Line rc4 notes

- Chat fix (issue #10): with `tool_choice: "none"`, tools are no longer rendered into the prompt, so there are no more empty replies.
- A tool call the model writes inside its thinking block is returned when the request has tools.
- rc4 card test (8 Dec 2026, Eastern; the gates and tests ran on rc4 commit 43fc463, and the release adds the small-card code, which has its own card smoke): Qwen3.8 on 4 x Arc Pro B70 in one PCIe root complex reads the same as rc3 within 2 % at 1, 4 and 16 users, normal answers and pure writing (one user, normal answers about 245 tok/s; 16 users together about 690-710); tool calls pass on 18 of 18 runs of six agent tasks, and the `tool_choice: "none"` weather prompt gives a text answer. One of the two rc3 boots stopped with `server: qwen38 model: card 0 timed out waiting for the step's PLE rows`; neither rc4 boot did. We saw it once in the two rc3 boots and have not established the cause; rc4's row-reader hardening is a possible fix.

## Needs

- B-Line rc4 or later (the `main` branch carries Qwen3.8; the old `qwen38-preview` branch gets no updates), installed with `scripts/install.sh --model qwen38`.
- 4 Intel Arc Pro B70 or B65 cards (32 GB each) in one PCIe root complex.
- About 118 GiB of disk for this download.

## Use

```bash
hf download nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4 --local-dir ~/models/qwen38-flash-next-bline-w4-gpu
(cd ~/models/qwen38-flash-next-bline-w4-gpu && sha256sum -c SHA256SUMS)

git clone https://github.com/nxtlvlyt/b-line && cd b-line   # main, rc4 or later
scripts/install.sh --model qwen38 --model-dir ~/models/qwen38-flash-next-bline-w4-gpu
```

The installer recognises this folder as a finished Qwen3.8 int4 checkpoint (by its content: `experts-Lxx`, `trunk-*`,
`ple-int8-*` and the `xenithium_bake` entry in `config.json`) and uses it instead of downloading Intel's. Its built-in
checksum list is Intel's, so it prints a warning that the files differ from Intel's revision and carries on. Use the
`SHA256SUMS` above to check this download. Do not set `BLINE_Q38_REPO` for this repo: the installer pins Intel's
revision and checksum list, and a plain install without `--model-dir` downloads Intel's checkpoint. Then follow B-Line's
Qwen3.8 docs (`docs/qwen38.md`) to start the 4-card server.

### Drafter (not included)

For faster decoding B-Line uses Inco AI's DFlash2 drafter,
[incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (Apache-2.0). We do not
host it. Download it from Inco AI:

```bash
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 \
  --local-dir ~/models-src/Qwen3.8-Flash-Next-DFlash2
```

Our own drafter family, DBlaze, is coming later.

## Not included

The 4-card expert packs that B-Line can build itself at load (the `native/` folder in our working copy) are not
uploaded.

## Credit and licence

- Qwen3.8-Flash-Next is the Qwen team's model, under the Qwen Community License 1.0. `LICENSE` is Qwen's file,
  unchanged. Please read it: it has display-name conditions for very large commercial products.
- Xenithium is Niluthon's engine (Apache-2.0). B-Line is our modified fork of it, not endorsed by Niluthon, Qwen or Intel.
- The calibration method follows Intel's AutoRound. Intel did not make or review this build.
- The DFlash2 drafter is Inco AI's (incoai/Qwen3.8-Flash-Next-DFlash2, Apache-2.0). We do not host it.

Made in 2026 by nxtlvltech.
