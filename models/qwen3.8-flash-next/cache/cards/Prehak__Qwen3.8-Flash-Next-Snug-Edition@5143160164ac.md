---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
pipeline_tag: text-generation
tags:
- snug
- kapitsa
- littlebit-nl
- apple-silicon
---

# Qwen 3.8 Flash Next, Snug Edition (for the M1 Max and better)

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) compressed with [Snug](https://github.com/prehakanson-art/snug)
for Macs with **64 GB of memory or more**. The experts are at about 3.1 bits (trellis-coded, LittleBit-NL), the other parts at 4 to 8 bits.

**Everything you need is on this page: the model and the program that runs it.** Other programs (Transformers, MLX, llama.cpp, the
official Kapitsa) can't read these files.

## Run it

You need an Apple-silicon Mac with 64 GB or more, macOS 14 or later, and about 100 GB of free disk space. No Python, Homebrew or
Xcode. In Terminal:

```bash
curl -LO https://huggingface.co/Prehak/Qwen3.8-Flash-Next-Snug-Edition/resolve/main/qwen3.8-flash-next-snug-edition.zip
unzip qwen3.8-flash-next-snug-edition.zip
cd qwen3.8-flash-next-snug-edition
./start.sh
```

It downloads the model from this page (97 GB), checks every file and opens a chat page. Stop it whenever you like; it carries on
next time. It also serves an OpenAI-compatible API at `http://127.0.0.1:8000/v1`. Everything runs on your Mac.

**Downloaded this whole page already** (`hf download`, git)? Run `bash runtime/start.sh` in that folder instead.

Use the `curl` line rather than your browser for the zip: macOS blocks browser downloads of programs Apple hasn't checked, and this
one hasn't been. To build the engine yourself, see `runtime/source`. The same zip is on
[GitHub](https://github.com/prehakanson-art/snug/releases/tag/flash-next-snug-v1).

**Have an earlier version?** Fetch the new zip next to the old folder and run `unzip -o` on it: it updates the engine and keeps the
model you downloaded.

## Restricted / Unrestricted

The model can be switched between its normal mode and one that rarely refuses. **It starts restricted**, which is the model as
it was made. Switch with the **Unrestricted** box at the top of the chat page, or from an app:

```bash
curl http://127.0.0.1:8000/littlebit/unrestricted                       # {"available":true,"on":false}
curl http://127.0.0.1:8000/littlebit/unrestricted -d '{"on":true}'      # on; false: off
```

It applies to every app using the server, until you switch back or restart. A switch waits for a reply in progress, and a long
chat is read again once after it. The weights don't change: while it is on, the engine removes four "refusal directions"
(`ablation.json`) from what layers 12-40 write.

| | Restricted | Unrestricted |
|---|---|---|
| Refused, of 104 held-out test prompts (thinking off) | 102 | 4 |
| Tool calls, 16 cases* | 94% | 94% |
| Grade-school maths (GSM8K), 40 questions* | 82% | 80% |
| Writing speed | the same | the same |

\* Measured in Snug's own runtime, which removes the same directions. Small tests: read them as "about the same".

Unrestricted, the model does what it is asked with little judgement of its own. What you do with its answers is your responsibility.

## What to expect

Measured on one M1 Max (32-core GPU, 64 GB). Not tested on any other Mac.

| | |
|---|---|
| Writing | about 35-41 tokens a second |
| Reading your prompt | 210-290 tokens a second |
| Chat length | 32,768 tokens |
| Memory | about 54 GB |
| Difference from the original | KL 0.064 on a small test (4 x 1024 tokens): a small loss |

Text only: the part of the model that reads images is left out.

## Files

`layer_*.safetensors`: the experts. `rest.safetensors`: attention, embeddings and the other parts. `mtp.safetensors`: the built-in
drafter. `ngram_q6.npy`: the n-gram table in 6 bits. `ablation.json`: the
directions for the Unrestricted switch. `SHA256.tsv`: size and checksum of the big files.
`qwen3.8-flash-next-snug-edition.zip`: the runtime, ready to start. `runtime/`: the same, unpacked.

## License

Model: Qwen Community License 1.0 (`LICENSE`), Copyright (c) 2026 Qwen, with conditions for some commercial uses. Changed from the
original: compressed as described above, vision part removed, `ablation.json` added. Unofficial: not made or checked by Qwen or Nace AI.

Runtime: [Kapitsa](https://github.com/nace-ai/kapitsa), Apache-2.0, Copyright 2026 Nace AI, modified. Its texts and the list of changes
are in `runtime/licenses`.
