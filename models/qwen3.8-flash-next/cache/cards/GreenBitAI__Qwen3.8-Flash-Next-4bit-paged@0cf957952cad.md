---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
library_name: mlx
pipeline_tag: image-text-to-text
tags:
  - mlx
  - gbx-lm
  - mlx-vlm
  - omlx
  - qwen
  - qwen3.8
  - mixture-of-experts
  - vision-language
  - quantized
  - apple-silicon
  - 4-bit
---

# Qwen3.8-Flash-Next-4bit-paged

Expert-paged build of
[`Vontra/Qwen3.8-Flash-Next-MLX-4bit`](https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit) for `gbx_lm`
on Apple silicon and on the NVIDIA DGX Spark. The weights lie in containers of their own, and a
machine that cannot hold the whole model runs it too.

## It runs in the memory you have

`gbx_lm` runs it whole where it fits, and in the memory there is where it does not. A 105 GiB model writes
faster than you read on a Mac with 32 GB:

| on a Mac of | it takes at most | writes, tokens per second | reads a prompt of 8,000 tokens, tokens per second | first token after a prompt of 1,000 tokens |
| --- | --- | --- | --- | --- |
| 24 GB | 13 GB | 21 | 390 | 10.4 s |
| **32 GB** | **17 GB** | **38** | **800** | **7.0 s** |
| 36 GB | 21 GB | 48 | 840 | 6.5 s |
| 48 GB | 28 GB | 62 | 950 | 5.3 s |
| **64 GB** | **38 GB** | **92** | **1,010** | **4.3 s** |
| 96 GB | 55 GB | 97 | 1,090 | 3.1 s |
| 128 GB or more, all in memory | 91 GB | 87, with `GBX_QWEN4_MTP=auto` 110 | 1,270 | 1.0 s |

Measured on a Mac Studio with the memory, the plan and the defaults of such a Mac, freshly loaded: the median of
nine short questions, thinking off, and the most that the program held while it also read prompts of up to 30,000
tokens. The Studio has an M3 Ultra with 819 GB/s of memory bandwidth. A Mac of that size has less, a Max
chip half to three quarters of it and a Pro a fifth to a third, and is slower for it.

**What less memory changes in the answers.** Where the model does not fit whole, its answers differ slightly from
those of the model held whole: of 106 long calculations it got 105 or 106 right on every size in the table, held whole 106; of 200 multi-turn tool-calling tasks (BFCL v2) 88, held whole 90.
`GBX_PAGING_SOFT=off` gives exactly the same model, at about a third of the speed;
`GBX_PAGING_SOFT=balanced` writes up to a third faster and now and then gets a digit of a calculation wrong.
Reading a prompt is exact in every case.

## Files

| file | size | holds |
| --- | --- | --- |
| `model.safetensors` | 3.80 GiB | the trunk and the vision tower |
| `experts.bin` | 70.31 GiB | routed experts |
| `ple-q4.rows` | 29.80 GiB | n-gram table |
| `mtp/` | 1.52 GiB | the model's own draft head |

Of the 105.46 GiB, 103.94 are the source build's own bytes, moved into these containers; the draft head
is Qwen's, quantized by us. These containers are not a format `mlx-lm` reads. The model runs on **`gbx_lm`**, a single signed binary; there is nothing to `pip install`.

## Requirements

**Mac**

| | |
| --- | --- |
| macOS | **15.0 or later** |
| chip | **Apple Silicon** (arm64). There is no Intel build. |
| memory | **24 GB or more** (the table above says what each size gets) |
| Python | none -- the binary carries what it needs |

**Linux**

| | |
| --- | --- |
| machine | **NVIDIA DGX Spark** (GB10). Other Linux machines are not supported yet. |
| system | arm64, glibc 2.39 or later (DGX OS / Ubuntu 24.04) |
| driver | an NVIDIA driver with CUDA 13 support. No CUDA toolkit is needed: the binary carries the CUDA libraries it uses. |
| Python | none |

The program reads how much memory the machine has and plans by itself; there is no flag to set. On a DGX Spark (128 GB)
the model is held whole.

## Install

The first line clears what an earlier version has unpacked. On a DGX Spark, write `gbx_lm-linux-arm64.tar.gz` in place of
`gbx_lm-darwin-arm64.tar.gz`, all three times.

```bash
rm -rf ~/.libra/cache/onefile/gbx_lm
curl -fL -o gbx_lm-darwin-arm64.tar.gz 'https://github.com/GreenBitAI/gbx-lm/releases/latest/download/gbx_lm-darwin-arm64.tar.gz' \
  && tar -xzf gbx_lm-darwin-arm64.tar.gz gbx_lm \
  && mkdir -p "$HOME/.local/bin" \
  && mv gbx_lm "$HOME/.local/bin/gbx_lm" \
  && chmod +x "$HOME/.local/bin/gbx_lm"
gbx_lm -h
```

The Mac build is signed with a Developer ID and notarised, so macOS runs it
without the usual detour for a downloaded binary.

**`command not found`** -- `$HOME/.local/bin` is not on your `PATH`:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc     # zsh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bash_profile && source ~/.bash_profile   # bash
```

**`Killed: 9`** (Mac) -- a previous version's files are still in the unpack directory,
and macOS refuses to mix two builds. Run the `rm -rf` line above, then try again.

## Run

```bash
gbx_lm --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged
```

That serves an OpenAI-compatible API on port 11688, the default, to every machine on your
network; `--host 127.0.0.1` keeps it to this one. The
weights download on first use into `~/.libra/cache/models`; set `HF_HOME` to put
them elsewhere, and `HF_TOKEN` if you meet the Hub's rate limits for anonymous
downloads.

```bash
curl http://127.0.0.1:11688/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"GreenBitAI/Qwen3.8-Flash-Next-4bit-paged","messages":[{"role":"user","content":"Hello"}]}'
```

`GBX_PAGING=off` holds the experts in memory whatever the machine.

Checked at build time, while the source checkpoint was still there to compare against: logits bit-identical on
prompts of up to 160 tokens, and each of the 48 layers exact against the model held whole. Quantization,
tokenizer, chat template and licence are unchanged from `Vontra/Qwen3.8-Flash-Next-MLX-4bit`.

### Images

The model reads images as well as text. Send them as OpenAI `image_url` parts
with the picture inline, as a base64 `data:` URL (the server does not fetch pictures from the web):

```bash
printf '{"model":"GreenBitAI/Qwen3.8-Flash-Next-4bit-paged","messages":[{"role":"user","content":[
        {"type":"text","text":"What is in this picture?"},
        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,%s"}}]}]}' "$(base64 < photo.jpg | tr -d '\n')" \
  | curl http://127.0.0.1:11688/v1/chat/completions -H 'Content-Type: application/json' -d @-
```

From the command line, `--images` takes one or more files:
`gbx_lm generate --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged --images photo.jpg --prompt "What is in this picture?" --max-tokens 2048`.

### From the command line

The binary also runs the model without a server -- one prompt, or an interactive chat:

```bash
gbx_lm generate --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged --prompt "Hello" --max-tokens 2048
gbx_lm chat --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged --max-tokens 2048
```

`gbx_lm generate -h` and `gbx_lm chat -h` list their options. Keep
`--max-tokens` generous: the default is 100 for `generate` and 256 for `chat`,
and the model's reasoning before it answers counts against it.

## Coding agents

The server speaks three wire protocols on the same port, so the tools that
expect a hosted API can be pointed at this one:

| path | for |
| --- | --- |
| `/v1/chat/completions` | anything written against the OpenAI API |
| `/v1/responses` | **Codex** |
| `/v1/messages` | **Claude Code** |

**Codex** -- a provider in `~/.codex/config.toml`:

```toml
[model_providers.gbx]
name = "gbx-lm"
base_url = "http://127.0.0.1:11688/v1"
wire_api = "responses"
```

and a profile in `~/.codex/gbx.config.toml`:

```toml
model_provider = "gbx"
model = "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged"
model_context_window = 262144
```

**Claude Code** -- `~/.claude/gbx.settings.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:11688",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "GreenBitAI/Qwen3.8-Flash-Next-4bit-paged"
  }
}
```

Start them with `codex -p gbx` and `claude --settings ~/.claude/gbx.settings.json`. Both
ask for a small model for their own background work, so every name in the settings has to
be one this server is serving.

## The draft head

`mtp/` carries the model's own multi-token prediction head: it proposes the next few tokens and the model checks them
in one pass. **On a Mac that pages the experts it is on by itself from 64 GB of memory**, where it pays; below that and
where the model is held whole it is asked for (`GBX_QWEN4_MTP=off` turns it off everywhere):

```bash
GBX_QWEN4_MTP=on gbx_lm --model GreenBitAI/Qwen3.8-Flash-Next-4bit-paged
```

Every token the head proposes is checked by the model itself, so the reply is the model's own either way.

## Speed

One request at a time, greedy, thinking off, 400 tokens a reply, through the server. Tokens per second:

| model held whole, Mac Studio M3 Ultra | head off | head on |
| --- | --- | --- |
| code | 93 | **134** |
| chat | 93 | **134** |
| prose | 93 | **110** |
| code, 7,000 tokens of context | 87 | **133** |
| reading a prompt of 8,000 tokens | 1,356 | 1,315 |

## Licence

As the original's: `LICENSE`.
