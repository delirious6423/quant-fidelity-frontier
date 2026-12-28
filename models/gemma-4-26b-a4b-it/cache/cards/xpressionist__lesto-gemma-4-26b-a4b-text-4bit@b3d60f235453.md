---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
library_name: mlx
pipeline_tag: text-generation
tags:
- mlx
- gemma4
- 4-bit
- apple-silicon
---

# Lesto 26B-A4B, 4-bit

A 14.2 GB 4-bit quantization based on Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it`), made for [Lesto](https://github.com/fedeandri/lesto), a fast inference engine for Gemma 4 on Apple silicon Macs. Both are part of an independent project, developed and tested by one person, not affiliated with or endorsed by Google. Gemma is a trademark of Google LLC.

Project page: https://lestoengine.com/

## What is different

- **Attention and dense layers rounded with oQe.** The 115 attention projections and the 90 dense-layer matrices are 4-bit affine, group size 64, rounded with oMLX's oQe method (importance-weighted clipping and a least-squares refit), weighted on the calibration text that ships inside oMLX 0.7.3rc1 (`oqe_calibration_data.json`: chat, code, reasoning, tool calls and several languages). Almost everything else is 4-bit too; the routers and the other tensors the config lists at 8 bits stay at 8. It is standard MLX affine format, so MLX engines that support Gemma 4 can load the weights.
- **A Latin-script output head.** An extra file lists 162,489 of the 262,144 output tokens: those whose text is in the common Latin letters, plus the special and byte-fallback tokens (some rarer Latin letters are missing, see below). Lesto scores only those, which reads less memory per token and decodes faster. Nothing is deleted: the full table stays, and it is still used for reading input.

## Which languages the head suits

The head is on by default in Lesto with this checkpoint. Set `LESTO_LATIN_HEAD_OFF=1` to turn it off. Other engines do not use the list.

We translated one short English text into 28 languages with the head on and off, on this checkpoint with Lesto 0.33.0, at temperature 0 (always the most likely token) and without the drafter:

| Result | Languages |
|---|---|
| Identical replies | Italian, French, Spanish, Portuguese, Catalan, Romanian, German, Dutch, Swedish, Danish, Norwegian, Finnish, Polish, Czech, Slovak, Slovenian, Croatian, Hungarian, Estonian, Latvian, Lithuanian, Maltese, Irish, Welsh, Icelandic, Albanian, Turkish |
| Damaged by the head: turn it off | Vietnamese |

English and Italian were also identical on 40 longer replies, 20 in each language. That is a check of the head, not of how well the model writes each language.

**Some Latin letters are left out too.** The list does not hold the Vietnamese vowels with two marks, the Azerbaijani ə, or the dotted letters used to write Sanskrit, Arabic and Hebrew names (ṣ, ṃ, Ḥ). With the head on, a name that needs one can come out misspelled, also in an English or Italian reply.

**Other scripts need the head off.** With it on, a reply in another script comes out in Latin letters, emoji can turn into words or other emoji, and some of it can be wrong:

| Asked for | Head on | Head off |
|---|---|---|
| Russian | `Dobroye utro, kak vy sevodnya?` | `Доброе утро, как у вас сегодня дела?` |
| Chinese | `Zǎo'ān, nǐ jīntiān zěnmeyàng?` | `早上好，你今天怎么样？` |
| Arabic | `de sabah al-khair, kayfa haluka al-yawm?` | `صباح الخير، كيف حالك اليوم؟` |
| Greek | `Kalimera, pos eisai simera;` | `Καλημέρα, πώς είστε σήμερα;` |
| Three sea emoji | `waves 🪸 🤿 🪼` | `🌊🐚🐙` |

## Quality

It is still a lossy 4-bit quantization: replies are not word for word the source model's. It is closer to the source model than the standard 4-bit, measured as KL divergence of the next-token distribution, top 10 tokens, on 200 prompts (lower is closer):

| Checkpoint | KL to the source model |
|---|---:|
| `mlx-community` 4-bit | 0.308 |
| This one | 0.140 |
| `mlx-community` 8-bit | 0.023 |

All three were run through Lesto, not on the same day: the two `mlx-community` rows on 2026-11-06 with 0.15.1, this one on 2026-12-24 with 0.31.0 and the Latin-script head on. The previous version of this checkpoint gave 0.171 on both days, without the head on the first and with it on the second.

This one is lower than the standard 4-bit on 157 of the 200 prompts: 0.169 lower on average, 95% interval 0.106 to 0.239. KL does not say how replies read.

## Speed

[Lesto](https://github.com/fedeandri/lesto) 0.33.0 on 70 English and Italian conversations of three turns, prompts of about 1k, 8k and 16k tokens. One user at a time, greedy, on an M4 Pro with 20 GPU cores and 64 GB, macOS 26.7.2, measured 2026-12-27:

| Lesto 0.33.0 | Decode tok/s, 1k / 8k / 16k | First text s, 1k / 8k / 16k |
|---|---:|---:|
| This checkpoint, plain | 93.4 / 86.7 / 82.1 | 1.09 / 9.22 / 18.01 |
| This checkpoint + the standard drafter | 122.9 / 111.6 / 99.5 | 1.09 / 9.25 / 18.04 |
| `mlx-community` 4-bit, plain | 87.7 / 81.9 / 77.9 | 1.10 / 9.25 / 17.99 |
| `mlx-community` 4-bit + the standard drafter | 115.3 / 103.2 / 91.1 | 1.10 / 9.31 / 18.01 |

Decode is the median over all turns of that length whose reply has 64 tokens or more. First text is the median over the first turns, which read the whole prompt; on the later turns of a conversation it came after 0.23 to 0.36 seconds. The two checkpoints were measured in separate runs and write different replies. On each of them all 210 replies with the drafter are byte-identical to plain decoding. How to run it yourself: Lesto's `docs/benchmark.md`.

The speed difference should come almost all from the Latin-script head, which only Lesto uses: in a benchmark of 2026-11-06, the previous version of this checkpoint without the head ran at the same speed as the standard 4-bit on all six engines measured. So in another engine expect no speed gain from it; the closeness above was measured through Lesto only, and this version was not run in other engines. Several users at once were not measured.

## Using it

Download it into a folder of models, then point [Lesto](https://github.com/fedeandri/lesto) at that folder:

```bash
hf download xpressionist/lesto-gemma-4-26b-a4b-text-4bit --local-dir ~/models/lesto-gemma-4-26b-a4b-text-4bit
lesto serve --model-dir ~/models --host 127.0.0.1
```

## Licence

Apache License 2.0, the licence of the [source model](https://ai.google.dev/gemma/docs/gemma_4_license); see `LICENSE`. These files are modified from the source model: its weights are quantized as described above, and the output-token list is added. The rounding was weighted on the calibration text that ships with oMLX (Apache-2.0); its authors do not say where that text comes from. None of that text is in these files, and we added no data of our own.
