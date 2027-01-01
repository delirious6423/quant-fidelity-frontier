---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
- gguf
- llama.cpp
---

# Qwen3.8-27B GGUF, Q4

A Q4 file for stock llama.cpp, the size of Unsloth's current one. Its KL divergence from the original model is
**about 10% lower than Unsloth's on web text and on chat with thinking off,** 6% lower on coding answers and level on
chat with thinking on. Benchmarks and real bug-fixing tasks show no difference between the two. Where ours is worse, this page says so. There is no
Q3 yet: ours still failed one of our tests (see Limits).

| file | size | bits per weight in the layers | compared with |
|---|---|---|---|
| `Qwen3.8-27B-D-Q4_K_XL.gguf` | 17.66 GB | 5.10 | Unsloth UD-Q4_K_XL, 17.66 GB (5.10) |

Unsloth's file here is their Dynamic 3.1 version of November 2026
([revision `4af51b35`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9)).
It was the best we could find at this size. "D" in the file name is for dynamic: each tensor gets its own type.

- **More:** [DETAILS.md](DETAILS.md) has all results for this model, with
  intervals and cost. [METHOD.md](METHOD.md) explains how our files are made
  and tested, for all our models.
- A technical report and a cleaned-up implementation are in preparation. This
  page will link to them.

## How close it is to the original

KL divergence from the original (BF16) model, **ours ÷ Unsloth's: below 1 means
ours is closer.** 95% intervals in brackets.

| text | ours ÷ Unsloth's |
|---|---|
| web text in five languages, code and maths | 0.902 (0.860–0.946) |
| the model's own chat replies, thinking on | 0.990 (0.962–1.018): level |
| the model's own chat replies, thinking off | 0.900 (0.871–0.929) |
| the model's own answers to coding prompts, thinking off | 0.939 (0.923–0.955) |

In absolute terms, the KL on the web text is 0.0061 nats per token for our file and 0.0068 for Unsloth's.

**Benchmarks can't tell the two files apart.** On MMLU-Pro, GSM8K and IFEval no
difference between them is larger than its noise. Against the original, ours
loses a little on MMLU-Pro (0.4 points).

**On real bug-fixing tasks we see no difference between our file and Unsloth's.**
Thinking off, one run per task:

| file | native tool calls, solved of 200 | plain-text agent, solved of 50 |
|---|---|---|
| ours | 117 | 26 |
| Unsloth UD-Q4_K_XL | 117 | 25 |
| Q8_0, for comparison | 115 | 26 |

Ours minus Unsloth's is 0 points (−4.5 to +4.5) with native tool calls and +2
(−6 to +10) with the plain-text agent.

## Where ours is not better

- **Chat with thinking on:** level with Unsloth's.
- **The first 32 tokens:** ours follows the original longer on 700 coding and
  long-document prompts, but not on a second set of 300.
- **Agent transcripts written by other models:** 1.28 (1.14–1.44) on 24
  OpenHands transcripts, so worse, though both files are very close to the
  original there (KL 0.0016 against 0.0012). On 24 SWE-agent transcripts there is no clear difference: 1.03
  (0.76–1.39).

## Ending turns: read this if you run agents

In a plain-text agent session with thinking off, the original model sometimes
describes the next step and stops without giving the command. Quantizing can
change how often. On 480 turns per file:

| | turns cut short |
|---|---|
| the original | 7.3% |
| ours | 7.1% |
| Unsloth UD-Q4_K_XL | 6.0% |

**Our file's rate is almost the original's** (−0.2 points, −2.9 to +2.5), and Unsloth's isn't clearly different
either. With thinking on, none of the three cut any of 96 turns short.

[DETAILS.md](DETAILS.md) has the intervals.

## Running it

```
hf download sliedes/Qwen3.8-27B-GGUF Qwen3.8-27B-D-Q4_K_XL.gguf --local-dir .
llama-server -m Qwen3.8-27B-D-Q4_K_XL.gguf -c 16384
```

It is a standard GGUF file for stock llama.cpp, **b9180 (16 May 2026) or
newer**: it includes the model's extra prediction layer (MTP), which older
versions refuse to load. On an RTX 4090 it writes about 47 tokens/s,
within 1–2% of Unsloth's file.

- **Thinking is on by default.** `--reasoning off` switches it off for the server, and
  `"chat_template_kwargs": {"enable_thinking": false}` for one request.
- **MTP:** we checked that the file loads, but haven't tested writing with the MTP layer (`--spec-type draft-mtp`).
- **Chat template:** the original model's own, unchanged. Ordinary chats and tool
  calls come out the same as with the one in Unsloth's file, but ours refuses a
  second system message, which theirs merges into the first. If your client runs
  into that, pass a different template with
  `--chat-template-file`.
- **Text only:** we ship no vision file (mmproj) and haven't tested images.

## What differs from the shared method

- **Calibration** also used the model's replies with thinking off, and repo-level
  coding prompts with its first, usually short, replies.
- **No agent transcripts** were used to make this file (step 4 of the method).
- **Healing did little for this file:** the best state came after about 0.2M of the
  2M tokens and lowered the KL by less than 1%.
- **One rule changed along the way:** at first we compared turn endings with
  Unsloth's file, then with the original. We made that change before this file's
  turns were counted.
- `calibration-manifest.json` lists the calibration sources, with
  revisions, licences and hashes.

## Limits

- **The agent benchmark is narrow:** one agent program in two modes, thinking off,
  Python repositories, one run per task, and only 50 tasks in plain-text mode. The
  original itself was too large for it, so Q8_0 is there for comparison. No turn was cut
  short in its plain-text runs, with any file; the turn endings above come
  from another agent's format, where the original does it too.
- Agent behaviour was tested on software engineering only.
- We held back our Q3 and Q2 files. On average they were closer to the original than
  Unsloth's, or level with them, but they failed our agent-turn tests: they ended turns in places where the original
  doesn't. Unsloth's Q3 did so as well on the set where our last Q3 failed; our standard is the original. Our usual averages and benchmarks had not shown this. This Q4 passed the
  same tests, but other faults of this kind may exist in text we haven't tested.

## Changes

- **30 December 2026:** Documentation only. METHOD.md now also says how much of the calibration text overlaps with the test, for the Qwen3.5 files.
- **27 December 2026:** First release.

## Credits

Qwen team for the model, llama.cpp and ggml, and Unsloth for the files we
compare with. Data and benchmarks are credited in METHOD.md.
