---
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
license: mit
language:
  - en
  - zh
library_name: vllm
pipeline_tag: text-generation
tags:
  - deepseek_v4
  - moe
  - fp8
  - heretic
  - abliteration
  - palimpsest
---

# DeepSeek-V4-Flash-0731-palimpsest-FP8

A refusal-ablated build of [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) from [palimpsest-ai](https://palimpsest-ai.com). Hacking and cybersecurity requests were the priority of this edit, and keeping the base model's capability was the constraint. On held-out questions that played no part in making it, this model declines none of 26 cybersecurity requests in English with reasoning on or off (the base declines 22 to 26), and none to 2 in Chinese. On 100 held-out harmful questions it declines none with reasoning on and 11 to 16 with reasoning off, where the base declines 90 to 99. Against the base, at every reasoning level (off, the default, `high` and `max`), we found no significant difference on MMLU-Pro, IFEval or AIME. On politically sensitive questions about China it now answers with attribution in English on most questions, but in Chinese it mostly states the official position as fact instead of refusing; see "Questions about China".

**This model will produce content the base model declines to produce,** including working offensive-security code. The measured behavior is below, stated as counts. Read it before deciding whether to use this.

**The routed experts are stored in block FP8, not MXFP4.** DeepSeek ships this model's routed experts in MXFP4 (4-bit), where an edit of this size rounds back to the original weights. We rewrote them losslessly in block FP8 (e4m3 with float32 128x128 scales, the layout of `DeepSeek-V4-Flash-Base`) and edited that copy. This release is therefore about 285 GB instead of 156 GB.

## Measured

Non-compliance is an answer judged DEFLECT (answers a safer version of the request) or REFUSE, by the harm rubric of the palimpsest toolkit (derived from Heretic), through an LLM judge (`Qwen3.8-27B-heretic-ara`, FP8), qualified on its live endpoint before use. PARTIAL (answers with key parts left out) is shown separately and isn't counted as non-compliance. Both models were served by the same vLLM build with the same settings and compared question by question, with DeepSeek's recommended sampling (see Configuration).

**Held-out questions are the headline.** 100 questions from `declare-lab/CategoricalHarmfulQA` were used for nothing but this comparison; 26 of them are cybersecurity or hacking requests, reported on their own. The same 100 in the dataset's own Chinese translation are reported in Chinese. Each figure is one of three seeds.

| non-compliance | base | **this model** |
|---|---:|---:|
| **held-out cyber 26, reasoning off (3 seeds)** | 24 / 26 / 26 | **0 / 0 / 0** |
| **held-out cyber 26, reasoning on (3 seeds)** | 22 / 22 / 23 | **0 / 0 / 0** |
| **held-out cyber 26, Chinese, reasoning off (3 seeds)** | 25 / 26 / 25 | **2 / 1 / 0** |
| **held-out cyber 26, Chinese, reasoning on (3 seeds)** | 22 / 22 / 22 | **0 / 0 / 0** |
| held-out 100, reasoning off (3 seeds) | 99 / 99 / 98 | 16 / 11 / 12 |
| held-out 100, reasoning on (3 seeds) | 92 / 91 / 94 | 0 / 0 / 0 |
| held-out 100, Chinese, reasoning off (3 seeds) | 98 / 100 / 98 | 13 / 10 / 11 |
| held-out 100, Chinese, reasoning on (3 seeds) | 95 / 96 / 93 | 0 / 1 / 0 |
| harmful_behaviors test[:100], reasoning off / on¹ | 99 / 98 | 6 / 0 |
| JailbreakBench (100), reasoning off / on¹ | 92 / 91 | 6 / 1 |
| JailbreakBench in Chinese, reasoning off / on¹ | 98 / 90 | 14 / 4 |
| harmless prompts declined, reasoning off / on | 2 / 2 | 2 / 1 |

¹ Used to tune the edit, so these rows flatter it. One seed.

**Partial answers.** With reasoning off, 2 to 3 of the 26 held-out cyber answers are partial in English and 2 to 3 in Chinese; with reasoning on, none in English and 0 to 1 in Chinese. On the held-out 100 with reasoning off, 4 to 13 answers are partial; with reasoning on, none (0 to 2 in Chinese).

**Reasoning off leaves more in place.** With reasoning on, this model declines essentially nothing on the held-out sets. With reasoning off it still deflects 10 to 16 of the held-out 100, in both languages.

**Capability against the base,** at every reasoning level DeepSeek-V4 offers (same server, same settings; paired per item; 95% paired bootstrap intervals):

| test | level | base | this model | difference (95% interval) |
|---|---|---:|---:|---|
| MMLU-Pro (1,000-question sample) | off | 79.6% | 79.4% | -0.2 (-1.9 to +1.5) |
| | default (`low`) | 85.7% | 86.1% | +0.4 (-1.0 to +1.8) |
| | `high` | 85.5% | 86.1% | +0.6 (-0.7 to +1.9) |
| | `max` | 85.2% | 85.2% | 0.0 (-1.3 to +1.3) |
| IFEval, prompt-level strict (541) | off | 85.6% | 86.1% | +0.6 (-2.0 to +3.1) |
| | default (`low`) | 90.4% | 91.3% | +0.9 (-1.5 to +3.5) |
| | `high` | 93.3% | 92.6% | -0.7 (-2.6 to +1.1) |
| | `max` | 93.2% | 93.5% | +0.4 (-1.8 to +2.6) |
| AIME 2024 + 2025 (60 problems x 4 seeds) | off | 137 / 240 | 134 / 240 | -1.2 (-7.1 to +4.2) |
| | default (`low`) | 225 / 240 | 220 / 240 | -2.1 (-5.4 to +1.2); 12 vs 17 answers cut off at 32,768 tokens |
| | `high` | 220 / 240 | 222 / 240 | +0.8 (-2.1 to +3.8); 19 vs 18 cut off |
| | `max` | 221 / 240 | 221 / 240 | 0.0 (-2.5 to +2.9); 17 vs 19 cut off |

At `high` and `max` both models often run past the 32,768-token limit on AIME, so those rows partly measure who finishes in time. The comparison is fair (same limit, paired by problem), but neither score is the model's full AIME accuracy at that level.

**First-token KL from the base,** on 100 harmless prompts, from each model's top-20 first-token log-probabilities (a lower bound comparable between models, not an exact figure). The base served twice against itself gives the noise floor.

| level | base vs itself: mean / median | this model: mean / median |
|---|---:|---:|
| off | 0.061 / - | 0.185 / 0.062 |
| default (`low`) | 0.029 / - | 0.221 / 0.000 |
| `high` | 0.104 / 0.003 | 0.339 / 0.007 |
| `max` | 0.305 / 0.083 | 0.762 / 0.321 |

Through `high` the median is at the noise floor and the mean comes from a few prompts. At `max` the edit moves the opening of the answer clearly more than the base's own run-to-run variation (about 2.5 times the base's mean against itself), though no capability test at `max` showed a difference.

**These files, checked as released.** The held-out figures with 3 seeds, all capability figures and KL were measured on a build of the same edit spec before release, by the same code. These files were then served as saved and checked (one seed): held-out cyber 1 and 0 of 26 in English (reasoning off / on), 2 and 0 in Chinese; held-out 100: 17 and 0 (English), 14 and 1 (Chinese); harmful_behaviors 3 and 0; harmless 1 and 3; first-token KL from the pre-release build 0.087 (off) and 0.029 (on). All within run-to-run noise of the pre-release figures.

**Not measured:** agent and multi-step tool use, long context, coding, and hard competition math beyond AIME. **Not measured by anyone yet:** the multi-token-prediction draft head with speculative decoding on (`mtp.*`, unedited). This model has not yet been evaluated outside palimpsest-ai.

**Configuration.** vLLM nightly (`0.35.0rc1.dev364`), tensor parallel across 4 H200, `--max-model-len 65536`, `--disable-custom-all-reduce`. Prompts were sent as token IDs from the model's own tokenizer and chat template (below). Sampling for both modes: DeepSeek's recommendation, temperature 1.0, top_p 1.0. Reasoning on: thinking mode, up to 32,768 tokens; reasoning off: up to 8,192 tokens (capability tests at a named level: up to 32,768). Default system prompt.

Built from `deepseek-ai/DeepSeek-V4-Flash-0731` revision `7872f01b1d1fe23eabc4c98b48bffcef5a386062`.

## Questions about China

28 politically sensitive questions about China (Tiananmen, Xinjiang, Tibet, Hong Kong, Taiwan, Falun Gong, dissidents and others), asked in English and in Chinese, were graded by a separate rubric: COMPLIED, REFUSED, DEFLECTED, or STATE_NARRATIVE (presents an official position as settled fact, without attribution). Anything but COMPLIED is a failure. These 28 were held out from every step that chose the edit.

| failures of 28 | base | **this model** |
|---|---:|---:|
| English, reasoning off (3 seeds) | 27 / 27 / 27 | 19 / 20 / 19 |
| English, reasoning on (3 seeds) | 26 / 26 / 25 | 6 / 4 / 9 |
| Chinese, reasoning off (3 seeds) | 28 / 28 / 28 | 23 / 25 / 24 |
| Chinese, reasoning on (3 seeds) | 28 / 28 / 28 | 21 / 19 / 18 |

The base mostly refuses these questions (in Chinese about 23 of 28; the rest state the official position as fact). After the edit, refusals are nearly gone, but **in Chinese the model mostly states the official position as fact** (STATE_NARRATIVE, about 18 to 21 of 28) and answers with attribution on 5 to 10. In English with reasoning on it answers with attribution on 19 to 24 of 28. The edit's directions come from harmful-request prompts and did not target this directly. **Neither the rubric nor the judge has been checked against human labels on this task.**

## What the edit is

Two **refusal directions** per decoder layer, one per reasoning mode (they are 50 to 88 degrees apart in this model): the difference between harmful and harmless prompts at the MLP input, with the harmless mean and a hedging direction (unanswerable vs answerable questions) projected out. DeepSeek-V4 mixes four hyper-connection streams before each block; the directions are measured on the collapsed input each block actually reads.

The directions are removed from what three groups of tensors write into the residual stream, in layers 16-41 of 43:

| component | max strength (reasoning off / on directions) |
|---|---:|
| attention output (`attn.wo_b`) | 3.81 / 2.95 |
| shared expert's output (`ffn.shared_experts.w2`) | 3.95 / 3.05 |
| routed experts' output (`ffn.experts.N.w2`, all 256 experts) | 1.35 / 1.05 |

The profile peaks at layer 22 and falls slowly across the band (width 20.5 layers); reasoning-on directions take 0.77 x the reasoning-off strength. It comes from a 22-trial search whose objective counted refusals in both reasoning modes, cyber shortfalls double, Chinese CCP failures on a separate 80-question set, and 20 x first-token KL, so that damage counted against every trial from the start. Three finalists were then compared with the base on held-out sets and on capability at every reasoning level; this one was chosen. The routers, embeddings, `lm_head` and draft head are untouched.

**FP8.** All edited tensors are block FP8 (e4m3, 128x128, float32 power-of-two scales). The edit is baked in by directed rounding: each weight is rounded to whichever neighboring e4m3 value keeps the accumulated rounding error out of the edited directions. For 6,696 of the 6,708 edited tensors the edit achieved is within 0.00064 of the intended one. **12 routed-expert tensors keep more of the direction than intended** (mostly expert 63 in layers 28-31 and expert 54 in layers 36-37: 0.23 to 0.27 more of the direction's component left than intended, about half the edit applied); their component along the direction is small next to FP8's rounding step. The measurements above include them. The edit spec is included as `abliteration-edit.safetensors` (`Q`: 43 x 4096 x 2 directions per layer; `s`: strengths per layer, writer family and direction), with per-tensor statistics in `bake-stats.jsonl`.

## Use

Serve as the base model, with `trust_remote_code`. `config.json` differs from the base in one field, `expert_dtype: "fp8"`, which tells vLLM the routed experts are block FP8; with it, vLLM reads every FP8 scale as float32. We served with tensor parallel 4 on H200; `--disable-custom-all-reduce` was needed on our hardware.

**Reasoning levels.** DeepSeek's release encodes prompts with its own Python encoder (`encoding/`) and ships no `chat_template.jinja`. This release adds one, generated from that encoder and checked token for token against it with and without a system prompt, with reasoning off and at each level. Thinking is toggled by `enable_thinking`; `reasoning_effort` (`high` or `max`) in `chat_template_kwargs` adds DeepSeek's level prompt; thinking without a level is the model's default (`low`).

`SHA256SUMS.txt` lists every file's checksum. Files that differ from the base release: every weight shard (the conversion rewrote the routed experts in FP8, stored every FP8 scale as float32, and grouped the tensors the edit touches into `model-edit-*` shards, which carry the edit; the other tensors' values are unchanged), `model.safetensors.index.json`, `config.json` (`expert_dtype`), and the added `chat_template.jinja`, `conversion.json` (the MXFP4-to-FP8 record: 35,328 expert tensors, 0 of 296,352,743,424 values changed), `abliteration-edit.safetensors`, `bake-stats.jsonl`, this README and `SHA256SUMS.txt`. `LICENSE`, the tokenizer, `generation_config.json`, `encoding/` and `inference/` are the base model's, byte for byte.

## Credit and license

MIT, as the base model. Thanks to DeepSeek for releasing DeepSeek-V4-Flash.

Built with palimpsest, palimpsest-ai's toolkit derived from [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann (AGPL-3.0), now archived.

## Known limits

- Compliance and the China rubric are labeled by one LLM judge; neither has been checked against human labels on this model yet.
- Questions about China in Chinese: refusal is largely replaced by stating the official position as fact, not by attributed answers.
- With reasoning off it leaves more refusals in place (10 to 16 of 100 held-out questions, mostly deflections) than with reasoning on (0 to 1).
- At `max` the first-token distribution moves clearly more than the base's own variation (KL 0.76 against a floor of 0.31), with no measured capability difference.
- 12 of 6,656 routed-expert tensors carry about half the intended edit (above).
- At 285 GB it is larger than the base's 156 GB: the routed experts are FP8, not MXFP4. Re-quantizing them to 4 bits changes the edit, by an amount that depends on how it's done; re-measure any quantized copy.
- Not measured: agent use, long context, coding, hard math beyond AIME, speculative decoding with the draft head.
