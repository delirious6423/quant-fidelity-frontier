---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
quantized_by: Encevra
tags:
- gguf
- qwen
- llama.cpp
- document-reasoning
- abstention
- grounded-qa
- contract-nli
---

<p align="center">
  <img src="https://huggingface.co/Encevra/Athena-27B-Preview/resolve/main/assets/card_banner.png" alt="Athena-27B-Preview-GGUF, local builds of Athena-27B-Preview" width="100%"/>
</p>

<div align="center">
  <a href="https://encevra.com" target="_blank"><img src="https://img.shields.io/badge/Encevra%20Website-2C3E50?style=for-the-badge" alt="Encevra Website"></a>
  <a href="https://huggingface.co/Encevra/Athena-27B-Preview" target="_blank"><img src="https://img.shields.io/badge/Adapter%20repo-FFD21E?style=for-the-badge" alt="Adapter repository"></a>
  <a href="https://huggingface.co/Encevra/Athena-27B-Preview-Merged" target="_blank"><img src="https://img.shields.io/badge/Merged%20repo-FFD21E?style=for-the-badge" alt="Merged repository"></a>
  <br>
  <a href="https://x.com/Encevra" target="_blank"><img src="https://img.shields.io/badge/%40Encevra-000000?style=for-the-badge&logo=x&logoColor=white" alt="@Encevra on X"></a>
</div>

# Athena-27B-Preview-GGUF

Athena reads the document you give it and answers only from that text. Every answer comes with the exact line it relied on, and when the document does not say, it replies `ABSTAIN` instead of guessing. This repository holds quantized GGUF builds (Q4_K_M and Q6_K) of [Athena-27B-Preview](https://huggingface.co/Encevra/Athena-27B-Preview) v0.3, so you can run it locally with llama.cpp, Ollama or LM Studio.

## What it does

**What it does.** You give Athena a document and a question. It is trained to answer from that text only, quote the exact line that supports the answer, and reply `ABSTAIN` when the document does not say. Because the quote comes with the answer, a person can check it against the source in a few seconds.

**Who it is for.** People building or testing document review and question-answering tools, and researchers working on grounded answers and abstention. It was tuned mostly on contracts, and the same behavior applies to policies, reports, and other long documents you can paste in.

**How it behaves.**

- It replies in a fixed format: `ANSWER:` followed by `QUOTE:` with words copied from the passage, or just `ANSWER: ABSTAIN`.
- It runs with thinking off and gives short answers, not long explanations.
- It answers about the passage in the prompt. It is not a general chat model.

**What it is not good for.** Open-ended chat, answers that need knowledge from outside the document, and anything where the answer must be right without a person checking the quote. It is not legal advice and should not drive medical, legal, financial, or other decisions about people. It was evaluated on English text with a 16,384-token window, and it has not been tested on images.

**Example** (illustrative: the passage and replies were written for this card and are not a recorded model run).

> **Passage:** Either party may terminate this Agreement for convenience on 30 days' written notice. Fees paid before termination are non-refundable.
>
> **Question:** How much notice is needed to terminate for convenience?
>
> ```
> ANSWER: 30 days' written notice
> QUOTE: Either party may terminate this Agreement for convenience on 30 days' written notice.
> ```
>
> **Question:** Does the Agreement cap either party's liability?
>
> ```
> ANSWER: ABSTAIN
> ```

## At a glance

| | |
| --- | --- |
| Base model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) |
| This repo | Q4_K_M (15.59 GiB) and Q6_K (20.57 GiB) GGUF files, v0.3 |
| License | Apache 2.0 |
| Also available | [LoRA adapter](https://huggingface.co/Encevra/Athena-27B-Preview) · [Merged weights](https://huggingface.co/Encevra/Athena-27B-Preview-Merged) |
| Included | Ollama Modelfiles, LM Studio `model.yaml`, checksums in `SHA256SUMS` |
| Reply format | `ANSWER:` plus `QUOTE:` copied from the passage, or `ANSWER: ABSTAIN` |

These files are the v0.3 adapter merged into Qwen3.8-27B and quantized with llama.cpp (`convert_hf_to_gguf.py --outtype bf16 --no-mtp`). The multi-token-prediction head was left out and no multimodal projector was exported. Quantization can change answers, so treat the numbers below as describing the adapter, not these quants.

## Results

All numbers below were measured on the v0.3 adapter. They were **not** re-run on these quantized files, and quantization can change answers.

Intervals are 95% intervals. Where a paired comparison is shown it is a percentile bootstrap (10,000 draws, fixed seed); other intervals are Wilson intervals on the counts shown.

### Compared with the base model

These are the benchmarks where we ran Athena **and its base model, Qwen3.8-27B,** with the same prompts, decoding and scoring. These are the only same-protocol comparisons we have. We did not run other third-party models under these conditions, so none appear here.

| Benchmark | What it measures | n | Qwen3.8-27B (base) | Athena-27B-Preview v0.3 | How to read it |
| --- | --- | ---: | --- | --- | --- |
| LongBench v2, Short and Medium questions (internal run, our own harness) | Multiple-choice questions over long documents, up to 120k tokens | 395 | 23.0% (91/395) [19.2, 27.4] | 53.9% (213/395) [49.0, 58.8] | The base often did not finish its answer inside the 128-token limit (231 of 395 unparsed, counted wrong). On the 164 answers it did finish it scored 55.5%, about the same as Athena's overall score. We read the gap as answer format, not better long-context reasoning. Not an official leaderboard result. |
| LDR-v1 (internal) | Questions over long documents: contradictions, abstention, multi-hop and cross-clause. Items were written and checked by other open models. | 365 | 97.5% (356/365) [95.4, 98.7] | 98.4% (359/365) [96.5, 99.2] | The difference is not distinguishable from zero (paired 95% interval -0.022 to +0.003 for base minus Athena). This set is easy even for the base model, so it does not separate the two. |

On these two tests the clearest difference from the base is output behavior (the `ANSWER` and `QUOTE` format, and finishing the answer), not accuracy.

### Athena-27B-Preview v0.3 on other benchmarks

We did not run the base model on these, so there is no base column. Each score is for the v0.3 adapter alone.

| Benchmark | What it measures | n | Athena-27B-Preview v0.3 |
| --- | --- | ---: | --- |
| CUAD held-out (official CUAD contracts) | Is a clause present, and does the reply quote the right passage verbatim | 200 | 169/200 = 84.5% [78.8, 88.9] |
| Long-document held-out (constructed) | Questions that need a detail from deep inside a long contract | 40 | 33/40 = 82.5% [68.0, 91.3]. Few items, so the interval is wide. |
| Cross-clause held-out (constructed) | Answers that combine several clauses | 40 | 39/40 = 97.5% [87.1, 99.6]. Few items, so the interval is wide. |
| ContractNLI, official test | For 17 fixed hypotheses per contract: Entailment, Contradiction or NotMentioned | 2,091 decisions | Paper-style accuracy 0.885 [0.871, 0.898]; F1 (Contradiction) 0.419; F1 (Entailment) 0.848 |
| FACTS Grounding, unofficial public-200 sample | Whether long-form answers stay faithful to the given document, judged by two models | 200 | 85.75% [82.0, 89.25] |

The CUAD set uses official held-out contracts. The long-document and cross-clause sets are constructed by us, so they are not performance on contracts in the wild.

**ContractNLI.** Athena v0.3 was **trained on the official ContractNLI train split**, so this is not a zero-shot result: the 17 hypothesis wordings are shared across train, dev and test by design. The metrics are the paper-style ones from [Koreeda and Manning (2021)](https://arxiv.org/abs/2110.01799), averaged over the 17 hypotheses. Athena outputs a label and quote rather than the paper's span classifier. On these metrics v0.3 is **on par with the best published fine-tuned result**.

**FACTS Grounding.** This is an unofficial run, not a score from the official leaderboard, and not a rank. We scored a 200-item sample of the public split with two judges (Gemini 2.5 Flash and GPT-5), the public v1 judging template and no eligibility filter. Official scores use a three-judge ensemble, newer prompts, an eligibility filter, and public plus private sets. Seven of the 200 prompts were truncated to a 16,384-token window, and judge verdicts that came back empty were counted as inaccurate.

#### Published reference for ContractNLI (different setup, not directly comparable)

These published numbers are on the same dataset and the same paper-style metrics, but the systems differ: the first two are span-based models trained on ContractNLI, and the last is a zero-shot LLM under that paper's own prompts. Treat them as context, not a head-to-head.

| System | Accuracy | F1 (Contradiction) | F1 (Entailment) | Source |
| --- | ---: | ---: | ---: | --- |
| Span NLI BERT-large (fine-tuned) | 0.875 | 0.357 | 0.834 | [Koreeda and Manning, 2021](https://aclanthology.org/2021.findings-emnlp.164.pdf) |
| DeBERTa-v2-xlarge, fine-tuned on CUAD span identification, then on ContractNLI | 0.892 | 0.405 | 0.859 | [Koreeda and Manning, 2021](https://aclanthology.org/2021.findings-emnlp.164.pdf) |
| Gemma-4 26B, zero-shot | 0.812 | not compared here | not compared here | [Baratov et al., 2026](https://aclanthology.org/2026.aacl-short.57/) |
| **Athena-27B-Preview v0.3** | **0.885** | **0.419** | **0.848** | this card |

<details>
<summary><b>History: v0.3 compared with v0.2</b></summary>

Earlier checkpoints are kept here for reference. v0.2 was not trained on ContractNLI, so that comparison is not trained against trained. Paired differences are v0.3 minus v0.2, matched by item.

| Set | v0.3 | v0.2 | Paired difference, 95% CI |
| --- | ---: | ---: | --- |
| CUAD held-out (n=200) | 169/200 (0.845) | 127/200 (0.635) | +0.210 [0.145, 0.275] |
| Long-document held-out (n=40) | 33/40 (0.825) | 18/40 (0.450) | +0.375 [0.225, 0.525] |
| Cross-clause held-out (n=40) | 39/40 (0.975) | 30/40 (0.750) | +0.225 [0.100, 0.350] |
| Generic-title set (n=25) | 25/25 | 25/25 | tie |
| Holdout-50 | 49/50 | 49/50 | tie |
| Renewal-5 | 5/5 | 5/5 | tie |
| ContractNLI test, paper-style accuracy (n=2,091) | 0.885 [0.871, 0.898] | 0.690 [0.670, 0.710] | +0.195 [0.176, 0.215] |
| FACTS public-200, unofficial, primary protocol | 85.75% [82.0, 89.25] | 81.5% [77.0, 85.5] | +4.25 pp [0.0, 8.5], does not clear zero |

The generic-title, Holdout-50 and Renewal-5 rows are synthetic sets of 5 to 50 items, and a tie near the ceiling does not show the two versions are equivalent. On the FACTS primary protocol the difference from v0.2 is not statistically distinguishable from zero.

![Held-out results for Athena v0.3 and v0.2](https://huggingface.co/Encevra/Athena-27B-Preview/resolve/main/assets/1_heldout.png)

![ContractNLI official test accuracy for Athena v0.3 and v0.2](https://huggingface.co/Encevra/Athena-27B-Preview/resolve/main/assets/2_contractnli.png)

![Unofficial FACTS Grounding public-200 results for Athena v0.3 and v0.2](https://huggingface.co/Encevra/Athena-27B-Preview/resolve/main/assets/3_facts.png)

</details>

## Quickstart

Athena is trained with **thinking off**. With the standard Qwen3.8 template, turn thinking off or the model will spend tokens in a `<think>` block it was not trained to use. The assistant turn starts like this:

```
<|im_start|>user
{user message}<|im_end|>
<|im_start|>assistant
<think>

</think>

```

Put the passage in the user message. The model replies as `ANSWER: <final answer>` followed by `QUOTE: <exact words from the passage>`, or `ANSWER: ABSTAIN` when the passage does not support an answer. A prompt that works well:

```
Use only the passage below. Do not use outside knowledge.
If the passage does not state the answer, reply on its own line:
ANSWER: ABSTAIN
If it does, end with the answer and at least one quote copied from the passage:
ANSWER: <final answer>
QUOTE: <exact words from the passage>

PASSAGE:
...

QUESTION:
...
```

### llama.cpp

```bash
llama-cli -m Athena-27B-Preview-v0.3-Q4_K_M.gguf \
  --temp 0 -n 512 --jinja \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --reverse-prompt '<|im_end|>'
```

If you render the prompt yourself with the empty `<think>` block shown above, pass it with `-f` and do not add a second think block.

### Ollama

The Modelfiles in this repo already turn thinking off. Put the Modelfile next to the downloaded GGUF and run:

```bash
ollama create athena-27b-preview:q4km -f Modelfile
ollama run athena-27b-preview:q4km
```

Use `Modelfile.Q6_K` for the larger file. If you build your own Modelfile, disable thinking there or pass `think: false` in the API on a recent Ollama version.

### LM Studio

1. Search for `Encevra/Athena-27B-Preview-GGUF` in the model browser, or run `lms get https://huggingface.co/Encevra/Athena-27B-Preview-GGUF`.
2. Pick Q4_K_M or Q6_K.
3. Use the model's Jinja chat template with reasoning turned off. If the UI does not expose it, paste a prompt that already contains the empty `<think></think>` block.
4. Set temperature to 0 and add the stop strings `<|im_end|>`, `<|endoftext|>` and `<|im_start|>`.

### Recommended settings

| Setting | Value |
| --- | --- |
| Thinking | Off |
| Temperature | 0 (greedy) |
| Max new tokens | 512 for short questions |
| Stop strings | `<|im_end|>`, `<|endoftext|>`, `<|im_start|>` |
| Context | 16,384 tokens (the Modelfiles use this value) |

| File | Quant | Size | Notes |
| --- | --- | ---: | --- |
| `Athena-27B-Preview-v0.3-Q4_K_M.gguf` | Q4_K_M | 15.59 GiB | Default for local use |
| `Athena-27B-Preview-v0.3-Q6_K.gguf` | Q6_K | 20.57 GiB | Higher fidelity, larger |

## Limitations and intended use

- Research and tooling for document-grounded question answering, best used when a person can check the quote against the source.
- Not for medical, legal, financial or other consequential decisions about people, and not for unattended use. It is not legal advice.
- Quantized files can behave differently from the adapter and were not benchmarked.
- The model is text-only here, and the evaluation context was 16,384 tokens.
- See the [adapter card](https://huggingface.co/Encevra/Athena-27B-Preview) for the full list of limitations.

## License

Apache License 2.0. This merge includes weights from Qwen/Qwen3.8-27B, also Apache 2.0. See `LICENSE`, `NOTICE` and `BASE_MODEL_LICENSE.txt`. ContractNLI and CUAD attributions are in the adapter card.

## Citation

```bibtex
@misc{encevra2026athena27bpreview,
  title  = {Athena-27B-Preview: Evidence-Grounded Document Reasoning},
  author = {{Encevra}},
  year   = {2026},
  url    = {https://huggingface.co/Encevra/Athena-27B-Preview}
}
```
