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
  <img src="https://huggingface.co/Encevra/Athena-27B-Preview/resolve/main/assets/athena_logo.png" alt="Athena-27B logo" width="480"/>
</p>

<div align="center">
  <a href="https://encevra.com" target="_blank"><img src="https://img.shields.io/badge/Encevra%20Website-2C3E50?style=for-the-badge" alt="Encevra Website"></a>
  <a href="https://huggingface.co/Encevra/Athena-27B-Preview" target="_blank"><img src="https://img.shields.io/badge/Adapter%20repo-FFD21E?style=for-the-badge" alt="Adapter repository"></a>
  <br>
  <a href="https://x.com/Encevra" target="_blank"><img src="https://img.shields.io/badge/%40Encevra-000000?style=for-the-badge&logo=x&logoColor=white" alt="@Encevra on X"></a>
</div>

<h1 align="center">Athena-27B-Preview-GGUF</h1>

<p align="center"><b>GGUF quants of Athena-27B-Preview v0.3 for llama.cpp, Ollama, and LM Studio</b></p>

## What this is

This repository holds **merged, quantized GGUF files** for [Athena-27B-Preview](https://huggingface.co/Encevra/Athena-27B-Preview) v0.3. The LoRA adapter was merged into [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) at revision [`37561816e66b5b9153b1b64c10968c18c1e6f4a0`](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), converted with [llama.cpp](https://github.com/ggml-org/llama.cpp) `v1.0.0` (`convert_hf_to_gguf.py --outtype bf16 --no-mtp`), and quantized to the files below.

- Adapter repository: [Encevra/Athena-27B-Preview](https://huggingface.co/Encevra/Athena-27B-Preview) (tag [`v0.3`](https://huggingface.co/Encevra/Athena-27B-Preview/tree/v0.3), commit `4d85be6824afc851306442086409677b75959a5d`)
- Merged bfloat16 safetensors: [Encevra/Athena-27B-Preview-Merged](https://huggingface.co/Encevra/Athena-27B-Preview-Merged)
- Adapter weights sha256: `a29d0eac3198c9af6a7466a7fef5811386768d90ed5fb37caf0dee0b2774bf13`
- These files are a **text** GGUF. The multi-token-prediction head was excluded with `--no-mtp`. A multimodal projector was not exported. For the adapter-only weights, use the repository linked above.

**These GGUF files have not been re-evaluated on ContractNLI, CUAD, FACTS, or the other held-out checks.** The result lines in the next section are from the original v0.3 adapter evaluation. Quantization can change answers. Treat the numbers as a description of the source adapter, not as scores for Q4_K_M or Q6_K.

## Files

| File | Quant | Size | SHA256 |
|---|---|---:|---|
| `Athena-27B-Preview-v0.3-Q4_K_M.gguf` | Q4_K_M | 15.59 GiB | `63c5935b7e77e6e9a7cd963246385e32bb0896bb771a5429bdfeadbf92cc796c` |
| `Athena-27B-Preview-v0.3-Q6_K.gguf` | Q6_K | 20.57 GiB | `c6df9c773d81cf34f7371f0bfbe708172f53a66725420e2cd4feebe08e8e7602` |

A `SHA256SUMS` file is included. `Q4_K_M` is the default local-inference file. `Q6_K` is the higher-fidelity option.

## Chat template (thinking off)

Athena is trained with **thinking off**. You must disable thinking or the model will spend tokens in a `<think>` block that it was not trained to use for this preview.

The official Qwen3.8 template, with `enable_thinking=false`, starts the assistant turn like this:

```
<|im_start|>user
{user message}<|im_end|>
<|im_start|>assistant
<think>

</think>


```

Stop on `<|im_end|>`, `<|endoftext|>`, and `<|im_start|>`. Recommended decoding for short document questions: greedy (`temperature 0`), at most 512 new tokens.

The trained reply format is:

```
ANSWER: <final answer>
QUOTE: <exact words from the passage>
```

or, when the passage does not support an answer:

```
ANSWER: ABSTAIN
```

A verified zero-shot user message looks like the snippet in the adapter card. Include the passage in the user message. Do not rely on a system prompt to "have" the document.

### llama.cpp

```bash
llama-cli -m Athena-27B-Preview-v0.3-Q4_K_M.gguf \
  --temp 0 -n 512 --jinja \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --reverse-prompt '<|im_end|>'
```

If you pre-render the prompt (empty `<think>` block as above), pass that file with `-f` and keep the same stop strings. Do not also add a second think block.

### Ollama

Two Modelfiles are in this repo, both with thinking already turned off in the template:

```bash
# next to the downloaded Q4_K_M file
ollama create athena-27b-preview:q4km -f Modelfile
ollama run athena-27b-preview:q4km
```

Use `Modelfile.Q6_K` for the higher quant. If you build a model from the GGUF without these Modelfiles, set thinking off in the API (`think: false` on recent Ollama). The default Qwen3.8 template thinks at `xhigh` unless you disable it.

### LM Studio

1. Import the `Q4_K_M` or `Q6_K` GGUF.
2. Use the model's chat template (Jinja) and set **thinking / reasoning off**, or pass `enable_thinking: false` in chat-template kwargs if the UI exposes them.
3. Set temperature to 0. Add stop strings `<|im_end|>`, `<|endoftext|>`, and `<|im_start|>`.
4. Pasting a custom prompt that already includes the empty `<think></think>` block is a reliable fallback.

## Results for the source adapter (not for these quants)

The lines below are copied from the v0.3 claim sheet for the released LoRA. They are **not** measurements of the GGUF files in this repository.

1. Athena 0.3 improves over v0.2 on held-out CUAD (169/200 vs 127/200), long-document (33/40 vs 18/40), and cross-clause (39/40 vs 30/40) checks. The paired 95% confidence intervals all clear zero.

2. On the official ContractNLI test, paper-style accuracy is 0.885, F1(Contradiction) 0.419, and F1(Entailment) 0.848 — on par with the best published fine-tuned result, not state of the art. Only v0.3 was trained on ContractNLI; v0.2 was not.

3. An unofficial 200-item FACTS Grounding public sample, scored by two judges, is 85.75% for v0.3 vs 81.5% for v0.2. The paired difference’s confidence interval touches zero on the primary protocol and clears zero only on a skip-unparsed sensitivity. This is not an official Kaggle score and not a leaderboard rank.

4. The generic-title issue noted in v0.2 was retested: v0.3 is 25/25 on that set. Holdout-50 (49/50) and renewal-5 (5/5) are exact ties with v0.2 at or near ceiling; a tie is not evidence of equivalence.

Further limits, inherited from the adapter card:

- ContractNLI is not zero-shot on unseen hypotheses. Report v0.3 as trained on the official train split, not as zero-shot. The 17 hypothesis wordings are shared across train, dev, and test by design.
- Instance-level macro-F1 (0.847) and evidence F1 (0.793) are our own metrics and should not be compared to the 2021 paper or to later zero-shot figures.
- "On par with the best published fine-tuned result" is the intended wording for the official ContractNLI test. This is not state of the art.
- FACTS numbers are unofficial. Do not claim a Kaggle rank or that Athena beats the official leader.

## License

Apache License 2.0. This merge includes weights from Qwen/Qwen3.8-27B, also under Apache 2.0. See `LICENSE`, `NOTICE`, and `BASE_MODEL_LICENSE.txt`.

## Citation

See the [adapter model card](https://huggingface.co/Encevra/Athena-27B-Preview) for the BibTeX entry and for training, data, and evaluation details.
