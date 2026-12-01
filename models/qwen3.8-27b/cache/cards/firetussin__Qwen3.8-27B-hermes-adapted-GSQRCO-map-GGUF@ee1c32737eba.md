---
license: apache-2.0
base_model:
- Qwen/Qwen3.8-27B
- harness-hub/Qwen3.8-27B-hermes-adapted
library_name: gguf
pipeline_tag: image-text-to-text
tags:
- gguf
- llama.cpp
- imatrix
- iq2
- iq3
- mixed-precision
- hermes
- agents
- qwen3.8
---

# Qwen3.8-27B-hermes-adapted: GSQ-RCO-map GGUF

Small GGUF builds of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with the
[harness-hub/Qwen3.8-27B-hermes-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-hermes-adapted) LoRA merged in.
They are meant for **people with less memory**: the four files range from 8.4 GB to 11.8 GB.

These are a **community upload**. Nothing here is original research. The quantization uses
[ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) published per-tensor bit allocation and imatrix,
the "allocation transplant" approach that community releases by
[0bserverx](https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-GSQ-RCO-GGUF) and
[vmarcelo](https://huggingface.co/vmarcelo/Sabi-Noema-IQ3_S-GSQ-RCO-GGUF) worked out, and unmodified
[llama.cpp](https://github.com/ggml-org/llama.cpp). Full credits are listed below.

## Read this first

- **These are not ISTA's GSQ weights.** Only ISTA's *allocation map* (which quant type each tensor gets) and ISTA's *imatrix*
  were reused. The weights themselves were quantized by stock `llama-quantize`. GSQ was not run, and RCO was not re-run.
- **There is no MTP head**, so these files can't do multi-token-prediction speculative decoding.
- **The adapter's authors warn about low-bit quants.** The adapter was trained on BF16 weights. Its card says
  *"lower-bit quants drift further"*, recommends `Q8_0`, and notes that GGUF versions have not been re-evaluated.
  These files are 2.5–3.5 bits per weight. Merging before quantizing is the better order, but expect some drift from the
  adapter's reported results.
- **Keep thinking off**, as the adapter was trained (`--reasoning off` or `{"enable_thinking": false}`).
- **Tested only lightly so far:** one small benchmark set on one machine (see [Testing](#testing)). If you test these,
  please share what you find in the Community tab.

## Files

| File | Size | Bits/weight |
|---|---:|---:|
| `Qwen3.8-27B-hermes-adapted-GSQRCO-map-IQ2_XS.gguf` | 8.42 GB | 2.50 |
| `Qwen3.8-27B-hermes-adapted-GSQRCO-map-IQ2_S.gguf` | 9.26 GB | 2.75 |
| `Qwen3.8-27B-hermes-adapted-GSQRCO-map-IQ3_XXS.gguf` | 10.09 GB | 3.00 |
| `Qwen3.8-27B-hermes-adapted-GSQRCO-map-IQ3_S.gguf` | 11.77 GB | 3.50 |
| `mmproj-Qwen3.8-27B-BF16.gguf` | 0.93 GB | 16 |

The tier name (IQ2_XS etc.) is the size target. Inside each file, tensors use a mix of types from ISTA's map:
IQ2–IQ4, Q-types and BF16 for sensitive tensors.

`mmproj` is the **base model's vision projector**, converted from Qwen/Qwen3.8-27B. The LoRA didn't touch vision,
and **vision has not been tested** with these builds. Use it only if you want image input.

Checksums are in `SHA256SUMS`.

## How much memory you need

**Measured** on a Mac mini M6 (32 GB unified memory, Splash engine). This is the memory allocated at startup, with the
engine reserving context for up to 241K–262K tokens, the 0.93 GB mmproj loaded and a 1.27 GB draft model for speculative
decoding:

| Tier | Startup allocation | Without draft model and mmproj (approx.) |
|---|---:|---:|
| IQ2_XS | 13.7 GB | ~11.5 GB |
| IQ2_S | 14.6 GB | ~12.4 GB |
| IQ3_XXS | 15.6 GB | ~13.4 GB |
| IQ3_S | 17.5 GB | ~15.3 GB |

During long test runs the engine's peak reached 23–25 GB for **every** tier, including the 8.4 GB file. That's the engine
growing its caches up to its own memory limit, not what the model requires, so don't read it as a minimum. Results on
smaller machines are still to come.

**Rule of thumb for other setups:** file size + KV cache for your context + about 1 GB of buffers (+0.93 GB for the mmproj).

This model is a hybrid. Only 16 of its 64 layers are full attention; the rest are linear-attention layers with a small fixed
state. That makes the KV cache unusually small for a 27B model, about **64 KiB per token** at the default f16:

| Context | KV cache (f16) | KV cache (q8_0) |
|---:|---:|---:|
| 8K | 0.5 GiB | 0.25 GiB |
| 32K | 2 GiB | 1 GiB |
| 128K | 8 GiB | 4 GiB |
| 262K (max) | 16 GiB | 8 GiB |

So IQ2_XS at 32K context needs roughly 11–12 GB in total. These figures are worked out from the model's architecture,
not measured on a device. Some apps auto-size the context to the maximum, which makes memory use look much larger than
the model needs. Set the context explicitly (`-c`).

## Usage (llama.cpp)

```sh
llama-server -m Qwen3.8-27B-hermes-adapted-GSQRCO-map-IQ3_XXS.gguf \
  -c 32768 -ngl 99 --jinja --reasoning off
```

Add `--mmproj mmproj-Qwen3.8-27B-BF16.gguf` for image input (untested). For running it under Hermes Agent, follow the
[adapter card](https://huggingface.co/harness-hub/Qwen3.8-27B-hermes-adapted).

## How these were made

Everything ran **CPU only**, with no GPU.

1. **Merge.** The LoRA was merged into the BF16 base with PEFT `merge_and_unload()` (`recipe/merge.py`). The adapter's
   tokenizer and chat template were kept, and the remaining processor files came from the base.
2. **Convert, unfused.** Current llama.cpp (since PR #32102) fuses `attn_qkv`+`attn_gate` → `attn_qkv_gate` and
   `ssm_beta`+`ssm_alpha` → `ssm_beta_alpha` when converting this architecture. That gives 755 tensors, which no longer
   matches ISTA's 851-entry map and imatrix (`llama-quantize` stops with *"Missing importance matrix for
   blk.0.ssm_beta_alpha.weight"*). `recipe/convert_nofuse.py` turns those merges off and then runs the stock
   `convert_hf_to_gguf.py` (`--outtype bf16 --no-mtp`). llama.cpp still loads the unfused layout.
3. **Quantize.** Stock `llama-quantize --imatrix imatrix-qwen3.8-27b.gguf --tensor-type-file recipe/tensor-types/<tier>.tensor-types.txt`.
   The tensor-type files are ISTA's non-MTP allocation maps converted into anchored regex overrides
   (`^blk\.0\.ffn_up\.weight$=iq2_xxs`): 498 overrides per tier (402 quantized, 96 BF16; F32 tensors are left at
   llama.cpp defaults). The imatrix is ISTA's, from the pinned revision below.
4. **Audit.** `recipe/audit.py` compares each output's tensor types against ISTA's map. **All four files: 851/851 tensors
   match, 0 mismatches** (`recipe/audit.txt`). That includes `ssm_alpha`, which stays BF16 as in ISTA's map.

**Tools:** llama.cpp `2a8bf0f593472159d8805e9c2a6efb482634db05` (CPU build, unmodified); merge and convert used
torch 2.15.0+cpu, transformers 5.24.1, peft 0.22.0. llama.cpp's pinned convert requirements install transformers 4.57.6,
which can't load `Qwen3_5Tokenizer`, so use 5.x.

### Pinned inputs

| Input | Revision |
|---|---|
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| [harness-hub/Qwen3.8-27B-hermes-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-hermes-adapted) | `0467acba2ff7788ec8050e7349fb5aa60bb6ddba` |
| [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (allocation maps + imatrix) | `d562806dbafae37109975e970aae91b43e73b440` |

The imatrix and the original allocation maps are not copied here. Get them from ISTA's repo at that revision.

## Testing

All four tiers were run through a **small, limited** benchmark set on a Mac mini M6. The set covered:
- **Coding:** LiveCodeBench
- **Knowledge:** MMLU-Pro and GPQA Diamond, with ARC as a diagnostic
- **Instruction following:** IFEval and IFBench
- **Tool use:** BFCL
- **Long documents:** RULER

Each tier used only 8–50 items, so small differences are noise. Settings: temperature 0, **thinking on** with a 3,072-token
budget. That is the opposite of the adapter's recommended thinking-off setup, so these results don't reflect how the adapter
is meant to be run.

Results are summarised rather than given as exact scores, because the set is too small for precise numbers:
- **IQ3_S and IQ3_XXS** scored in line with standard 4-bit (Q4_K_XL) builds of the same base model, within noise.
- **IQ2_S** scored somewhat lower.
- **IQ2_XS** scored clearly lower. Choose it only if nothing larger fits.

Vision and agent use under Hermes Agent were not tested.

## Perplexity sanity check

wikitext-2 test, context 512, **16 chunks only**, CPU:

| | PPL |
|---|---|
| BF16 (merged, before quantizing) | 7.3925 ± 0.291 |
| IQ3_S | 7.5769 ± 0.301 (+2.5%) |

This only shows that the build isn't broken. With 16 chunks the error bars overlap. The numbers can't be compared with
ISTA's or other releases' longer-context perplexities. Perplexity was not measured for IQ2_XS, IQ2_S or IQ3_XXS.

## Credits

- **Qwen Team**: [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Apache-2.0.
- **harness-hub**: the [hermes-adapted LoRA](https://huggingface.co/harness-hub/Qwen3.8-27B-hermes-adapted) for
  [Hermes Agent](https://github.com/NousResearch/hermes-agent), Apache-2.0.
- **ISTA-DASLab** (Institute of Science and Technology Austria): GSQ and RCO, plus the published allocation maps and
  imatrix, Apache-2.0. Please cite their papers (below).
- **0bserverx** and **vmarcelo**: community releases that worked out and documented the allocation-transplant approach.
- **llama.cpp** contributors.

Quantized and uploaded by Sonny's Labs for the community.

```bibtex
@misc{qwen38,
    title = {{Qwen3.8-Max}: A New Bar for Coding and Cowork},
    url = {https://qwen.ai/blog?id=qwen3.8},
    author = {{Qwen Team}},
    month = {August},
    year = {2026}
}
@article{gsq2026,
  title  = {GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling},
  author = {Dadgarnia, Alireza and Tabesh, Soroush and Nikdan, Mahdi and Helcig, Michael and Kurtic, Eldar and Kleinegger, Maximilian and Alistarh, Dan},
  journal= {arXiv preprint arXiv:2604.18556},
  year   = {2026}
}
@article{rco2026,
  title  = {Model Compression with Exact Budget Constraints via Riemannian Manifolds},
  author = {Helcig, Michael and Alistarh, Dan},
  journal= {arXiv preprint arXiv:2605.00649},
  year   = {2026}
}
```

## License

Apache-2.0, the same as every input (base model, adapter and ISTA's maps/imatrix). A copy is in `LICENSE`.
**Changes from the originals:** the LoRA was merged into the base weights, the model was converted to GGUF with tensor fusion
disabled, the MTP head was dropped, and the weights were quantized to mixed low-bit types as described above.
