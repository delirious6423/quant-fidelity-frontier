---
license: mit
base_model: zai-org/GLM-5.3-Flash
base_model_relation: quantized
tags:
- compression
- mixture-of-experts
- per-expert-quantization
- gguf
---

# GLM-5.3-Flash, compressed from 306 GiB to 88 GiB with per-expert bit widths

A compressed copy of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (305.8 GiB, MIT), made by an
agent team (CompressTeam: one lead and eight engineers, 144 hours). Every matrix of each of the 288 routed experts has
its own ggml block type, chosen by how much that expert matters to general text and to code; on average the routed
experts hold about 2.3 bits per weight.

## Files

GGUF only, as a split set in llama.cpp's naming: `GLM-5.3-Flash-CompressTeam-00001-of-00005.gguf` to `-00005-of-00005.gguf`
(94.5 GB together; the first file carries the model's metadata). Inside:

- the shared part of the model (attention, routers, embeddings, shared experts): 1,257 tensors, as in an ordinary GGUF;
- every routed expert matrix as a tensor of its own, with its own type: `blk.<layer>.ffn_gate_up_exps.<expert>.weight` and
  `blk.<layer>.ffn_down_exps.<expert>.weight`, 24,192 tensors, most between IQ1_S and IQ4_XS;
- the key `compressteam.format = cq-gguf-v1`, which marks the layout.

`route_freq.json` is the table the Mac engine warms its expert store from. Until 30 December 2026 this repository held the
same weights as `base.gguf` + `experts/<E>.safetensors` (commit `81ad51b`); the engine's `scripts/compressteam_gguf.py unpack`
gives those files back byte for byte.

## Measured

Final verdict of the run, on text and questions the team never saw during the work:

| | original | this checkpoint |
|---|---|---|
| size | 305.8 GiB | 88.0 GiB |
| perplexity, hidden text | 3.207 | 3.445 (+7.4%) |
| perplexity, public held-out text | 3.160 | 3.391 (+7.3%, known to 0.3%) |
| GSM8K (1,319 questions) | 0.931 | 0.905 (97.2% of the original) |
| HumanEval (164) | 0.866 | 0.780 (90.1%) |
| TriviaQA (2,000) | 0.858 | 0.836 (97.5%) |
| average of the three | 0.885 | 0.841 (95.0%) |

The HumanEval score moves by about 3.7 points between nearly identical models (37 of 164 answers flip), so read the code
figure as 87 to 94%. An earlier state of this model, 0.1 point further in perplexity, read 96.5% on the same benchmarks.

Speed on one NVIDIA H200 with the FreeToken engine named below, 1,400-token prompt, greedy:

| requests at once | first token | per token | tokens a second, all requests |
|---|---|---|---|
| 1 | 0.56 s | 10.3 ms | 80 |
| 2 | 0.57 s | 15.5 ms | 108 |
| 4 | 0.59 s | 25.1 ms | 148 |
| 8 | 0.61 s | 44.2 ms | 189 |

## Running it

These are valid GGUF files: any GGUF reader (`gguf-dump`, the Hugging Face file viewer) lists their metadata and tensors.
Stock llama.cpp still does **not** run them: it expects all experts of a layer in one stacked tensor of one type, which
cannot hold a different precision per expert. The model needs the FreeToken engine with the CompressTeam per-expert
loader (branch `compressteam` at `5d80a82` or later; Mac package `metal-0.0.2-compressteam.g5d80a82`):

- **Linux, one NVIDIA card with at least 141 GB** (an H200): the whole model is held on the card.
- **Apple Silicon** through the engine's Metal side: held whole on a 128 GB Mac; on smaller ones the experts are read from
  the internal SSD at every token (`route_freq.json` is the table it warms its expert store from). On a 24 GB Mac this is
  estimated, not yet timed, at 3 to 4 tokens a second. It needs 88 GiB of free disk.

With that engine, the repository's name is all it needs: it downloads these files into the Hugging Face cache
(94.5 GB, resumable; set `HF_HOME` to a disk with room) and serves them, and later starts read the cache.

```bash
ft serve  --model ued520/GLM-5.3-Flash-CompressTeam --port 8000    # Linux, NVIDIA card
ftm serve --model ued520/GLM-5.3-Flash-CompressTeam --port 8000    # Mac
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"GLM-5.3-Flash-CompressTeam","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

A downloaded copy runs the same way from its path: `ft serve --model /path/GLM-5.3-Flash-CompressTeam-00001-of-00005.gguf`
(the other four files beside it), `ftm serve --model /path`.
The stock FreeToken release does not read this layout. The engine's repository is not public yet.

Tokenizer files, chat template and licence are those of the original model.
