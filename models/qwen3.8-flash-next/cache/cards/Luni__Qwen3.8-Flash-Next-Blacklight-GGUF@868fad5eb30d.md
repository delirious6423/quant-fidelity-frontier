---
license: apache-2.0
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-Flash-Next
language:
  - en
  - de
tags:
  - qwen3.8
  - qwen3.8-flash-next
  - gguf
  - roleplay
  - creative-writing
  - fiction
  - uncensored
---

**Blacklight** is a personal-project creative writing and roleplay finetune of `Qwen/Qwen3.8-Flash-Next` (`125B-A6B`, `256k` context), trained from start to finish on a **single RTX 5090**.

The goal was simple: make a big local MoE that actually reads like a real human wrote it. Smooth pacing, natural dialogue, strict POV discipline, and full creative freedom without losing the thinking capabilities, tool calling, or long-context memory that make Flash-Next great in the first place.

Most community RP tunes either overcook the weights until reasoning falls apart, or just ship a raw abliteration that still writes like a stiff corporate assistant with em-dash spam on every line and constant 1st-person POV hijacks. Blacklight fixes the prose and character flow cleanly without touching the routed experts or degrading the model's core intelligence.

---

## Highlights

- **Smooth, Human-Paced Reading Experience:** Trained strictly on curated human fiction, multi-turn 1-on-1 roleplay, stateful interactive fiction, and natural German (`du`-form) scenes. Zero em-dash or en-dash spam, zero synthetic AI slop, and natural paragraph pacing that lets your prompt steer the style.
- **Clean POV & Character Discipline:** Stays in character without speaking or acting for the user, avoids 1st-person user hijacks in 2nd/3rd-person roleplay, and keeps multi-character scenes grounded instead of looping or swapping traits mid-scene.
- **Thinking, Tool Calling & Long Context Intact:** Reasoning (`<think>`) stays toggleable and sharp across `none`, `low`, `medium`, and `high` effort levels, tool calling stays intact, and long-context training keeps massive SillyTavern histories coherent out to `256k` tokens.
- **Single-5090 Friendly:** Built around a lightweight trunk adapter + orthogonal refusal control vector (`L17-42`), keeping full `150-180 tok/s` local Basalt speed on a consumer `24-32 GB` GPU + `64-128 GB` RAM rig.

---

## Release Formats

| Repository | Contents | Best For |
| --- | --- | --- |
| [`Luni/Qwen3.8-Flash-Next-Blacklight-Basalt`](https://huggingface.co/Luni/Qwen3.8-Flash-Next-Blacklight-Basalt) | Single-file `NVFP4-DQ8` `.basalt` (`132.4 GB`, Vision + MTP + `.prof` + `.gguf`) | Plug-and-play `150-180 tok/s` local serving on Basalt |
| [`Luni/Qwen3.8-Flash-Next-Blacklight-GGUF`](https://huggingface.co/Luni/Qwen3.8-Flash-Next-Blacklight-GGUF) *(this repo)* | MinMax Dynamic GGUFs (`UD-IQ3_M` through `Q8_0` + `mmproj-BF16.gguf` + `imatrix`) | `llama.cpp` / KoboldCpp / LM Studio / Apple Silicon rigs |
| [`Luni/Qwen3.8-Flash-Next-Blacklight`](https://huggingface.co/Luni/Qwen3.8-Flash-Next-Blacklight) | Full merged `BF16` safetensors (`144` shards) | Custom GGUF / EXL3 / MLX quants and further finetuning |
| [`Luni/Qwen3.8-Flash-Next-Blacklight-LoRA`](https://huggingface.co/Luni/Qwen3.8-Flash-Next-Blacklight-LoRA) | Trunk LoRA (`~578 MiB`), Heretic `L17-42` control vector, calibrated Basalt `.prof` | Merging onto BF16 or splicing into custom `.basalt` packs |

---

## Recommended Sampling

For smooth creative writing and SillyTavern roleplay:

- **Temperature:** `0.80 - 0.90` (start at `0.85`; `--thinking-temperature 0.60`)
- **Top-P:** `0.95`
- **Top-K:** `40`
- **Min-P:** `0.05`
- **Presence Penalty:** `0.10 - 0.15`
- **Repetition Penalty:** `1.03` (`penalty_last_n = 128`)
- **Reasoning Effort:** `none` (snappy instant RP), `low` (recommended default for spatial/multi-character RP), or `medium`/`high` (complex plotting and RPG Game Master scenes).

### Serving on Basalt

```bash
basalt \
  --model Qwen3.8-FN-Blacklight-NVFP4-DQ8.basalt \
  --expert-profile Qwen3.8-FN-Blacklight-NVFP4-DQ8.prof \
  --adapter qwen3.8-flash-next-heretic-dualpole-L17-42.gguf,scale=1.0,layers=17-42,mode=project \
  --max-context 262144 --kv int8 --ple-io direct \
  --reasoning-effort low --thinking-temperature 0.60 \
  --temperature 0.85 --top-p 0.95 --top-k 40 --min-p 0.05 \
  --presence-penalty 0.15 --repetition-penalty 1.03 --penalty-last-n 128
```

---

## GGUF Quants (MinMax Dynamic)

All dynamic quants keep the modified trunk, attention, shared experts, embeddings, and output weights at `Q8_0` precision, compressing only the routed MoE experts and the per-layer embedding (PLE) table with importance-matrix guidance (`imatrix_unsloth.gguf`).

| File | Size | Notes |
| --- | :---: | --- |
| `Qwen3.8-FN-Blacklight-UD-IQ3_M.gguf` | 94.9 GB | Compact 3-bit dynamic (`PLE` at `IQ4_NL`) |
| `Qwen3.8-FN-Blacklight-UD-IQ4_XS.gguf` | 116.5 GB | Balanced 4-bit dynamic (`PLE` at `Q5_1`) |
| `Qwen3.8-FN-Blacklight-UD-Q4_K_XL.gguf` | 123.6 GB | Flagship 4-bit MinMax dynamic (`PLE` at `Q5_1`) |
| `Qwen3.8-FN-Blacklight-UD-Q5_K_M.gguf` | 144.2 GB | High-precision 5-bit dynamic (`PLE` at `Q5_1`) |
| `Qwen3.8-FN-Blacklight-Q8_0.gguf` | 191.0 GB | Full `Q8_0` reference quant |
| `mmproj-BF16.gguf` | 0.91 GB | Vision projector (optional multimodal support) |

- **Runtime tip:** Offload the ~51 GB PLE table to system RAM with `-ot "per_layer_token_embd=CPU"` so GPU VRAM stays focused on active experts and KV cache.
