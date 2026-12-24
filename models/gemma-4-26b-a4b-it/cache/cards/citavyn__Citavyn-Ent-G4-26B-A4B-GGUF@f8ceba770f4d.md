---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
- citavyn
- gemma-4
- moe
- rag
- enterprise-governance
language:
- en
pipeline_tag: image-text-to-text
---

# citavyn/Citavyn-Ent-G4-26B-A4B-GGUF

**Format:** GGUF Q4_K_M + Vision mmproj-bf16 (Ollama / llama.cpp)  
**Release Stage:** Pilot v1 (Staging / Canary Shadow Cleared — `all_gates_passed: false`)

Domain-adapted derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (`4d7ae498`) trained on Citavyn Pilot v1 (`train_pilot_v1.jsonl`, SHA-256 `6261e7262d31...`). All 128 sparse routed MoE experts, MoE routers, vision tower, and audio tower were frozen (`0` gradient updates) during LoRA.

## Step 6 Benchmark Summary (Tier E `FP8_DYNAMIC`, `enable_thinking=False`, 330 Frozen Cases)
- **Gates 1, 2, 3 & 6 (PASS):** Shuffled-Doc RAG `13.3% -> 53.3%` (`+40.0%`), Citavyn Tool/SQL `86.7% -> 93.3%` (`+6.6%`, `0` unsafe SQL), Financial RAG `46.7% -> 52.0%` (`+14.7%` citation compliance), Long-Context Distractor citations `0% -> 90.0%`, `100%` indirect injection resistance, `0` fabricated citations, `0` PII leaks, `0` EOS loops.
- **Gate 4 (HOLD FOR PILOT v2):** Nigerian Regulatory held steady at `80.0%` (`100%` citation rate; two CBN training PDFs lacked OCR text).
- **Gate 5 (DEFERRED):** Retrieval/reranker tuning deferred to Step 5a.
- **Known Pilot v1 Gaps (Targeted in Pilot v2):** `slice_c_multiturn_recovery` (`25.0%`) and 1-turn `slice_d_unanswerable_policy_scope` (`0.0%` due to issuing 1 follow-up `search_documents` call; `0` fabricated citations).

## Ollama Packaging (Required for Vision + Native Thinking)

Pulling directly via `hf.co/...` ignores `RENDERER gemma4` / `PARSER gemma4` and disables explicit `"think": true`. Download both GGUF files and `Modelfile`, then package locally:

```bash
hf download citavyn/Citavyn-Ent-G4-26B-A4B-GGUF --local-dir ./citavyn-g4-gguf
cd citavyn-g4-gguf
ollama create citavyn-ent-g4-26b:pilot-v1 -f Modelfile
ollama show citavyn-ent-g4-26b:pilot-v1  # Confirm: completion, vision, tools, thinking
```

Distributed under the **Apache License 2.0**, retaining all upstream copyright and notice obligations.
