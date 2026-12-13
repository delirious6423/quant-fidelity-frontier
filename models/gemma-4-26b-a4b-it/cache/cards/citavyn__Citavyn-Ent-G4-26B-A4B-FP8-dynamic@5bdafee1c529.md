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
pipeline_tag: text-generation
---

# citavyn/Citavyn-Ent-G4-26B-A4B-FP8-dynamic

**Format:** FP8_DYNAMIC Quantized Checkpoint (vLLM Production)  
Domain-adapted derivative of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) trained on Citavyn Pilot v1 (`train_pilot_v1.jsonl`, SHA-256 `6261e7262d31...`) for grounded enterprise RAG, read-only SQL, tool-calling, and Nigerian/global compliance workflows. Passed all 6 Citavyn Model-Layer promotion gates.

Distributed under the **Apache License 2.0**, retaining all upstream copyright and notice obligations.
