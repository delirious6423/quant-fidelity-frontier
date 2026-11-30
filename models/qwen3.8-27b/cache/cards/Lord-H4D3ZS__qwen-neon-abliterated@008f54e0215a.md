---
base_model: Qwen/Qwen3.8-27B
tags:
  - abliterated
  - qwen3_5
  - gguf
  - merged
  - akashic
---

# `Lord-H4D3ZS/qwen-neon-abliterated`

Standalone **merged & weight-abliterated** build of [`Lord-H4D3ZS/qwen-neon`](https://huggingface.co/Lord-H4D3ZS/qwen-neon) on top of complete dense `Qwen/Qwen3.8-27B` (`bfloat16`).

- **Merge:** Complete dense `bfloat16` `Qwen/Qwen3.8-27B` + `Lord-H4D3ZS/qwen-neon` (`r=32`) via `merge_and_unload()` (`Qwen3_5ForConditionalGeneration`, all LoRA layers verified applied)
- **Abliteration:** Layer-wise contrastive residual-stream refusal-direction orthogonalization across `90` output projections (`layers 12..57`, peak direction at layer `56/64`)
- **Coherence check NLL:** `0.5767` (Rust validation snippet)

## Files
- `qwen-neon-abliterated-Q4_K_M.gguf` (`16.74 GB`) — Recommended for **16 GB+ VRAM** GPUs (RX 9060 XT, RTX 4060 Ti 16G, etc.)
- `qwen-neon-abliterated-Q2_K.gguf` (`11.07 GB`) — Fits **16 GB Mac** unified memory cleanly
- `akashic/akashic-macos-arm64` — Compiled Mojo `0% GPU` mmap DKB1 knowledge engine (`~2.6 ms` load)
- `akashic/dcalc-macos-arm64` — Compiled Mojo sparse-ternary associative engine
- `akashic/akashic_proxy.py` — Local OpenAI-compatible RAG proxy (`:8891` -> `llama-server :8890`)
- `abliteration_report.json` — Before/after refusal & coding probe verification

## Run Locally With Akashic Memory
```bash
llama-server -m qwen-neon-abliterated-Q2_K.gguf --host 127.0.0.1 --port 8890 -c 8192 -ngl 99 --jinja
python3 akashic_proxy.py --port 8891 --upstream http://127.0.0.1:8890 --top-k 4
```
