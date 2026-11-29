---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
language:
  - ja
  - en
tags:
  - gguf
  - llama.cpp
  - memory
  - memt
---

# MemT — Qwen3.8-27B (GGUF, for llama.cpp)

MemT is a persistent-memory mechanism for local LLMs: facts from a conversation are
written into a small state file (~17 MB) by learned memory blocks, and can be recalled
later — even after the server restarts — without resending the conversation history.
The state file is portable: it can be saved, moved, and loaded elsewhere.

This repository contains the GGUF files needed to run MemT with llama.cpp.

## Contents

- `Qwen3.8-27B-Q8_0.gguf` — the base model (official Qwen/Qwen3.8-27B, Apache-2.0), unmodified, Q8_0.
- `Qwen3.8-27B-Q4_K_M.gguf` — the same base model at 4-bit (Q4_K_M, 16.8 GB), for smaller GPUs.
  Recall-checked: spot-20 15/20 (Q8_0: 16/20) — see "Verified configuration".
- `memt.gguf` — the MemT v2 memory-block weights (sidecar, ~160 MB), trained on top of the frozen base.
- `sample_state_gon.gguf` — a sample memory state (a tiny episode about a bird named Gon) to try recall immediately.
- `binaries/llama-memt-ubuntu-cuda.zip` — the MemT-enabled llama.cpp (llama-server, CUDA) for Linux.
- `binaries/llama-memt-windows-cuda.zip` — the MemT-enabled llama.cpp (llama-server, CUDA) for Windows.

## Important: you need the MemT-enabled llama.cpp

A stock llama.cpp will load the base GGUF as a plain Qwen model — **MemT will not be active**.
MemT requires the patched llama.cpp that understands the `--memt` option and the `/memt` chat page:

- Source: https://github.com/kabedayo/llama.cpp-memt
- Linux binary: this repository, `binaries/llama-memt-ubuntu-cuda.zip`.
- Windows binary: this repository, `binaries/llama-memt-windows-cuda.zip`.

With the MemT-enabled llama.cpp:

```bash
llama-server -m Qwen3.8-27B-Q8_0.gguf --memt memt.gguf \
  --memt-state-file state.gguf -ngl 99 -c 4096 --port 8080
# then open http://127.0.0.1:8080/memt and just chat —
# each conversation turn is written into the memory state automatically,
# and the state is auto-saved to state.gguf on every commit.
```

## Verified configuration

- Base quantisation: Q8_0 (this file). GPU: Tesla V100 32 GB.
- Recall quality (held-out dev-200, generation): 81.5% overall
  (basic 76.7% / overwrite 97.8% / mixed 60.0% / unrelated 100% / empty 80.0%).
  Mixed multi-fact episodes are the known weak spot.
- Base quantisation Q4_K_M (the 16.8 GB file): spot-20 recall check **15/20**,
  vs 16/20 for Q8_0 and for the NF4 training reference. The one additional miss
  was a dropped digit in a numeric answer (276 → 27); the other 19 answers
  behaved identically to the reference. Also verified on a V100 32 GB;
  smaller GPUs themselves are unverified — the file is provided so that
  16–24 GB class GPUs can try MemT.
- Other quantisations are unverified.

## Related repositories

- Safetensors (lightweight): https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4
- Safetensors (all-in-one): https://huggingface.co/kabe0515/memt-Qwen3.8-27b-nf4-allinone

## Licence

Apache-2.0 (base model © Qwen team; MemT weights by the author of this repository).
