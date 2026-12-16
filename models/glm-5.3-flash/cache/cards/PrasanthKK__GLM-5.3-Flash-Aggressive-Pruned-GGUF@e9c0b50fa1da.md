---
license: mit
base_model: zai-org/GLM-5.3-Flash
library_name: llama-cpp
pipeline_tag: text-generation
tags:
  - gguf
  - glm
  - mixture-of-experts
  - pruning
  - experimental
---
# GLM-5.3-Flash Aggressive Pruned GGUF

**All three GGUFs ran interactively on an Apple M5 Pro Mac with 24 GB of unified memory** using [Project Maya](https://github.com/mw00/project-maya). The observed generation speeds ranged from 6.1 to 7.3 tokens/s. These experimental text-only builds preserve the Maya-XS quantization. See the [short correctness checks](#short-correctness-checks) before choosing a model.

Choose one standalone GGUF. E144 is the smallest. E275 keeps the most experts and uses a more conservative selection than E152 or E144. All three activate eight routed experts per token in each of 42 MoE blocks. None includes the MTP draft head. The earlier [E256 standard and MTP releases](https://huggingface.co/PrasanthKK/GLM-5.3-Flash-Pruned-GGUF) remain separate.

| Download | Selection | Experts per block | Size |
|---|---|---:|---:|
| [glm-5.3-flash-E275-pruned.gguf](https://huggingface.co/PrasanthKK/GLM-5.3-Flash-Aggressive-Pruned-GGUF/resolve/main/glm-5.3-flash-E275-pruned.gguf?download=true) | Layer-wise consensus | 275 / 288 | 68.74 GB |
| [glm-5.3-flash-E152-pruned.gguf](https://huggingface.co/PrasanthKK/GLM-5.3-Flash-Aggressive-Pruned-GGUF/resolve/main/glm-5.3-flash-E152-pruned.gguf?download=true) | RCO152 | 152 / 288 | 40.56 GB |
| [glm-5.3-flash-E144-pruned.gguf](https://huggingface.co/PrasanthKK/GLM-5.3-Flash-Aggressive-Pruned-GGUF/resolve/main/glm-5.3-flash-E144-pruned.gguf?download=true) | REAP144 | 144 / 288 | 38.72 GB |

Sizes are decimal GB. Memory use depends on the runtime, context and expert cache.

## Running larger models on a 24 GB Mac

[Project Maya’s experimental Metal backend](https://github.com/mw00/project-maya/blob/main/docs/METAL.md) keeps a cache of routed experts in unified memory and reads missing expert weights from the SSD as needed. This lets the 68.74 GB E275 file run on a 24 GB Mac. The full GGUF still needs to fit on disk. A fast local SSD helps when the model requests experts outside the cache.

### Interactive generation speed

The uploader tested all three models in Project Maya 1.2.16 on an Apple M5 Pro with 24 GB of unified memory. The runs used a 4,096-token context, a microbatch of 256 and MTP disabled.

| Maya-XS variant | Generated tokens | Generation speed reported by Maya |
|---|---:|---:|
| E275 | 473 | 6.1 tokens/s |
| E152 | 450 | 7.3 tokens/s |
| E144 | 514 | 7.3 tokens/s |

Each row comes from one interactive run in the local Maya logs. E152 and E144 finished normally. E275 was interrupted by a stop signal (SIGINT) after 473 tokens, so its rate reflects generation up to that point. These are generation rates, excluding prompt processing. The prompts and output lengths were not standardized. Speed can vary with SSD performance, cache hits, memory pressure and context length.

## Short correctness checks

**All three models generated text, but all three missed both the arithmetic and Python questions with thinking disabled.** The speed observations above came from separate interactive sessions.

The short checks used the same hardware and context settings. Each request used temperature 0, a 64-token output cap and `enable_thinking=false`. Each prompt was run once per model. These checks cover loading, generation and three short answers. They cannot establish a quality ranking or isolate the effect of pruning.

| Prompt summary | Expected | E275 | E152 | E144 |
|---|---|---|---|---|
| Follow a one-word instruction | `READY` | `READY` | `READY` | `READY` |
| Multiply 17 × 23 | `391` | `289` | `289` | Repeated 17 × 23 until the token limit |
| Evaluate a Python list comprehension | `[0, 4, 16]` | `[0, 4, 4, 16, 16]` | `[0, 4, 8, 16]` | `[0, 2, 4]` |

See [full prompts, responses and stop reasons](./smoke-tests.json). The Python expression was `[x*x for x in range(5) if x%2 == 0]`.

## Download and verify

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Set E to 275, 152 or 144. On macOS, run the following in a new directory.

```bash
E=275
FILE="glm-5.3-flash-E${E}-pruned.gguf"
hf download PrasanthKK/GLM-5.3-Flash-Aggressive-Pruned-GGUF "$FILE" SHA256SUMS --local-dir .
grep -F "  $FILE" SHA256SUMS | shasum -a 256 -c -
```

## Run with Project Maya on macOS

This example assumes an existing [Project Maya installation for Apple Silicon](https://github.com/mw00/project-maya/blob/main/docs/METAL.md) with GLM-5.3-Flash Maya-XS support. If you already have that setup, skip the Maya installer to avoid downloading the original weights again. From the download directory, point MAYA at the checkout containing the compiled Metal engine, Python environment and Maya-XS configuration. This example reuses its tokenizer and creates a separate text-only configuration. It leaves the original configuration and expert cache untouched.

```bash
export MAYA="$HOME/project-maya/project-maya"
export FILE
python3 - <<'PYTHON'
import json, os
from pathlib import Path
root = Path(os.environ["MAYA"])
model = Path(os.environ["FILE"]).resolve(strict=True)
cfg = json.loads((root / "maya-maya-xs-iq1_s-metal.json").read_text())
cfg.pop("vision", None)
cfg.pop("installer", None)
cfg["args"] = ["--gguf", str(model), "--max-context", "4096", "--ubatch", "256", "--no-mtp"]
cfg["log"] = str(model.with_suffix(".log"))
cfg["thinking_budget"] = 1024
cfg["reasoning_effort"] = "low"
Path("maya-pruned.json").write_text(json.dumps(cfg, indent=2))
PYTHON
CONFIG="$PWD/maya-pruned.json"
(cd "$MAYA" && .venv/bin/python serve/server.py --engine maya --config "$CONFIG" --host 127.0.0.1 --port 8080)
```

Open [the local chat UI](http://127.0.0.1:8080/). Stop the server with Ctrl+C before switching files. For interactive terminal chat, keep the server running and open a second terminal. Adjust the checkout path as needed.

```bash
cd "$HOME/project-maya/project-maya"
.venv/bin/python chat.py --port 8080 --think low --max-tokens 1536
```

Type `/reset` for a new conversation, `/think none` to disable thinking or `/quit` to leave the chat client. To repeat the first correctness check, run this while the server is active.

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"Reply with exactly the word READY."}],"temperature":0,"max_tokens":64,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

## Expert selection

**E275** starts with 288 experts per block in Maya-XS. We identified 931 block and original-ID pairs absent from E256, E152 and E144 together. Block 34 had the fewest candidates, 13. To keep a uniform count, each block drops the 13 candidates with the smallest router-row L2 norms, breaking ties by original ID. This removes 546 slots while retaining every expert used by any of the three earlier selections. Router norm is a heuristic. See the [removed IDs](./removed275.csv), [E275 map](./plan275.json) and [E256 source map](./E256-map.json).

**E152 and E144** use the published masks linked below. We matched original expert IDs to V1 positions and recovered missing rows from Maya-XS. E152 needed 264 recovered slots and E144 needed 300. See [layer overlap](./overlap.csv), [E152 map](./plan152.json) and [E144 map](./plan144.json). A null V1 index indicates a recovered row.

All variants preserve original expert order, quantization types, attention weights and shared experts. The same selection was applied to router rows, correction biases and gate, up and down expert projections. Each file contains 1,383 tensors, including 210 sliced tensors. See [validation records](./validation.json) and [SHA-256 checksums](./SHA256SUMS).

No calibration inference, additional quantization, fine-tuning or retraining was used to build these files. The reference releases used different processing. Their benchmark results do not transfer to these builds.

## Credits and licenses


- [Z.ai GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) supplied the base weights. See the [MIT license](./LICENSE).
- [peasantsmith Maya-XS](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) supplied the quantized weights. [AutoTrust DGX Spark](https://huggingface.co/autotrust/GLM-5.3-Flash-GGUF-DGX-Spark) informed the earlier V1 selection.
- Bogdan Lapadat published the [REAP144 mask](https://github.com/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E/blob/b3c63728491cb9027ac61d00ecc6a7d80cad2b9d/masks/mask_reap_sum_k144.pt), [RCO152 mask](https://github.com/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E/blob/3b60ac91cdb075bed31b53558d8f27e80d2ee29b/masks/mask_rco_k152.pt), [implementation](https://github.com/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E) and [original discussion](https://www.reddit.com/r/LocalLLM/comments/1x50ol2/glm53flash_pruned_to_half_the_experts_for_coding/). See the [mask license notice](./LICENSE-masks).
