---
license: mit
base_model:
- deepseek-ai/DeepSeek-V4.1-Flash
tags:
- mixture-of-experts
- apple-silicon
- moved-store
- prefetchable-store
---

# DeepSeek-V4.1-Flash 510B — prefetchable-store

[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (MIT License), a 510B-parameter MoE + Engram model packaged for the [prefetchable-store](https://github.com/jalenluorion/prefetchable-store) C++/Metal SSD-backed inference engine (`deepseek_v41` family), running on 32 GB+ Apple Silicon Macs and workstations.

All 15,360 routed experts (`384` per layer × `40` layers, `top_k = 6`, `MXFP4`) and the FP8 Engram tables (`engram/layer_01.rows`, `engram/layer_14.rows`) stay on SSD and stream asynchronously into a bounded locked memory cache. Text only.

| Component | Details | Storage & Precision |
|---|---|---|
| Attention & dense resident | 40 layers (MLA + shared experts), hidden `5120` | Memory (`dmeng_resident.bin`, `resident_q8`) |
| Cache-sticky gate bias | `DMG2-SW` per-layer expert bias (`30.7 KB`, auto-loaded in `fast`) | Memory (`derived/sticky.dmg2.bin`) |
| Routed experts | 15,360 experts (`384`/layer, `6` active/token) | SSD (`store/layer_00..39.bin`, `mxfp4`) |
| Engram memory | Token n-gram memory tables (`layer_01`, `layer_14`, hashed via `engram_hash.npz`) | SSD (`engram/layer_01.rows*`, `engram/layer_14.rows*`, `fp8`) |

## Modes

| Mode | Behavior | Engine Preset | Quality |
|---|---|---|---|
| **`exact`** | 100% lossless execution relative to selected stored weights. Every picked expert is read and awaited. | `lossless` | Identical tokens across runs |
| **`fast`** | Cache-aware `RoutingPolicy` with auto-loaded `DMG2-SW` sticky gate bias (`derived/sticky.dmg2.bin`), dynamic expert count (`dynk`), and missing-expert dropping. | `approx:drop:sticky_gates=1` | **`0.13930` KL** (`< W3_g64 0.23812`) with **`-64.02%`** LRU miss at `lam=7.00`; **`-36.54%`** miss with `ΔNLL = -0.01772` at `lam=2.00` |

## Profiles

| Profile | Target Hardware | Resident Weights | Default Mode | Notes |
|---|---|---|---|---|
| `mac` | Apple Silicon Mac / Workstation (32 GB–128 GB+ RAM) | `dmeng_resident.bin` (`resident_q8`) | `exact` | Large Engram files are split into `.partNN` chunks and transparently reassembled by `python/fetch.py` |

## Quick start

Build the shared C++/Metal engine on Apple Silicon, inspect the profile, fetch its files (`.partNN` Engram chunks are reassembled automatically), and chat:

```bash
git clone https://github.com/jalenluorion/prefetchable-store && cd prefetchable-store
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install huggingface_hub tokenizers jinja2

python3 python/fetch.py deepseek --profile mac --list
python3 python/fetch.py deepseek model --profile mac
build/dmeng --model model --mode exact --chat --prompt "Write a haiku about rivers." --n 200
```

Pass `--mode fast` for cache-aware routing with `DMG2-SW`, or start the local OpenAI- and Anthropic-compatible API server:

```bash
python3 python/serve/dmserve.py --model-dir model --model-id local-model --mode fast --port 8090
```

See the [engine repository](https://github.com/jalenluorion/prefetchable-store) and [docs/MODELS.md](https://github.com/jalenluorion/prefetchable-store/blob/main/docs/MODELS.md) for `dmeng --help-advanced` and full preset details.

## Performance and quality

`DMG2-SW` cache-sticky routing reduces simulated LRU cache misses by **`-64.02%`** at `0.13930` full-model KL (strictly below the `W3_g64` `0.23812` quality ceiling) and **`-36.54%`** at `lam=2.00` (`ΔNLL = -0.01772`).

## Repository layout

- `moved-store.json` — canonical manifest (profiles, SHA-256 checksums, mode presets, tensor metadata)
- `store/layer_00..39.bin` — MXFP4 routed expert records
- `engram/layer_01.rows.partNN`, `engram/layer_14.rows.partNN`, `engram/engram_hash.npz` — FP8 Engram memory tables and hash state
- `dmeng_resident.bin`, `embeddings.safetensors` — resident dense weights and embeddings
- `derived/sticky.dmg2.bin` — `DMG2-SW` cache-sticky gate bias (`30,748 B`)
- `config.json`, `tokenizer*`, `LICENSE` — metadata and license
