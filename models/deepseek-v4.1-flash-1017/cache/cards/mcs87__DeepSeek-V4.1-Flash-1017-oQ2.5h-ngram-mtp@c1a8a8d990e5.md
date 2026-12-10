---
library_name: mlx
license: mit
license_link: LICENSE
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- mlx
- oq
- oqh
- quantized
- deepseek_v41
- mtp
- hybrid
---

# DeepSeek-V4.1-Flash-1017-oQ2.5h-ngram-mtp (hybrid pack)

> [!IMPORTANT]
> This is an oQh checkpoint with FP8 Engram tables. It needs oMLX 0.8.0 or later with oQh
> support. Earlier oMLX versions cannot load it.

A hybrid pack for MLX/oMLX: the backbone comes from
[`Jundot/DeepSeek-V4.1-Flash-1017-oQ2.5h-mtp`](https://huggingface.co/Jundot/DeepSeek-V4.1-Flash-1017-oQ2.5h-mtp),
the Engram n-gram tables come from
[`mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-ngram-mtp`](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-ngram-mtp).

## Composition

| Part | Source | Precision | Size |
|---|---|---|---|
| Backbone (61 shards) | `Jundot/…-oQ2.5h-mtp` | oQh quant, unchanged | 219.83 GB |
| Engram tables, layer 1 | `mlx-community/…-oQ2e-ngram-mtp` | `F8_E4M3` weights + `F8_E8M0` scales | 101.38 GB |
| Engram tables, layer 14 | `mlx-community/…-oQ2e-ngram-mtp` | `F8_E4M3` weights + `F8_E8M0` scales | 101.38 GB |

Active weights per `model.safetensors.index.json`: **422.59 GB** (2,282 index keys). Engram tables are
stored in `engram-fp8-layer1.safetensors` / `engram-fp8-layer14.safetensors`; `config.json` declares
them as FP8 (`bits: null`, scale file per table), so the oMLX loader reads them through the MX/FP8
decode path.

The Engram tables are **not resident**: on a 256 GiB machine oMLX forces
`Engram mode: SSD offload` and reads table rows from disk during decoding (measured 65-96 MB/s,
4,200-6,100 IOPS while generating). Resident backbone alone measured **204.61 GB** after load.

## Provenance (verified byte-exact)

- All backbone shards are APFS hardlinks to the oQ2.5h pack: identical inode, identical bytes.
- The two Engram tensors (`weight` and `scales`, layers 1 and 14) are hardlinks to the FP8 tables of
  the oQ2e pack: lengths 98,305,579,008 / 98,308,270,592 B (weights) and 3,072,049,344 /
  3,072,133,456 B (scales); 384,006,168 / 384,016,682 rows.
- The oQ2.5h pack itself carries `U32 [rows, 32]` + `BF16` Engram tables (55.3 GB per layer); those
  are superseded here and are not part of this pack, so nothing double-counts them.

## Measured on M5 Ultra, 256 GiB, oMLX 0.8.6rc1

- Load: `actual 204.61GB`, `estimated_size 443.44 GB` (files), engram SSD offload active.
- Decode: 60.8 tok/s at 400 output tokens, median per-request decode rate 82.7 tok/s; cold prefill
  ~3,200 tok/s on a 12k-token prompt.
- MTP: 77.8 % draft acceptance, 3.18 tok/cycle.
- Quality (KL vs source, FLORES/Aya/Code): 0.28 / 0.084 / 0.068.

## Use

```bash
hf download mcs87/DeepSeek-V4.1-Flash-1017-oQ2.5h-ngram-mtp --local-dir DeepSeek-V4.1-Flash-1017-oQ2.5h-ngram-mtp
```

Load with oMLX 0.8.6+ (`mtp_enabled: true`, `deepseek_v41_engram_ssd_offload: true`). Minimum
practical RAM for serving: ~205 GiB resident backbone plus prompt/KV headroom; the tables stream
from disk.

## License

MIT License, following the source model. See `LICENSE`.
