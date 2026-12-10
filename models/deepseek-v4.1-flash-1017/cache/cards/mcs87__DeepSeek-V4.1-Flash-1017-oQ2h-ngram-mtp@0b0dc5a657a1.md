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

# DeepSeek-V4.1-Flash-1017-oQ2h-ngram-mtp (hybrid pack)

> [!IMPORTANT]
> This is an oQh checkpoint with FP8 Engram tables. It needs oMLX 0.8.0 or later with oQh
> support. Earlier oMLX versions cannot load it.

A hybrid pack for MLX/oMLX: the backbone comes from
[`Jundot/DeepSeek-V4.1-Flash-1017-oQ2h-mtp`](https://huggingface.co/Jundot/DeepSeek-V4.1-Flash-1017-oQ2h-mtp),
the Engram n-gram tables come from
[`mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-ngram-mtp`](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-ngram-mtp).

## Composition

| Part | Source | Precision | Size |
|---|---|---|---|
| Backbone (48 shards) | `Jundot/…-oQ2h-mtp` | oQh quant, unchanged | 190.12 GB |
| Engram tables, layer 1 | `mlx-community/…-oQ2e-ngram-mtp` | `F8_E4M3` weights + `F8_E8M0` scales | 101.38 GB |
| Engram tables, layer 14 | `mlx-community/…-oQ2e-ngram-mtp` | `F8_E4M3` weights + `F8_E8M0` scales | 101.38 GB |

Active weights per `model.safetensors.index.json`: **392.88 GB**. Engram tables are stored in
`engram-fp8-layer1.safetensors` / `engram-fp8-layer14.safetensors`; `config.json` declares them as
FP8 (`bits: null`, scale file per table), so the oMLX loader reads them through the MX/FP8 decode
path.

The Engram tables are **not resident**: on a 256 GiB machine oMLX forces
`Engram mode: SSD offload` and reads table rows from disk during decoding (measured 65-96 MB/s,
4,200-6,100 IOPS while generating 500 tokens at ~60 tok/s). Resident backbone alone is ~177 GiB.

## Provenance (verified byte-exact)

- All 48 backbone shards are APFS hardlinks to the oQ2h pack: identical inode, identical bytes.
- Each Engram tensor (`weight` and `scales`, layers 1 and 14): 16 random 2 MB slices match the
  oQ2e source byte-for-byte; lengths 98,305,579,008 / 98,308,270,592 B (weights) and
  3,072,049,344 / 3,072,133,456 B (scales); 384,006,168 / 384,016,682 rows.
- The oQ2h pack itself carries `U32 [rows, 32]` + `BF16` Engram tables (55.3 GB per layer); those are
  superseded here and were removed from the pack, so nothing double-counts them.

## Use

```bash
hf download mcs87/DeepSeek-V4.1-Flash-1017-oQ2h-ngram-mtp --local-dir DeepSeek-V4.1-Flash-1017-oQ2h-ngram-mtp
```

Load with oMLX 0.8.0+ (`mtp_enabled: true`, `deepseek_v41_engram_ssd_offload: true`). Minimum practical
RAM for serving: ~180 GiB resident backbone plus prompt/KV headroom; the tables stream from disk.

## License

MIT License, following the source model. See `LICENSE`.
