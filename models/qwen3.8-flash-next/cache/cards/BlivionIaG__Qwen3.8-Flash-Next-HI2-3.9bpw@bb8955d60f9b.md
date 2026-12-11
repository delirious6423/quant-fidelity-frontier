---
library_name: vllm
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.8-Flash-Next
tags:
  - safetensors
  - qwen4_exp
  - moe
  - multimodal
  - image-text-to-text
  - text-generation
  - conversational
  - base_model:Qwen/Qwen3.8-Flash-Next
  - base_model:quantized:Qwen/Qwen3.8-Flash-Next
  - hi2
  - hi2-v6
  - 4-bit
  - amd
---

# Qwen3.8-Flash-Next-HI2-3.9bpw

A 3.9-bit **HI2 v6.1** (`u24_trellis` mixed-rate with `blk_k = 128` sub-block scaling) quantized + light layerwise QAD (`a8_pertok_rfs_act`) checkpoint of
[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), produced by
[BlivionIaG/hi2](https://github.com/BlivionIaG/hi2) (`hi2` v6.1) with per-row symmetric INT8
(`int8row`) input and n-gram (PLE) embeddings for AMD RDNA serving via
[opengfx1030/vllm-rdna](https://github.com/opengfx1030/vllm-rdna).

## Model

| | |
| --- | --- |
| Source | `Qwen/Qwen3.8-Flash-Next` (`335.28 GiB` / `359,999,963,128` B safetensors) |
| Quantized linears | `74,029` logical tensors (`96` stacked MoE groups across `48` layers × `512` routed experts, `10` active/token, plus linear attention, QSA sparse attention + indexers, shared experts, and `lm_head`; `124.34 B` weights (`124,341,452,800`), `56.95 GiB` / `61,149,094,068` B) |
| Measured bpw | `3.9343` over every byte of the quantized linears (`actual_quant_bpw = 3.934269`, `target_bpw = 3.25`, `moe_down_bpw = 3.75`, `expert_protect_frac = 0.125` at `3.75` bpw) |
| Weight mix | `56.67 %` `u24_p4sum_k3p25` / `36.43 %` `u24_p3sum_k3p75` / `2.85 %` `plain8` / `2.71 %` `u24_p4sum_f3` / `1.34 %` `u24_tri_f2_k4p25_d2` (`gptaq_a8` rounding, `16×16` tiles, `blk_k = 128`) |
| Row tables (`int8row`) | `129` tables (`48.87 GiB` / `52,476,444,672` B): `embed_tokens` (`[248,320, 2560]`, `0.59 GiB` / `636,195,840` B, `8.006` bpw) and `128` PLE n-gram embedding shards (`[2,500,012, 160]` each, `48.28 GiB` / `51,840,248,832` B, `8.100` bpw; host-pinned via UVA at serve time) |
| Non-quantized tensors | `1,132` tensors (norms, routers, hyper-connection mixers, conv/GDN state projections, vision tower, MTP; `dense_dtype = float16`) |
| Checkpoint | `112.94 GiB` (`121.27 GB` / `121,271,193,476` B across `31` safetensors shards, `2.97×` smaller than source) |
| Transform & activations | 1D FWHT-128 input (`col_seed = 0x12345678`), `outer_svh = true` (`row_seed = 0x9E3779B9`, `rot_out = 1`, `24,720` `layer_overrides` with `rot_in = 128`, `rot_out = 128`), `u24_trellis` codebooks, per-token symmetric INT8 activations (`pertok_sym_int8`) |
| Calibration & QAD | `131,072` balanced 6-domain tokens (`profile = "quality"`) + light layerwise `A8` QAD (`qad = true`, `a8_pertok_rfs_act`, `64` seqs × `4` steps, batch `8`, `4` val seqs, `48/48` layers improved) |

The quantization settings are in `config.json` (`quantization_config`, `quant_method: "hi2"`,
`format_version: "6.1"`, `codebook: "u24_trellis"`); the per-layer summary is in `hi2v6_report.json`;
the tensor digests are in `tensor_sha256_manifest.json`.

## Evaluation

Evaluated end-to-end against the original `BF16` `Qwen/Qwen3.8-Flash-Next` checkpoint under `hi2` v6.1
per-token symmetric INT8 activations (`pertok_sym_int8`, full `248,320`-way FP32 logits across
`74,029` quantized linears and `129` `int8row` tables) on `18` held-out `2048`-token windows
(`36,846` tokens across `6` domains):

| Split | Windows | KLD vs BF16 (nats/tok) | Top-1 Disagreement | Top-5 Agreement | Expected Acceptance | PPL (BF16 → HI2 v6.1) | PPL Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | 3 | 0.250690 | 10.568 % | 98.486 % | 88.447 % | 1.5982 → 1.7435 | 1.09094 |
| `chat_reasoning` | 3 | 0.045175 | 8.044 % | 99.837 % | 92.809 % | 3.5825 → 3.5748 | 0.99784 |
| `agentic_coding` | 3 | 0.326910 | 12.848 % | 97.541 % | 87.018 % | 2.5690 → 2.5479 | 0.99179 |
| `tool_use` | 3 | 0.130757 | 10.796 % | 99.088 % | 89.543 % | 3.3077 → 3.6090 | 1.09110 |
| `deep_research` | 3 | 0.135841 | 12.115 % | 98.958 % | 88.510 % | 4.9486 → 5.2086 | 1.05253 |
| `long_tail` | 3 | 0.105330 | 13.369 % | 99.544 % | 87.727 % | 4.1287 → 3.9028 | 0.94528 |
| **Pooled** | **18** | **0.165784** | **11.290 %** | **98.909 %** | **89.009 %** | **3.1591 → 3.2438** | **1.02681** |

- Pooled summary (`18` windows / `36,846` tokens): `KLD = 0.165784` nats/tok,
  `JSD = 0.030144` nats/tok, Top-1 agreement `88.710 %` (`11.290 %` disagreement), Top-5 agreement
  `98.909 %`, expected token acceptance `89.009 %`, `ΔPPL = +2.681 %` (`PPL = 3.2438` vs `3.1591`,
  `PPL ratio = 1.02681`).

### Reference comparison

Evaluated on the exact same `18` windows (`36,846` tokens) and `BF16` teacher logits:

| Checkpoint | Format & Footprint | KLD vs BF16 | JSD | Top-1 Disagreement | Top-5 Agreement | Expected Acceptance | PPL (Ratio) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | BF16 (`335.28 GiB` / `360.00 GB` safetensors, full multimodal) | 0.000000 | 0.000000 | 0.000 % | 100.000 % | 100.000 % | 3.1591 (1.00000) |
| `BlivionIaG/Qwen3.8-Flash-Next-HI2-3.9bpw` | HI2 v6.1 W4A8 (`131k` balanced + light QAD) + `int8row` PLE (`112.94 GiB` / `121.27 GB` safetensors, includes vision tower) | 0.165784 | 0.030144 | 11.290 % | 98.909 % | 89.009 % | 3.2438 (1.02681) |
| [wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16](https://huggingface.co/wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16) | AWQ W4A16 (`168.31 GiB` / `180.73 GB` safetensors, FP16/BF16 activations) | 0.097996 | 0.018205 | 7.713 % | 99.406 % | 92.284 % | 3.1827 (1.00745) |

## Verification

- **Structural & manifest (`hi2v6_report.json`)**: `ok: true`, `format_version: "6.1"`, `74,029` quantized linears (`96` stacks), `129` `int8row` row tables, `1,132` non-quantized tensors, `31` shards, `3,471` tensor SHA-256 digests (`sha256_manifest_ok: true`).
- **Sampled numerical**: `ok: true` across `8` sampled tensors (`worst_unweighted_energy_loss: 0.01791`).
- **Row table (`int8row`) reconstruction**:
  - `embed_tokens` (`[248,320, 2560]`): NMSE `1.554e-4`
  - PLE n-gram embeddings (`128` × `[2,500,012, 160]`): NMSE `4.344e-5` – `4.368e-5`

## References

- Source model: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`qwen-community-1.0`, see `LICENSE`).
- Quantizer: [BlivionIaG/hi2](https://github.com/BlivionIaG/hi2).
- Serving fork: [opengfx1030/vllm-rdna](https://github.com/opengfx1030/vllm-rdna).
