---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
base_model:
  - Qwen/Qwen3.8-Flash-Next
  - bartowski/Qwen3.8-Flash-Next-GGUF
pipeline_tag: image-text-to-text
tags:
  - gguf
  - qwen3.8
  - qwen4exp
  - tideglass
  - orcarouter
  - abliterated
  - mixed-precision
  - gcnstrata
  - gfx906
  - mi50
  - mtp
---

# Tideglass OrcaRouter Qwen3.8-Flash-Next B3 Abliterated Q4_0

Standalone, statically abliterated **Qwen3.8-Flash-Next** weights with restored **BF16 hyper-connections** and an embedded **IQ4_NL PLE table**. This is the **B3** checkpoint used by the four-GPU gfx906 production deployment of **[GCNStrata](https://github.com/0FL01/GCNStrata)**.

The three split GGUF files form one complete main checkpoint: **101,513,070,720 bytes (94.54 GiB)** and **1,224 tensors**. The repository also includes a ready-to-use Strata pack, the native MTP runtime files, a separate shared-Q8_0 MTP GGUF, and an F16 vision projector.

## What is in B3

- **Base:** [bartowski's Q4_0 quantization](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF/tree/db3a185731e162be9ffa4d52d20d7509939e60e8/Qwen3.8-Flash-Next-Q4_0), pinned to revision `db3a185731e162be9ffa4d52d20d7509939e60e8`.
- **Static abliteration:** the OrcaRouter refusal direction distributed by [Goghor](https://huggingface.co/Goghor/Strata-Qwen3.8-Flash-Next-Abliteration/tree/579445138345fc68b32f640916da309efb1cf322) is projected into 146 stored tensors: token embeddings, attention/SSM outputs, routed and shared expert down projections, and PLE value. The edit is already in the weights; no runtime control-vector flag is needed.
- **BF16 hyper-connections:** 192 HC projection tensors are restored from the pinned bartowski BF16 donor.
- **Embedded PLE:** the active Unsloth IQ4_NL table and the projected BF16 PLE value are part of the main GGUF. No external PLE donor download is needed.
- **Mixed precision:** Q4_0 is the base quantization label. B3 also contains Q4_1, Q5_0, Q6_K, Q8_0, IQ4_NL, BF16, F16 and F32 tensors; the target vocabulary head is Q6_K.

Architecture: `qwen4exp`, 48 blocks, hidden size 2,560, 512 routed experts per block and top-10 routing. The GGUF context length is **262,144 tokens**. A larger context is an explicit engine/YaRN configuration, not a different checkpoint.

## Files

All three main shards are required and must remain together with their original names.

| File or directory | Role | Size |
| --- | --- | ---: |
| `orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0-00001-of-00003.gguf` | Main checkpoint, shard 1 | 39,975,938,400 B |
| `orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0-00002-of-00003.gguf` | Main checkpoint, shard 2 | 40,156,007,392 B |
| `orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0-00003-of-00003.gguf` | Main checkpoint, shard 3 | 21,381,124,928 B |
| `strata-pack/` | Ready-made dense pool, native-expert index and tokenizer | ~1.55 GB |
| `mtp/dense.bin`, `dense.txt`, `experts.bin`, `draft_vocab*.bin` | GCNStrata MTP runtime; Q8_0 dense projections, BF16/F32 auxiliaries and Q2_0-layout experts | ~825 MB |
| `mtp/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | Separate shared-target MTP GGUF | 2,786,568,256 B |
| `vision/mmproj-Qwen3.8-Flash-Next-f16.gguf` | Optional vision projector | 904,003,840 B |
| [`manifest.json`](./manifest.json), [`tensor-manifest.json`](./tensor-manifest.json) | File and main-tensor hashes, sources and build identity | JSON |
| [`SHA256SUMS`](./SHA256SUMS) | Integrity checks for the published bundle | Text |

The complete bundle is approximately **107.58 GB**. The MTP GGUF and the ready-made MTP runtime are separate artifacts: `--mtp` takes the runtime directory used by the example below.

## Download

### Main checkpoint only

```sh
hf download MECHUK/Tideglass-OrcaRouter-Qwen3.8-Flash-Next-GGUF \
  --include 'orcarouter-*.gguf' --local-dir weights
```

### Ready-to-run text bundle for GCNStrata

From the root of your GCNStrata checkout:

```sh
hf download MECHUK/Tideglass-OrcaRouter-Qwen3.8-Flash-Next-GGUF \
  --exclude 'vision/*' --exclude 'mtp/*.gguf' --local-dir weights
```

### Complete bundle, including vision and the MTP GGUF

```sh
hf download MECHUK/Tideglass-OrcaRouter-Qwen3.8-Flash-Next-GGUF \
  --local-dir weights

(cd weights && sha256sum -c SHA256SUMS)
```

For a partial download, check the downloaded files with:

```sh
(cd weights && sha256sum --ignore-missing -c SHA256SUMS)
```

## Inference on AMD MI50 / gfx906

**Engine: [GCNStrata — AMD gfx906 inference](https://github.com/0FL01/GCNStrata)**, using the native **`strata`** backend. See its [Linux build instructions](https://github.com/0FL01/GCNStrata#build-on-linux) and [AMD HIP guide](https://github.com/0FL01/GCNStrata/blob/main/docs/AMD_HIP.md).

The reference system has **four 16 GiB gfx906 GPUs**, **121 GiB usable host RAM**, PCIe peer access, Linux and community ROCm/HIP 7.14. Execution is hybrid: GPU-resident expert caches plus host-resident weights and PLE. The complete checkpoint is not stored entirely in the 64 GiB of GPU memory.

Build the `strata` target into `build-906/`, download the text bundle to `weights/`, then run from the GCNStrata checkout root:

```sh
python3 -m serve.server --engine strata \
  --config weights/examples/gcnstrata-mi50.json \
  --host 127.0.0.1 --port 8080
```

The supplied [four-GPU example](./examples/gcnstrata-mi50.json) uses the ready-made pack, native GGUF experts, embedded PLE, INT8 KV, MTP and a 262,144-token capacity. Its relative paths assume the layout above. The pack's native-expert index refers to the published shard names: keep those names unchanged.

The production-qualified engine revision is [`e65bb8ed`](https://github.com/0FL01/GCNStrata/commit/e65bb8ed). The current serving deployment additionally sets capacity to 393,216 with `--rope-scaling yarn --rope-scale 1.5 --yarn-orig-ctx 262144`. The example keeps the GGUF's native 262,144-token capacity.

The OpenAI-compatible endpoint is `http://127.0.0.1:8080/v1`. Keep the loopback bind for local use; configure authentication before exposing the server to a network.

To regenerate the main Strata pack instead of using the supplied one:

```sh
python3 tools/iq_pack.py \
  --gguf weights/orcarouter-Qwen3.8-Flash-Next-B3-Abliterated-Q4_0-00001-of-00003.gguf \
  --out weights/strata-pack-rebuilt --compat-bf16
```

Point `--pack` and `tokenizer` in your config at the rebuilt directory. The provided `mtp/` runtime is loaded independently. For image inputs, use GCNStrata's [vision helper](https://github.com/0FL01/GCNStrata/tree/main/tools/vision) with the supplied projector and the first B3 shard as its model/tokenizer source.

## Build and integrity

[`BUILD.md`](./BUILD.md) describes the tensor changes and component layout. [`manifest.json`](./manifest.json) records pinned inputs, the build ID, exact component sizes and SHA-256 hashes. [`tensor-manifest.json`](./tensor-manifest.json) records all 1,224 main-model tensor payload hashes.

| Main shard | SHA-256 |
| --- | --- |
| 1 | `c987cedad23b648edef57ec749ac4f1b380a632ba5c649db6f4949699179eafd` |
| 2 | `408cc68b1a7f22435094aeb78242d149ac09db7bf56693a39f7893fc6d607269` |
| 3 | `15b00f9ae77617e36118f0a701749c342182281988b4b9dbe6f284c773161233` |

## License and credits

Weights: **[Qwen Community License 1.0](./LICENSE)**.

- **Qwen** — [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- **bartowski** — the pinned Q4_0 base and BF16 HC donor.
- **Unsloth** — the IQ4_NL PLE table used by this checkpoint.
- **OrcaRouter** — [Qwen3.8-Flash-Next-Uncensored](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored), the edited release behind the recovered direction.
- **Goghor** — the pinned refusal-direction distribution; **Dominik Bucko** — [direction recovery and source JSON](https://github.com/DominikBucko/qwen38-flash-next-2x3090/tree/939905b0dab8c6eb3852ff35cbbd42d098af2451).
- **Arditi et al. (2024)** — [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).
- **Strata contributors and GCNStrata** — the inference engine, packing tools and gfx906 runtime.
