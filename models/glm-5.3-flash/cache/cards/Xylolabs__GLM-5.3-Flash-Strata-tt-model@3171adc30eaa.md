---
license: mit
base_model:
- zai-org/GLM-5.3-Flash
pipeline_tag: text-generation
tags:
- blackhole
- glm
- mckp
- moe
- p300x2
- quietbox2
- strata
- tenstorrent
- thin
- tp4-ep4
- tt-model-cache
- tt-model-catalog
- tt-model-manager
- vllm
base_model_relation: quantized
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>GLM-5.3-Flash-Strata-tt-model</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/glm-5.3-flash-strata-tt-model/) and [tenstorrent/tt-model-manager](https://github.com/tenstorrent/tt-model-manager)

Runs [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) on Blackhole `P300x2` (4 Blackhole chips) using [tt-strata](https://github.com/XylolabsInc/tt-strata) `tensix-runner` source of 2026-12-13, [tensix-runner](https://github.com/XylolabsInc/tensix-runner), and [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) (commits pinned in `install.sh`) on `ttnn==0.83.0` (OpenAI-compatible HTTP server). Weights load from [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (`46a050bec130`).

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/GLM-5.3-Flash-Strata-tt-model in tt-model. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Requires Linux x86_64, Blackhole `P300x2`, TT-KMD >= 2.11, and [`tt-model`](https://github.com/tenstorrent/tt-model-manager). `install.sh` provisions SFPI `7.96.0` in the bundle venv if needed.

```bash
tt-model pull Xylolabs/GLM-5.3-Flash-Strata-tt-model
tt-model serve Xylolabs/GLM-5.3-Flash-Strata-tt-model --port 20000
tt-model check "Say hello in one sentence."
tt-model stop Xylolabs/GLM-5.3-Flash-Strata-tt-model
```

## Performance

| Profile | ISL | OSL | Users | TTFT | pp | tg | W | J/tok | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| p300x2 | 512 | 128 | 1 | 2,325.0 | 220.23 | 27.18 | 196.4 | 7.224 | 4-chip TP4+EP4 d0 (d4096: 26.64; 28.19 GiB/chip) |

Measured on TT-QuietBox 2 (4 x Blackhole p300c, 1x4 FABRIC_1D_RING, stock 125 W TDP per chip), batch 1, plain traced decode (MTP off), stock ttnn 0.83.0, 4 Hz hwmon power summed across 4 chips.

## Limitations

- Requires 4 Blackhole chips connected in a 1x4 ring (TT-QuietBox 2 / 2 x p300c, 128 GB total GDDR6).
- First start builds the local EP4 Strata weight store (~295 GB on NVMe) from upstream weights unless an existing `--store` directory is provided.
- Text-only serving, single user (`max_num_seqs: 1`), default context 4,224 tokens.
- Cold weight load takes ~109 s into 4-chip GDDR6 once the Strata store is packed.

## License

Bundle scripts/server: Apache-2.0. Weights from `zai-org/GLM-5.3-Flash` keep upstream license (`mit`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
