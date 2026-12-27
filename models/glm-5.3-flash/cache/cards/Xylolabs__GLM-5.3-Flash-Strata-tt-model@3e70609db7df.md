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

Runs [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) on Blackhole `P300x2` (4 Blackhole chips) using [tt-strata](https://github.com/XylolabsInc/tt-strata) v0.1.4, [tensix-runner](https://github.com/XylolabsInc/tensix-runner), and [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) (commits pinned in `install.sh`) on `ttnn==0.83.0` (OpenAI-compatible HTTP server). Weights load from [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) (`46a050bec130`).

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
| p300x2 | 512 | 128 | 1 | 2.36 s | 216.5 tok/s | 28.61 tok/s | 186.9 W | 6.53 | 4-chip TP4+EP4, traced (d4096: 28.24 tok/s, 191.8 W; 27.37 GiB/chip) |

TT-QuietBox 2 (180 W/chip), batch 1, MTP off, host CPU Ryzen 9 9950X with boost off (4.3 GHz). The prompt is English prose. Decoding replays a recorded step.

## Limitations

- Requires 4 Blackhole chips in a 1x4 ring (2x p300c, 128 GB GDDR6).
- Disk: the first start downloads the original weights (328 GB) and packs them into a store of about 115 GB, unless `--store` names a folder that has one.
- Startup: the first start builds the kernels for every prompt length before the server listens. With a packed store this took 234 s on a TT-QuietBox 2; later starts take less than 2 minutes.
- Text only, single user (`max_num_seqs: 1`), 4,224-token context.

## Changelog

- 2026-12-27: installs tt-strata v0.1.4, and the first start is much faster: ready after 234 s instead of 1,621 s on a TT-QuietBox 2, with a packed store. Pull the bundle again.

## License

Bundle scripts/server: Apache-2.0. Weights from `zai-org/GLM-5.3-Flash` keep upstream license (`mit`, `LICENSE-MODEL`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
