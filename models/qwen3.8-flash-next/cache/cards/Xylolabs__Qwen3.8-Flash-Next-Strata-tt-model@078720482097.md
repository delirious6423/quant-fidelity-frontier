---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model/blob/main/LICENSE-MODEL
base_model:
- Qwen/Qwen3.8-Flash-Next
pipeline_tag: text-generation
tags:
- blackhole
- moe
- p300x2
- quietbox2
- qwen3.8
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
<h1>Qwen3.8-Flash-Next-Strata-tt-model</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-flash-next-strata-tt-model/) and [tenstorrent/tt-model-manager](https://github.com/tenstorrent/tt-model-manager)

Runs [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) on Blackhole `P300x2` (4 Blackhole chips) using [tt-strata](https://github.com/XylolabsInc/tt-strata) `tensix-runner` source of 2026-12-13, [tensix-runner](https://github.com/XylolabsInc/tensix-runner), and [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels) (commits pinned in `install.sh`) on `ttnn==0.83.0` (OpenAI-compatible HTTP server). The weights come from Qwen's own FP8 version, [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) (`7fb48d708ca6`).

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model in tt-model. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Requires Linux x86_64, Blackhole `P300x2`, TT-KMD >= 2.11, and [`tt-model`](https://github.com/tenstorrent/tt-model-manager). `install.sh` provisions SFPI `7.96.0` in the bundle venv if needed.

```bash
tt-model pull Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model
tt-model serve Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model --port 20000
tt-model check "Say hello in one sentence."
tt-model check --tools
tt-model stop Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model
```

Thinking is off by default. `"chat_template_kwargs": {"enable_thinking": true}` in a request turns it on.

## Performance

| Profile | ISL | OSL | Users | TTFT | pp | tg | W | J/tok | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| p300x2 | 512 | 128 | 1 | 1,151.2 | 444.76 | 61.34 | 196.4 | 3.202 | 4-chip TP4+EP4 d0 (d4096: 60.07; 25.39 GiB/chip) |

Measured on TT-QuietBox 2 (4 x Blackhole p300c, 1x4 FABRIC_1D_RING, stock 125 W TDP per chip), batch 1, plain traced decode (MTP off), stock ttnn 0.83.0, 4 Hz hwmon power summed across 4 chips.

## Limitations

- Requires 4 Blackhole chips connected in a 1x4 ring (TT-QuietBox 2 / 2 x p300c).
- First start builds the local EP4 Strata weight store (~242 GB on NVMe) from upstream weights unless an existing `--store` directory is provided.
- Text-only serving, single user (`max_num_seqs: 1`), default context 4,224 tokens.
- Cold weight load takes ~136 s into 4-chip GDDR6 once the Strata store is packed.

## Changelog

- 2026-12-27: tool results in the model's own format, clear errors for bad requests. Pull the bundle again.

## License

Bundle scripts/server: Apache-2.0. Weights from `Qwen/Qwen3.8-Flash-Next-FP8` keep upstream license (`qwen-community-1.0`, `LICENSE-MODEL`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
