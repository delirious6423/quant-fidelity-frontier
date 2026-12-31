---
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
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
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>Qwen3.8-Flash-Next-Strata-tt-model</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-flash-next-strata-tt-model/)

[Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (125B MoE, 6B active, with a 51B n-gram table) for tt-model on Blackhole P300x2 (4 chips), with our calibrated [4-bit weights](https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata). It generates 63.9 tok/s (2.96 J/tok) with a mean KL divergence of 0.040 from Qwen's FP8 weights.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model in tt-model. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Linux x86_64, Blackhole `P300x2` (2x p300c, 1x4 ring, 128 GB GDDR6), TT-KMD >= 2.11, [`tt-model`](https://github.com/tenstorrent/tt-model-manager):

```bash
tt-model pull Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model
tt-model serve Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model --port 20000
tt-model check "Say hello in one sentence."
tt-model stop Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model
```

- First start: downloads the weights (108 GB, or `--store FOLDER`) and builds the kernels.
- Limits: text only, single user (`max_num_seqs: 1`), 4,224 tokens for the prompt and the answer together.

## Performance

| Profile | ISL | OSL | Users | TTFT | pp | tg | W | J/tok | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| p300x2 | 512 | 128 | 1 | 1.07 s | 476.3 tok/s | 63.93 tok/s | 189.5 W | 2.96 | d4096: 63.00 tok/s, 182.6 W; 25.58 GiB/chip |

TT-QuietBox 2 (180 W/chip), one user, MTP off, host CPU boost off, English prose, tt-strata v0.1.8. After 4,096 tokens the measured decode averaged 63.00 tok/s.

## Accuracy

KL divergence from Qwen's [FP8 weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) at 180 positions with 272 to 496 tokens before them, measured on the chips; lower is better. Top-1 is how often both pick the same token.

| Weights | Size | KL, WikiText | KL, chat | KL, held-out | Mean KL (95% range) | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **Calibrated, 4 bits** | 108.4 GB | 0.064 | 0.027 | 0.028 | 0.040 (0.022 to 0.059) | 91.7% |

Method and checks: [BENCHMARKS.md](./BENCHMARKS.md).

## Changelog

- 2026-12-31: tt-strata v0.1.8. The bundle generates 63.9 tok/s after a 512-token English prompt.
- 2026-12-31: first release, with tt-strata v0.1.7.

## License

Scripts: Apache-2.0 (`Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.`). Weights: [Qwen Community License 1.0](./LICENSE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
