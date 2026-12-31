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
- tp4-ep4
- vllm
---
<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg">
  <img class="mx-auto" alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>
<h1>Qwen3.8-Flash-Next-Strata</h1>
</div>

[Model Zoo run guide](https://modelzoo.xylolabs.com/m/qwen3.8-flash-next-strata/)

Strata weights of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (125B MoE, 6B active, with a 51B n-gram table) for four Tenstorrent Blackhole chips. The 108.4 GB store generates 63.9 tok/s with a mean KL divergence of 0.040 from Qwen's FP8 weights.

## Quickstart with agents

Give your coding agent this prompt:

```text
Run https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata in tt-model. Follow "Slowstart for humans" on its card.
```

## Slowstart for humans

Use a TT-QuietBox 2 (`P300x2`) with [`tt-model`](https://github.com/tenstorrent/tt-model-manager) and the [tt-model package](https://huggingface.co/Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model), which downloads these weights on its first start.

```bash
tt-model pull Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model
tt-model serve Xylolabs/Qwen3.8-Flash-Next-Strata-tt-model --port 20000
tt-model check "What is the capital of France?"
```

Text only, one user, 4,224 tokens for the prompt and the answer together.

## Accuracy

KL divergence from Qwen's [FP8 weights](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) at 180 positions with 272 to 496 tokens before them, measured on the chips; lower is better. Top-1 is how often both pick the same token.

| Weights | Size | KL, WikiText | KL, chat | KL, held-out | Mean KL (95% range) | Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **Calibrated, 4 bits** | 108.4 GB | 0.064 | 0.027 | 0.028 | 0.040 (0.022 to 0.059) | 91.7% |

The codes of the experts and of the n-gram table were fitted on 448 pieces of 2,048 tokens that are not in the test.

## Performance

| Prompt | Answer | TTFT | Prompt speed | Generation | Power | J/token | Memory per chip |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 128 | 1.07 s | 476.3 tok/s | 63.93 tok/s | 189.5 W | 2.96 | 25.58 GiB |

TT-QuietBox 2 (180 W/chip), one user, MTP off, host CPU boost off, English prose, tt-strata v0.1.8. After 4,096 tokens the measured decode averaged 63.00 tok/s.

Method and checks: [BENCHMARKS.md](./BENCHMARKS.md).

## License

Weights: [Qwen Community License 1.0](./LICENSE). Attribution is in [NOTICE](./NOTICE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
