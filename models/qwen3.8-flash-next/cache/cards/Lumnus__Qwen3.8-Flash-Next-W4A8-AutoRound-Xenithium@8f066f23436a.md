---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: LICENSE
pipeline_tag: image-text-to-text
tags:
- qwen
- moe
- quantized
- w4a8
- int8
- int4
- autoround
- xenithium
- intel-arc
---

# Qwen3.8-Flash-Next-W4A8-AutoRound-Xenithium

Our [Qwen3.8-Flash-Next-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound) (tag `v2`), converted into the checkpoint format of the [Xenithium](https://github.com/Niluthon/Xenithium) engine, so that Xenithium serves it as downloaded. **It loads only in Xenithium.** It is not a vLLM or transformers checkpoint; for those use the original repository.

## What is inside

1. Routed experts: int4, group size 128, symmetric, in AutoGPTQ packing (`experts-LNN.safetensors`, one file per layer). The codes and the fp16 scales are the original's, moved without change.
2. Dense trunk: the original's INT8 per-channel weights, dequantised once to BF16 (`trunk-NN`, `lm_head-00`, `vision-00`, `ple-00`). The experts were tuned for INT8 activations; Xenithium quantises activations inside its kernels, so no activation scales ship.
3. PLE n-gram table: the INT8 row-scale table of the original, cut into row ranges (`ple-int8-NN.safetensors`). There is no BF16 table.
4. Tokenizer, chat template (with the thinking switch of `v2`), generation config and the base's `LICENSE`, as in the original.

The conversion moves bytes and re-quantises nothing; we compared every tensor of the result with the folder we had served before.

## Download and serve

Needs the Xenithium server built from [Lumnus/Xenithium](https://github.com/Lumnus/Xenithium) (branch `main`), on Intel Arc Pro B70 (see its README for the build). The flags are described in the repository's `docs/server-env.md`.

```bash
hf download Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound-Xenithium \
  --local-dir ~/models/Qwen3.8-Flash-Next-W4A8-AutoRound-Xenithium

xenithium-server --model ~/models/Qwen3.8-Flash-Next-W4A8-AutoRound-Xenithium \
  --served-model-name qwen38-flash-next --host 127.0.0.1 --port 8000 \
  --tp 2 --context 262144 --kv int8-v4 --slots 16
```

For speculative decoding add `--drafter-model <folder>` with a DFlash 2 drafter for this model (see `docs/server-env.md`, `XEN_DRAFTER_MODEL`); without it the server uses the model's own drafter settings.

## What was run

Engine: Xenithium, Lumnus fork `main` at commit `bdff2195`, built with oneAPI 2026.2 and compute runtime 26.44. This folder was served on two Arc Pro B70 cards (`--tp 2`) with the 262,144-token context and 16 slots. Checks that passed: short answers at temperature 0, thinking switched on and off, a tool call parsed from the reply, structured output, repeated-prefix requests, and concurrent streams.

## Not tested

1. Four cards, one card, and any card other than the B70 (upstream also lists B65, B60 and B50).
2. Images and video: the vision weights are in the folder; we did not test them with this folder.
3. Quality benchmarks of the converted folder. The original's results are on its card; we expect the same numbers because the tensors are the same, and have not re-measured.
4. Upstream's own Xenithium builds, other engines, other operating systems.

## Known limits

Stray Han characters can appear on non-Chinese prompts, as in the base; Xenithium has `--cjk-mask`.

## License and attribution

Derivative of Qwen3.8-Flash-Next under the Qwen Community License 1.0; `LICENSE` is the base's, unchanged. Base model and tokenizer by the Qwen team. The engine and the checkpoint format are by Niluthon ([Xenithium](https://github.com/Niluthon/Xenithium), Apache-2.0); Lumnus's changes are in [Lumnus/Xenithium](https://github.com/Lumnus/Xenithium). Quantization with Lumnus' fork of [Intel AutoRound](https://github.com/intel/auto-round) (Apache-2.0). Lumnus is not affiliated with Qwen, Intel or Niluthon.
