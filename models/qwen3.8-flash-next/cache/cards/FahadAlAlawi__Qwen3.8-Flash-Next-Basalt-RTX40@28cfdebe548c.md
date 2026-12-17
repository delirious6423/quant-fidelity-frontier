---
base_model: Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
license: other
license_name: qwen-community-1.0
license_link: LICENSE
tags:
  - basalt
  - basalt-rtx40
  - qwen3.8
  - moe
library_name: basalt
---

# High-Speed Qwen3.8-Flash-Next Inference with Basalt-RTX40

Website: [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40)

Model files for [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40), an Ada-compatible inference engine for NVIDIA RTX 40-Series GPUs (`sm_89`).

Basalt-RTX40 brings high-performance local inference for the Qwen3.8-Flash-Next mixture-of-experts model to NVIDIA RTX 40-Series desktop and laptop GPUs.

The engine supports flexible expert placement, allowing experts that do not fit in GPU memory to remain in system RAM. It also provides OpenAI-compatible and Anthropic-compatible APIs.

Each `.basalt` file is self-contained: weights, tokenizer, MTP drafter, vision projector, and the int8 hyper-connection table that the engine reads at startup. The expert profile (which experts start in VRAM) ships with the engine.

**Expert formats:** Unsloth UD quants (IQ1_S, IQ1_M, IQ2_XS, IQ3_XXS, IQ4_XS, Q4_K_XL, Q5_K_XL, Q6_K_XL), Q8_0, and NVIDIA NVFP4.

**Available files:** `Qwen3.8-FN-NVFP4-DQ6_K`, `-NVFP4-DQ8`, `-UD-IQ1_S`, `-UD-IQ1_M`, `-UD-IQ2_XS`, `-UD-IQ3_XXS`, `-UD-IQ4_XS`, `-UD-Q4_K_XL`, `-UD-Q5_K_XL`, `-UD-Q6_K_XL`, and `-Q8_0` (each `.basalt`), plus `convert/`.

These are `.basalt` format version 2 files, which require Basalt-RTX40 0.2.0 or later. Version 2 drops engine policy data from the pack (the expert profile now ships with the engine, so a better one never needs a new download) and stores the int8 hyper-connection table, so the engine no longer rebuilds it at every start. Weights are unchanged and output is identical.

Already have a version 1 file? Re-downloading is optional:

```bash
python3 tools/migrations/basalt_v1_to_v2.py OLD.basalt NEW.basalt
```

This converts it locally without re-quantizing (needs numpy and room for a second copy).

See the [file format changelog](https://github.com/FahadAlAlawi/Basalt-RTX40/blob/main/docs/basalt-file-changelog.md).

## Speed

Best measured, single stream, RTX 5090 at 400 W + RTX 5060 Ti peer at 180 W, tokens/s. These are model-pack benchmark results, not RTX 40-Series measurements. Numbers move with every release.

| pack        | prose | structured | chat |
| ----------- | ----- | ---------- | ---- |
| NVFP4-DQ6_K | 307   | 601        | 335  |
| UD-IQ3_XXS  | 342   | 658        | 399  |
| UD-IQ4_XS   | 300   | 608        | 363  |
| UD-IQ2_XS   | 345   | 641        | 396  |
| UD-IQ1_S    | 389   | 763        | 457  |
| UD-IQ1_M    | 364   | 732        | 434  |
| Q8_0        | 112   | 166        | 101  |

For RTX 40-Series performance measurements, see the [Basalt-RTX40 repository](https://github.com/FahadAlAlawi/Basalt-RTX40).

## Quality

Measured with `basalt-bench --quality`: 100 chunks of wikitext-2 (512 tokens each), scored through the decode path against a full-precision BF16 reference of the original model (reference PPL 3.273 on the scored rows).

int8 KV, RTX 5090 at 400 W + RTX 5060 Ti at 180 W. Lower KLD and higher top-1 agreement are closer to full precision. PPL is the pack's own perplexity on the same text; it is not a closeness measure. Only the official model packs are listed.

| pack        | source                                                            | file      | experts   | PPL   | KLD mean | same top-1 |
| ----------- | ----------------------------------------------------------------- | --------- | --------- | ----- | -------- | ---------- |
| UD-IQ1_S    | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 65.6 GiB  | 31.1 GiB  | 3.405 | 0.2676   | 82.76%     |
| UD-IQ1_M    | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 67.1 GiB  | 32.4 GiB  | 3.379 | 0.2560   | 83.19%     |
| UD-IQ2_XS   | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 74.4 GiB  | 39.4 GiB  | 3.289 | 0.1829   | 86.21%     |
| UD-IQ3_XXS  | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 81.6 GiB  | 46.8 GiB  | 3.242 | 0.1188   | 88.67%     |
| UD-IQ4_XS   | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 90.9 GiB  | 56.2 GiB  | 3.231 | 0.0818   | 90.52%     |
| UD-Q4_K_XL  | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 106.7 GiB | 71.7 GiB  | 3.321 | 0.0496   | 92.63%     |
| NVFP4-DQ6_K | [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)  | 122.0 GiB | 63.3 GiB  | 3.304 | 0.0624   | 91.65%     |
| NVFP4-DQ8   | [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)  | 123.3 GiB | 63.3 GiB  | 3.297 | 0.0561   | 92.25%     |
| UD-Q5_K_XL  | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 150.5 GiB | 91.6 GiB  | 3.293 | 0.0255   | 94.82%     |
| UD-Q6_K_XL  | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 160.6 GiB | 101.7 GiB | 3.283 | 0.0209   | 95.22%     |
| Q8_0        | [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | 178.3 GiB | 119.5 GiB | 3.279 | 0.0200   | 95.34%     |

Both NVFP4 packs keep NVIDIA's NVFP4 experts bit for bit; the head and embedding are Q8_0. The `D` suffix names the dense projections' format: `Qwen3.8-FN-NVFP4-DQ6_K` stores them as Q6_K, quantized once from BF16, and `Qwen3.8-FN-NVFP4-DQ8` stores them as Q8_0, which removes most of the 6-bit pack's measurable rounding (KLD 0.0059 lower; every rounding removed, BF16 dense included, is 0.003 lower still) and decodes about 7% slower on prose and 3% on structured output.

Every rounding performed by the engine is measured in the [precision documentation](https://github.com/FahadAlAlawi/Basalt-RTX40/tree/main/docs/precision).

The UD-IQ1_S, UD-IQ1_M, UD-IQ2_XS, UD-IQ3_XXS, UD-IQ4_XS, and NVFP4 packs carry a self-distilled MTP layer (`convert/mtp/rt/dense.bin`) for higher draft acceptance; the others keep the original.

## Run with Basalt-RTX40

Basalt-RTX40 supports these Qwen3.8-Flash-Next model files on NVIDIA RTX 40-Series GPUs.

### 1. Download Basalt-RTX40

Download the latest compatible release for your operating system:

[Basalt-RTX40 Releases](https://github.com/FahadAlAlawi/Basalt-RTX40/releases)

Extract the downloaded archive.

### 2. Download the model

For example, to download the NVFP4-DQ6_K pack:

```bash
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

You can replace the filename with any of the other available `.basalt` packs.

### 3. Configure the model

Create or edit `basalt_config.json`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt",
      "gpu": "0",
      "kv": "int8"
    }
  ],
  "engine": {
    "resident-experts": true
  },
  "server": {
    "port": 8080
  }
}
```

The example selects GPU 0 and int8 KV cache. Adjust the configuration according to your GPU, available memory, and the selected model pack.

### 4. Start the server

```bash
bin/basalt serve --config basalt_config.json
```

For Windows, use the executable included in the Windows release archive.

### 5. Start using the model

Once the server is running, connect through the built-in web interface or use an OpenAI-compatible or Anthropic-compatible client.

For additional setup instructions, see:

- [Basalt-RTX40 Repository](https://github.com/FahadAlAlawi/Basalt-RTX40)
- [Releases](https://github.com/FahadAlAlawi/Basalt-RTX40/releases)

## Conversion kit

`convert/` holds the inputs for `tools/convert/convert.py` (MTP layer, vision projector, draft vocabulary), so any GGUF quant of this model can become a `.basalt` file for Basalt-RTX40.

See the [Basalt-RTX40 Model Files documentation](https://github.com/FahadAlAlawi/Basalt-RTX40/tree/main/docs).

## Sources

- **UD quants, Q8_0**: [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF).
- **NVFP4 experts**: [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4).
- **MTP drafter**: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) BF16 MTP tensors.
- **Inference engine**: [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40).

## License

All files here are derived from Qwen3.8-Flash-Next and are distributed under the Qwen Community License 1.0, whose notice is included in this repository and inside every `.basalt` file.

Businesses offering Model as a Service or an AI coding/office assistant need a separate license from Qwen for commercial use, and products above 100M monthly users or US$20M monthly revenue must display the model name. The LICENSE has the binding terms.

The Basalt-RTX40 engine is distributed under the MIT License.