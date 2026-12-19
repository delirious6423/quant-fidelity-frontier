---
license: mit
base_model: ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
tags:
- fjotur
- integer
---

# Ornith-1.5-35B-A3B, integer model for Fjotur

[ornith-ai/Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/tree/10fbf86fed7ecee4a061f8b499a618f46001cac1) (its configuration and license at commit `10fbf86fed7e`; its weights from a quantized file, below), converted to the integer model that
[Fjotur](https://github.com/fjotur/fjotur) runs. Fjotur pools your own machines to run one model across
them; its engines compute this model with whole numbers only, so for the same request they have written the same text
on every kind of device measured so far. The measurements are in Fjotur's README.

You don't need to download this by hand: Fjotur fetches it itself, pinned to a commit of this repository and to the
sha256 below.

| File | Size | sha256 |
| --- | --- | --- |
| `ornith-ai--Ornith-1.5-35B-A3B.npz` | 22,381,401,094 bytes (20.8 GiB) | `a3dde94d7c0bae402046c3e573cdc2cebe9f9beff115ae66ab9271904656d078` |

## How it was made

Not from the original weights directly, but from `Ornith-1.5-35B-Q4_K_M.gguf` of
[ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/tree/12393612fd4f730ff5aadc23e9b8f9648aa49ceb) (commit `12393612fd4f`, sha256
`42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f`), in which ornith-ai had quantized them. The weights that file keeps in blocks are
taken block by block, the small numbers as they stand there and their scales as whole numbers: they are
not quantized a second time. What it keeps in floating point, and the rest of the model, is made into whole
numbers by Fjotur's reference conversion (`reference/` in the Fjotur repository, which also defines the model
step by step). The values going into the model's large sums are 8-bit, scaled
per run of 32 columns (`values.run`);
the setting is recorded in the file. The file is a NumPy `.npz` archive and has no executable content.

## How it differs from the original

The integer model is not the floating-point one it was made from, so for the same prompt it does not always
choose the tokens the original would. This file and the original each read the same 8 conversations, written in
the model's own chat format, and were set side by side at every position: at 1,536 of 1,722 positions
(89.2%) both gave the same most likely next token, and at 1,233 of the 1,332 where the model
would be writing its last answer (92.6%). Their distributions over the next token were 0.0777 nats
apart on average. The conversations were read, not written by the model: this says how alike the two compute a
given text, not how often a whole answer comes out the same. The weights that read them as the original: the original's own files (`model-00001-of-00016.safetensors`, `model-00002-of-00016.safetensors`, `model-00003-of-00016.safetensors`, `model-00004-of-00016.safetensors`, `model-00005-of-00016.safetensors`, `model-00006-of-00016.safetensors`, `model-00007-of-00016.safetensors`, `model-00008-of-00016.safetensors`, `model-00009-of-00016.safetensors`, `model-00010-of-00016.safetensors`, `model-00011-of-00016.safetensors`, `model-00012-of-00016.safetensors`, `model-00013-of-00016.safetensors`, `model-00014-of-00016.safetensors`, `model-00015-of-00016.safetensors`, `model-00016-of-00016.safetensors`).

On the license: the original model declares MIT only on its card (https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B, looked at on 2026-12-17); neither it nor ornith-ai/Ornith-1.5-35B-A3B-GGUF keeps a LICENSE file or names a copyright holder, so the LICENSE here is the MIT text as the card declares it, with the repository's owner, ornith-ai, as the holder.

Its table of positions reaches 131,072 positions. The conversations measured above are each under 310 tokens long, so how it reads past them is not shown by them.

## License

MIT, the license of the original model and of ornith-ai/Ornith-1.5-35B-A3B-GGUF. ornith-ai declares it on the model's card and keeps no license file
in its repository, so `LICENSE` here is the MIT License's own text. The only change made is the
conversion described above.
