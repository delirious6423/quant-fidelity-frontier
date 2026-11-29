---
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: gguf
license: mit
tags:
  - text-generation
  - image-text-to-text
  - vision
  - gguf
  - gsq
  - rco
  - quantization
  - pruning
  - expert-pruning
  - mixed-precision
  - wbtek
  - ist-daslab
  - moe
  - deepseek
  - code
---
# WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M
DeepSeek-V4.1-Flash-1017 in less than 64g.

<span style="color: limegreen;">SHARDS 1-5 UPLOAD COMPLETE!!!<br>
<br> Those five files are the only parts which are different from these:
 - [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://hf.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)<br>
 - [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://hf.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)<br>

<span style="color: limegreen;">We are still working on uploading the engram table and vision projector, but they are
<br>hash identical to those in the DASLab repositories above. Use those if you are in a hurry.<br>
<br>For the engram file, rename or make a symbolic link to the engram file you want to use as
<br>shard 6/6 to match names of other shards in same directory. See below for more details.<br>
<br>For the vision projector, rename or make a symbolic link named mmproj-bf16.gguf in the
<br>same directory as the shards, to the DeepSeek-V4.1-Flash-1017 mmproj you want to use.
## Model Overview
- Same experts kept as ISTA-DASLab 50% "Coder" prune
- Weights kept are from ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF-IQ1_M
- Bit for bit copy of kept experts
- No requant loss as no requant was done
- Main weights less than 64g
- Engram stays on drive, can be shared

## Unique Pieces
The first 5 shards are unique to this model. The distribution is more even:
- Shard 1: Metadata
- Shard 2: Layers 0-9
- Shard 3: Layers 10-19
- Shard 4: Layers 20-29
- Shard 5: Layers 30-39

## Engram Table
You probably don't need to download the engram table again if you already have one for any
DeepSeek-V4.1-Flash-1017-GGUF in its own shard. There are different quantizations of the table
available as well, but there is a catch: A shard's metadata needs to match the filename.
This model expects a shard 6 of 6. The three easy solutions are:
 1) Use this engram table from DASLab: [View engram file](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF/blob/main/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf)
 2) Use the hash identical copy of DASLab's for which upload keeps failing...
 3) Go to [unsloth](https://hf.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/engram) for more quants, a README.md and an easy script to set metadata.

In all cases above, the engram file needs to be in the same directory as the other shards,
with a name which matches them. The easy way is to make a symbolic link there, in this case named:
- WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M-00006-of-00006.gguf

As stated above, the header of a shard tells what shard n of n the filename must match.
There are ways to override the shard metadata. See the README.md in item 3 above for
how to use the llama.cpp b12233 --ple switch.

## Vision Projector
Any DeepSeek-V4.1-Flash-1017 vision projector should also work. Make a symbolic link named:
- mmproj-bf16.gguf

where the shards are, pointing to the mmproj you want to use. Ours is named:
- mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf

so it can be placed in a common directory with others without confusion.

## Attribution
WBTek is not associated with ISTA-DASLab or DeepSeek.

This model is constructed using model parts and data posted by ISTA-DASLab.

ISTA-DASLab did all the GSQ and RCO analysis, selected which experts to keep, and quantized
the model the experts were copied from.

A special thank-you to ISTA-DASLab for the hard work you've done on this, and for posting
the your results data. You are awesome!!!
