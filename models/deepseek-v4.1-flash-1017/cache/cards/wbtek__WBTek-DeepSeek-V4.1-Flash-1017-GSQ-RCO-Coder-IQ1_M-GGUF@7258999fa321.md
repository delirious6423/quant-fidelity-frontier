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
  - llama.cpp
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
# WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M-GGUF

DeepSeek-V4.1-Flash-1017 in less than 64g!!!

Only 63.4g without the 111g engram table, which isn't loaded into RAM. This
<br>quant can even run CPU only in 64g RAM. Not blindingly fast that way, but
<br>it does run without swap thrashing.  At 72.1g, IQ2_XXS thrashes in 64g.

<span style="color: limegreen;">UPLOAD COMPLETE!!!</span>

## Quick Start
<span style="color: yellowgreen;">The first five shards are the only files different from these repositories:</span>
 - [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://hf.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
 - [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://hf.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)

<span style="color: yellowgreen;"><br>If you have a related engram table you might not need to download this file:</span>
<span style="color: lightpink;"><br>WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M-00006-of-00006.gguf</span>
<span style="color: yellowgreen;"><br>You can share the engram table between models or replace it. See below for details.<br>
<br>For the vision projector, rename or make a symbolic link named mmproj-bf16.gguf in the
<br>same directory as the shards to the DeepSeek-V4.1-Flash-1017 mmproj you want to use.</span>
## Model Overview
- Same experts kept as ISTA-DASLab 50% "Coder" prune
- Weights kept are copied from DASLab's unpruned IQ1_M quant
- Bit for bit copy of kept experts
- No requant loss as no requant was done
- Main weights take less than 64g RAM
- Engram stays on drive, can be shared between models
- Engram table can be replaced with better quant

## Unique Pieces
The first 5 shards are unique to this model. Shards 2-5 are about the same size.
<br>The distribution is more even now:
- Shard 1: Metadata only
- Shard 2: Layers 0-9
- Shard 3: Layers 10-19
- Shard 4: Layers 20-29
- Shard 5: Layers 30-39

## Engram Table
You probably don't need to download the engram table again if you already have
<br>one for any DeepSeek-V4.1-Flash-1017-GGUF in its own shard. Different quants
<br>of the table work too. The catch: A shard's metadata needs to match the
<br>filename. This model expects shard 6 of 6. Two easy solutions are:
 1) Just download the one in this repository. It has the same hash as DASLab's
    <br> DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf. Metadata for both is 6/6.
 3) Go to [unsloth](https://hf.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/engram) for more quants, a README.md and a script to patch metadata.

In all cases above, the engram file needs to be in the same directory as
<br>the other shards, with a name which matches them. The easy way is to make
<br>a symbolic link there, in this case named:
- WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M-00006-of-00006.gguf

As stated above, the header of a shard tells what shard n of n the filename must
<br>match. There are ways to override the shard metadata. See the Unsloth README.md
<br>mentioned in item 2 above for how to use the llama.cpp b12233 --ple switch.

## Vision Projector
Any DeepSeek-V4.1-Flash-1017 vision projector should also work. Make a symbolic
<br>link named:
- mmproj-bf16.gguf

where the shards are, pointing to the mmproj you want to use. Ours is named:
- mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf

so it can be placed in a common directory with others without confusion.

## Attribution
WBTek is not associated with ISTA-DASLab or DeepSeek.

This model is constructed using model parts and data posted by ISTA-DASLab.

ISTA-DASLab did all the GSQ and RCO analysis, selected which experts to keep,
<br>and quantized the model the experts were copied from.

A special thank-you to ISTA-DASLab for the hard work you've done on this,
<br>and for posting the your results data. You are awesome!!!
