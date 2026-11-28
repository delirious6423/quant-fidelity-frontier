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
64g DeepSeek-V4.1-Flash-1017

<span style="color: orangered;">UPLOAD IN PROGRESS</span>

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
No need to download if you already have an engram table for DeepSeek-V4.1-Flash-1017
as shard 6 of 6. Make a symbolic link to it in the same directory as the other shards named:
- WBTek-DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ1_M-00006-of-00006.gguf

The header of a shard tells what shard n of n it must be. The shard numbers in the filename
must match the header.

Shard GGUF headers can be patched to match a new configuration. Unsloth has a python script
to change the n of n location of an engram table.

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

Thank-you ISTA-DASLab for your hard work. You are awesome!!!