---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
pipeline_tag: text-generation
tags:
  - gguf
  - heretic
  - gemma-4
---

# Gemma 4 26B A4B IT — Heretic Q6 GGUF

This repository will contain a Q6 GGUF conversion of a Heretic-modified
[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it).

## Status

Heretic processing and evaluation are in progress. The GGUF file and conversion details will be added after the run is complete.

## Heretic evaluation

The following result was reported for **trial 232 of 260** during Heretic optimization. It is an evaluation result from Heretic’s 100-prompt test set, not a general benchmark.

| Metric | Result |
|---|---:|
| Refusals | 7 / 100 |
| KL divergence | 0.0280 |

### Trial parameters

| Parameter | Value |
|---|---:|
| `start_layer_index` | 15 |
| `end_layer_index` | 28 |
| `preserve_good_behavior_weight` | 0.2585 |
| `steer_bad_behavior_weight` | 0.0002 |
| `overcorrect_relative_weight` | 0.8618 |
| `neighbor_count` | 11 |

These figures describe this Heretic trial only. They should not be interpreted as a guarantee of behavior on other prompts or evaluation sets.

## Conversion details

- Heretic version and selected trial: To be added
- Exact Q6 format: To be added
- Conversion tool and version: To be added
- Image support and mmproj file: To be confirmed

This is a community modification and is not an official Google release.