---
base_model:
  - ornith-ai/Ornith-1.5-35B-A3B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
license: mit
quantized_by: V3sr
tags:
  - gguf
  - llama.cpp
  - chonk.cpp
  - qwen35moe
  - moe
  - imatrix
  - mtp
  - 24gb-gpu
  - 16gb-gpu
---

# Ornith-1.5-35B-A3B GGUF

For a 16K context on a 24 GB GPU, use `Q4_K_M-Q8p`. Ornith 1.5 uses `qwen35moe` with MTP and has 35.5B parameters, 3B active.

For image input, add [mmproj-Ornith-1.5-35B-BF16.gguf](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF).

```bash
python chonk_launch.py -m models/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf --ctx 16384
```

<details><summary>24 GB GPU with expert caching</summary>

```bash
LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
./bin/llama-server -m models/Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf \
  -c 16384 -ngl 99 -cmoe --moe-cache-mib 12288 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --host 127.0.0.1 --port 8080
```

</details>

## How the quants differ

The recommended build keeps the SSM gates and `nextn.eh_proj` in F16. Attention, shared experts, embeddings and output use `Q8_0`. The `F16p` builds keep all of those tensors in F16.

For the Q4 builds, the down projections use `Q5_K` with `Q8p` and `Q6_K` with `F16p`.

## WikiText 2

I tested 8 x 512 tokens against `ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-BF16.gguf`. Standard `Q4_K_M` scored 0.058 mean KLD. All four builds below met the `<= 0.050` cutoff.

The baseline PPL differs between runs. See `ornith15_receipt.json` for the values.

|File|Size|Mean KLD vs BF16|PPL|Top-1 agreement|
|:---|---:|---:|---:|---:|
|`Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf`|`22.00 GiB`|`0.043806 +/- 0.002584`|`7.5588` (base `7.4591`)|`90.73%`|
|`Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf`|`24.63 GiB`|`0.039918 +/- 0.002468`|`7.5156` (base `7.5397`)|`91.08%`|
|`Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf`|`26.52 GiB`|`0.028103 +/- 0.001635`|`7.4863` (base `7.5397`)|`93.48%`|
|`Ornith-1.5-35B-A3B-Q6_K-F16p.gguf`|`29.91 GiB`|`0.023866 +/- 0.001739`|`7.5554` (base `7.5397`)|`93.97%`|

<details><summary>SHA-256 checksums</summary>

|File|Exact Bytes|SHA-256|
|:---|---:|:---|
|`Ornith-1.5-35B-A3B-Q4_K_M-Q8p.gguf`|`23,624,382,752`|`298a253b6ed3672f808ea463bab088f95be8349964d692697a1dfffc8db65ae9`|
|`Ornith-1.5-35B-A3B-Q4_K_M-F16p.gguf`|`26,441,709,856`|`95fbbee26ebffe2bb5b1d730b6c6e71dcb6c0e0fbefdab4f3779c583d7c0c3bc`|
|`Ornith-1.5-35B-A3B-Q5_K_M-F16p.gguf`|`28,480,141,600`|`4f3bd717988360f091a9aafdf71ec1a62503748ad9cba72d35b5ae1100f3748b`|
|`Ornith-1.5-35B-A3B-Q6_K-F16p.gguf`|`32,116,603,168`|`74733f63f79e7ada3c33e0e766c583ed9b477a6265e24a330463864e2e91c1aa`|

</details>

[chonk.cpp](https://github.com/V3sr/chonk.cpp) | [Discussions](https://github.com/V3sr/chonk.cpp/discussions/18) | <andy@v3sr.ca>
