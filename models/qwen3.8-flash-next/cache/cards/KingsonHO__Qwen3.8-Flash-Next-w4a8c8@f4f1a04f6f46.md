---
library_name: transformers
license: other
license_name: qwen-community-1.0
license_link: https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next/file/view/master/LICENSE
pipeline_tag: image-text-to-text
base_model:
  - Qwen/Qwen3.8-Flash-Next
base_model_relation: quantized
---
# Qwen3.8-Flash-Next-w4a8c8

## 1. 基本信息

| 项目 | 信息 |
| --- | --- |
| 原始模型名 | Qwen3.8-Flash-Next |
| 原始模型链接 | [Qwen3.8-Flash-Next](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next) |
| 量化工具 | [msModelSlim 26.1.0（Ascend 主仓 master）](https://gitcode.com/Ascend/msmodelslim) |
| msModelSlim commit id | [`576f46b056c3a0c5acb28fbd1c4940ec53f03877`](https://gitcode.com/Ascend/msmodelslim/blob/576f46b056c3a0c5acb28fbd1c4940ec53f03877/lab_practice/qwen4_exp_flash_next/qwen3_8_flash_next_w4a8c8.yaml) |

## 2. 量化脚本

```bash
export OMP_NUM_THREADS=12

msmodelslim quant \
  --model_path "{浮点权重路径}" \
  --save_path "{量化权重路径}" \
  --device npu \
  --device_id 0 \
  --model_type Qwen3.8-Flash-Next \
  --config lab_practice/qwen4_exp_flash_next/qwen3_8_flash_next_w4a8c8.yaml \
  --trust_remote_code true
```

## 3. 精度测试结果

| 模型名 | 数据集 | 测试精度（%） | 官方精度（%） |
| --- | --- | ---: | ---: |
| Qwen3.8-Flash-Next-w4a8c8 | GPQA | 91.9 | 91.7 |

精度存在波动，建议多次测试。
