---
license: apache-2.0
tags:
  - msmodelslim
  - w8a8c8
tasks:
  - image-text-to-text
base_model:
  - Qwen/Qwen3.8-27B
base_model_relation: quantized
---

# Qwen3.8-27B-w8a8c8

## 1. 基本信息

| 项目 | 信息 |
| --- | --- |
| 原始模型 | [Qwen/Qwen3.8-27B](https://modelscope.cn/models/Qwen/Qwen3.8-27B) |
| 量化格式 | W8A8C8 |
| msModelSlim 基线 commit（PR !1314 的父提交） | [`90ce1fd7e1bca9f366cc3a61426baa5a3d8da72e`](https://gitcode.com/Ascend/msmodelslim/commit/90ce1fd7e1bca9f366cc3a61426baa5a3d8da72e) |
| CANN 版本 | `9.3.0.P250` |
| 随权重导出的量化配置 | [Qwen3.8-27B_best_practice.yaml](./Qwen3.8-27B_best_practice.yaml) |
| 权重文件 | 8 个 Safetensors 分片，索引见 `quant_model_weights.safetensors.index.json` |

本模型采用 W8A8 动态量化。线性层权重按通道量化，激活值按 token 动态量化。16 个主干全注意力层和 1 个多 token 预测（MTP）层采用 INT8 注意力量化，Q、K 按 token 动态量化，V 按注意力头静态量化。

## 2. 量化脚本

### 2.1 MTP 适配

在上述 msModelSlim 基线上使用 [Ascend/msmodelslim PR !1314](https://gitcode.com/Ascend/msmodelslim/pull/1314) 中的 MTP 层 FA3 量化适配。本仓库的 `fa3_quant` 配置选中主干和 MTP 的全注意力层，排除线性注意力层和视觉模块。

### 2.2 量化命令示例

原始量化命令使用 `quant_27B_w8a8c8_mtp.yaml`。以下示例使用仓库随权重提供的 `Qwen3.8-27B_best_practice.yaml`。准备好原始浮点权重和 `qwen3_cot_vlm_text` 校准数据集后，在仓库根目录执行命令。请按实际环境调整输入和输出路径。

```bash
msmodelslim quant \
    --model_path ./weights/Qwen3.8-27B \
    --save_path ./weights/Qwen3.8-27B-w8a8c8-mtp \
    --device npu \
    --model_type Qwen3.8-27B \
    --config ./Qwen3.8-27B_best_practice.yaml \
    --trust_remote_code True
```

### 2.3 导出检查

在 `quant_model_description.json` 中检查 `mtp.layers.0.self_attn.quant_type`，其值应为 `QK_INT8_DYNAMIC_V_INT8`。本仓库的 QuaRot 旋转矩阵保存在 `optional/quarot.safetensors`。

## 3. 精度测试结果

| 评测集 | W8A8C8 测试精度（%） | 原模型参考精度（%） | 差值（百分点） |
| --- | ---: | ---: | ---: |
| GPQA | 90.15 | 89.20 | +0.95 |
| MMMU-Pro | 75.52 | 76.00 | −0.48 |
| DeepSWE | 42.48 | 42.20 | +0.28 |

差值为量化模型测试精度减去原模型参考精度。[官方模型卡](https://modelscope.cn/models/Qwen/Qwen3.8-27B)中，GPQA 和 DeepSWE 的参考值分别对应 GPQA Diamond 和 DeepSWE 1.1。MMMU-Pro 的参考值取自本次评测记录。

评测结果可能随数据集版本、推理参数和评测工具变化。复测时建议保持这些条件一致。
