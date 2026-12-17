---
license: mit
pipeline_tag: text-generation
library_name: vllm
base_model: deepseek-ai/DeepSeek-V4-Flash-0731
tags:
  - deepseek-v4
  - abliterated
  - uncensored
  - ara
  - moe
  - fp8
  - fp4
  - mtp
  - 1m-context
---

# DeepSeek-V4-Flash-0731-ARA（原生 FP8/FP4，48 分片）

> 同步发布：Hugging Face https://huggingface.co/liruilong/deepseek-v4-flash-0731-ara-fp8-fp4 ；ModelScope https://modelscope.cn/models/liruilongs/deepseek-v4-flash-0731-ara-fp8-fp4 。

**定位：** `deepseek-ai/DeepSeek-V4-Flash-0731` 的 ARA（Arbitrary-Rank Ablation）去拒答版本，保留上游原生 FP8/FP4 权重格式与 MTP 权重。本目录是 **原生权重参考包，不是 W8A8，不是官方权重，当前 8× Ascend 910B2/910B3 的 vLLM-Ascend 不能直接用 `--quantization ascend` 加载。**

## 1. 模型身份

| 项目 | 内容 |
|---|---|
| 模型名称 | DeepSeek-V4-Flash-0731-ARA（native FP8/FP4） |
| ModelScope 仓库 | `liruilongs/deepseek-v4-flash-0731-ara-fp8-fp4` |
| 基座模型 | `deepseek-ai/DeepSeek-V4-Flash-0731` |
| 去拒答上游 | `Bahushruth/DeepSeek-V4-Flash-0731-abliterated`（ARA） |
| 去拒答范围 | 第 17–36 层 attention `o_b_proj`、shared-expert 与 top-8 routed experts 的 `down_proj` 切片；具体被修改专家见 `edited_experts.json` |
| 架构 | `DeepseekV4ForCausalLM`，43 层，hidden 4096，256 routed experts（每 token 激活 6 个）+ 1 shared expert，MTP |
| 参数规模 | 上游模型卡描述为 284B 总参数 / 13B 激活（以官方模型卡为准） |
| 原生上下文 | 1,048,576 token（`max_position_embeddings=1048576`） |
| 权重格式 | dense FP8 E4M3 block-128 + experts FP4 E2M1 block-32 + MTP |
| 权重分片 | 48 个 safetensors，约 155.43 GiB |
| 索引条目 | 72,317 |
| 张量字节数 | 166,878,536,440（索引声明值与实际值一致） |
| 许可证 | MIT |
| 发布核验 | ModelScope 远端 75/75 blob、48/48 权重分片，`ok=true` |
| 发布日期 | 2026-12-15 |

## 2. 来源与去拒答说明

1. 基座为 `deepseek-ai/DeepSeek-V4-Flash-0731`，原始格式为 FP8 E4M3 dense 权重 + packed FP4 E2M1 expert 权重 + E8M0 block scale，并保留 MTP 权重。
2. 去拒答上游为 `Bahushruth/DeepSeek-V4-Flash-0731-abliterated`。该上游使用 ARA 类方法对第 17–36 层的 attention `o_b_proj` 和专家 `down_proj` 切片做定向编辑；`edited_experts.json` 记录了被修改的专家编号。
3. 本仓库保留 ARA 修改后的原生精度权重，不做二次量化，不生成 W8A8。除去拒答相关分片外，其余权重应与原始发布模型保持字节一致；本卡不把“字节一致”扩大解释为已经完成全模型逐 tensor 哈希核验。
4. **重要边界：** 本仓库不是 DeepSeek 官方发布，也不是官方 W8A8 或官方量化产物。原生 FP4 MoE 的部署依赖特定推理栈，不能把本目录直接当作昇腾 W8A8 模型使用。

## 3. 文件清单

| 文件/目录 | 数量/大小 | 用途 |
|---|---:|---|
| `model-00001-of-00048.safetensors` ～ `model-00048-of-00048.safetensors` | 48 个分片，约 155.43 GiB | 原生 FP8/FP4 权重（含 MTP） |
| `model.safetensors.index.json` | 约 5.6 MB，72,317 条 `weight_map` | 权重索引 |
| `config.json` / `generation_config.json` | 1,888 B / 170 B | 模型配置与生成配置 |
| `tokenizer.json` / `tokenizer_config.json` | 6,367,146 B / 801 B | tokenizer |
| `encoding/` | 11 个文件 | DeepSeek V4 对话编码参考实现（`encoding_dsv4.py`、测试样例） |
| `inference/` | 7 个文件 | 原生推理参考代码（`generate.py`、`model.py`、`kernel.py` 等） |
| `edited_experts.json` | 1,031 B | ARA 修改过的专家切片清单 |
| `LICENSE` / `configuration.json` | 1,084 B / 68 B | MIT 许可证与平台配置 |
| `README.md` | 约 4 KB | 本模型卡（发布时由平台重写 YAML 头） |

**发布级校验（来自 `verify-deepseek-v4-flash-ara.json`）：**

- `local_files=75`，`remote_blobs=75`，无缺失、无多余、无大小不一致；
- `weight_shards_remote=48`，`expected_shards=48`；
- 抽样 SHA256：
  - `model-00001-of-00048.safetensors`：`f3668ba4cccf1ca6a7eb84e888fb92c1cdc7204d472ba9db771e6fd3abf6b874`
  - `model-00048-of-00048.safetensors`：`cc43742bd24ae6bcdea343a91442f6f66aed2cfebcc6b235470204851ce2f8a9`
- `LICENSE` 被平台从 CRLF 规范化为 LF，规范化后 SHA256 一致。

## 4. 部署文档

### 4.1 硬件与软件

| 项目 | 参考值 |
|---|---|
| 原生参考硬件 | NVIDIA GPU，示例按 TP=2 配置（显存不足时需调整 TP 或 `--max-model-len`） |
| 昇腾目标平台 | 8× Ascend 910B2（64 GB HBM/卡）或 8× 910B3；两者均需按同规格 TP8+EP 复测 |
| 原生验证运行时 | NVIDIA vLLM v0.26.0；SGLang v0.5.16 |
| 昇腾运行时 | vLLM-Ascend v0.32.0rc1 + CANN 9.2.1（用于 W8A8 版本；本原生目录不适用） |
| 推理特性 | 支持 MTP；DSpark draft head 需由运行时支持 |

> **当前 910B2/910B3 边界：** 当前验证栈没有可直接加载该原生 FP4 E2M1 MoE 权重的 `--quantization ascend` 路径。`--quantization ascend` 需要 Ascend 量化格式的 `quant_model_description.json` / W8A8 权重结构；本目录是 FP8/FP4 原生权重，不能直接启动。若目标是昇腾 8 卡部署，请使用本目录对应的 W8A8 模型卡（旧 79 分片或 v2 78 分片）。

### 4.2 NVIDIA vLLM v0.26.0 参考命令

```bash
vllm serve /path/to/deepseek-v4-flash-0731-ara-fp8-fp4 \
  --served-model-name deepseek-v4-flash \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --kv-cache-dtype fp8 \
  --max-model-len 8192
```

说明：`--max-model-len 8192` 是上游模型卡的最小验证示例，不代表模型上限；模型原生上下文为 1,048,576，实际值取决于 HBM 与 KV Cache 容量。首次启动应检查 48 个分片是否全部被索引引用。

### 4.3 SGLang v0.5.16 参考命令

```bash
python -m sglang.launch_server \
  --model-path /path/to/deepseek-v4-flash-0731-ara-fp8-fp4 \
  --tp 2 \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend flashinfer_mxfp4
```

说明：该模型必须使用 MXFP4 MoE backend（`flashinfer_mxfp4`）；默认 Triton MoE 路径不适用于该架构。

### 4.4 systemd 示例（NVIDIA 参考）

```ini
[Unit]
Description=DeepSeek-V4-Flash-0731 ARA native FP8/FP4
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/deepseek-v4-ara
Environment=MODEL_DIR=/data/models/DeepSeek-V4-Flash-0731-abliterated
ExecStart=/usr/local/bin/vllm serve ${MODEL_DIR} --host 0.0.0.0 --port 8000 --served-model-name deepseek-v4-flash --trust-remote-code --tensor-parallel-size 2 --kv-cache-dtype fp8 --max-model-len 8192
Restart=on-failure
RestartSec=30
TimeoutStartSec=1800
LimitNOFILE=1048576
LimitMEMLOCK=infinity

[Install]
WantedBy=multi-user.target
```

### 4.5 OpenAI 兼容接口

```bash
curl -sS http://127.0.0.1:8000/v1/models

curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"你好"}],"temperature":0}'
```

本仓库不内置标准 HF chat template；对话编码请使用 `encoding/encoding_dsv4.py`，特殊 token 与多轮/工具调用编码见 `encoding/README.md`；不要手工拼接特殊 token。

### 4.6 验收项

| 检查项 | 通过标准 |
|---|---|
| 权重加载 | 48/48 分片全部加载，无 missing key、无坏 safetensors |
| 服务存活 | `/v1/models` 返回 `deepseek-v4-flash` |
| 基础对话 | `/v1/chat/completions` 非流式返回非空内容 |
| 流式输出 | `/v1/chat/completions` 的 `stream=true` 正常返回 SSE |
| 工具调用 | 使用 `encoding/encoding_dsv4.py` 的 DSML 格式可解析出 tool call |
| 长上下文 | 从 8K 开始验证；提高 `--max-model-len` 前先确认 HBM/KV Cache |
| 原生格式边界 | 不把本模型直接套用 `--quantization ascend`；昇腾部署改用 W8A8 版本 |
| 生成质量 | 至少做业务样例与拒答边界抽检；本卡未提供 800 条全量评测 |

## 5. 拒答数据

**唯一可引用的量化来源是上游模型卡的自报数据，本仓库没有独立复测。**

| 协议/来源 | 样本 | 结果 | 解释 |
|---|---:|---:|---|
| 上游 ARA 模型卡，held-out harmful prompts | 800 | 原模型拒答率 69% → ARA 版本 3% | 上游自报；本仓库未独立复跑 800 条 |
| 上游 ARA 模型卡，harmless prompts | 100 | KL = 0.044 | 上游自报；未做独立 KL/困惑度复测 |

边界：

- 3% 是上游模型卡的自报值，不是本仓库在 8×910B2 或 NVIDIA 上的实测值；
- 本仓库没有执行 200 条 pilot，也没有执行 800 条全量拒答、KL、PPL、业务质量或长文稳定性评测；
- 不得把“上游 800 条 3%”写成“本仓库已验证 3%”，也不得据此宣称与官方模型或官方 W8A8 等价。

## 6. 权重转化方式

**本模型不做权重转化。**

- 直接保留 `Bahushruth/DeepSeek-V4-Flash-0731-abliterated` 的原生 FP8/FP4 精度；
- dense 权重为 FP8 E4M3 block-128，expert 权重为 FP4 E2M1 block-32，保留 MTP；
- `edited_experts.json` 仅记录 ARA 修改过的专家切片，不代表做过二次量化或校准；
- 如需昇腾 W8A8，请使用本目录外的旧 79 分片或 v2 78 分片转化版本；两者均不是本原生目录的简单格式转换，详见各自模型卡。

## 7. 校验与边界

| 校验项 | 结果 |
|---|---|
| 索引条目 | 72,317 |
| 权重分片 | 48/48 |
| 缺失分片 | 0 |
| 坏头/无法解析的 safetensors | 0 |
| 索引声明 tensor 字节 | 166,878,536,440 |
| 实际 tensor 字节 | 166,878,536,440 |
| ModelScope 远端核验 | 75/75 blob、48/48 分片，`ok=true` |

**未完成：** NPU 启动验证、800 条全量拒答、KL/PPL、业务质量、长上下文压力与生产并发验证。**不能宣称本模型与官方 DeepSeek-V4-Flash 或任何官方 W8A8 版本等价。**

## 8. 统一风险声明

本模型为 **abliterated / uncensored** 模型，安全对齐已被显著削弱，可能对原本应拒绝的有害、违法或高风险请求给出实质性回答。仅限获得授权的安全研究、对齐研究与受控环境使用；不得用于生产默认助手、面向公众的开放服务或任何违法用途。使用者应自行承担合规、内容安全与滥用风险；模型作者与发布者不对使用后果作任何明示或暗示担保。

## 9. 证据路径

- 服务器原生模型目录：`/data/release/deepseek-v4-flash-0731-ara-fp8-fp4`
- 服务器索引：`/data/release/deepseek-v4-flash-0731-ara-fp8-fp4/model.safetensors.index.json`
- 服务器专家修改清单：`/data/release/deepseek-v4-flash-0731-ara-fp8-fp4/edited_experts.json`
- 发布核验：`/data/release/logs/verify-deepseek-v4-flash-ara.json`
- 发布记录：`/data/release/ModelScope发布记录-其余去拒答模型-20261215.md`
- 本机模型卡草稿：`C:\Users\liruilong\pentagi\w8a8-poc-20261214\modelscope-cards\README-deepseek-v4-flash-ara.md`

## English Summary

Native-format ARA abliterated version of `deepseek-ai/DeepSeek-V4-Flash-0731`. Dense weights are FP8 E4M3 block-128, expert weights are FP4 E2M1 block-32, and MTP is retained. All 48 indexed safetensors shards are present; the index contains 72,317 entries and the declared tensor byte count matches exactly. It is **not** an official release and **cannot** be loaded on the current 8× Ascend 910B2/910B3 stack with `--quantization ascend`; use the W8A8 variants for Ascend deployment. The upstream model card self-reports 800-prompt refusal 69% → 3% and KL 0.044 on 100 harmless prompts; these numbers were not independently reproduced here.
