---
language:
- zh
library_name: transformers
pipeline_tag: text-generation
base_model: Qwen/Qwen3.8-27B
license: apache-2.0
tags:
- rewrite4
- rewrite4-medium
- novel-rewrite
- chinese
- web-novel
- jev
- mtp
- fp8
- safetensors
- modelopt
- text-generation
---

<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif; border: 1px solid #cbd5e1; border-radius: 16px; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.05), 0 4px 6px -2px rgba(0,0,0,0.05); overflow: hidden; background: #ffffff; margin-bottom: 20px;">
  <div style="background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%); padding: 26px 28px; color: white;">
    <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
      <h1 style="margin: 0; font-size: 26px; font-weight: 800; color: white; border: none; letter-spacing: -0.2px;">rewrite4-medium · FP8</h1>
      <span style="background: rgba(255,255,255,0.16); color: #ffffff; font-size: 12px; font-weight: 600; padding: 4px 12px; border-radius: 999px; border: 1px solid rgba(255,255,255,0.28); letter-spacing: 0.3px;">27B Dense · FP8</span>
    </div>
    <p style="margin: 10px 0 0 0; font-size: 14px; color: #ccfbf1; font-weight: 400; line-height: 1.6;">基于 Qwen3.8-27B 的第四代中文去 AI 味改写模型（ModelOpt W8A8 FP8）</p>
  </div>
  <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px; padding: 12px 28px; background: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 13px; color: #334155;">
    <span>推荐优先体验全面更优的 rewrite4-flash 中期检查点；训练与评测见技术报告：</span>
    <div style="display: flex; align-items: center; gap: 18px; flex-wrap: wrap;">
      <a href="https://huggingface.co/collections/beileng/rewrite4-flashbrpo-6b266c8c240dc30859539fbe" style="color: #0f766e; font-weight: 600; text-decoration: none;">rewrite4-flash 中期检查点（推荐）</a>
      <a href="https://huggingface.co/beileng/rewrite4-medium-fp8/blob/main/TECHNICAL_REPORT.md" style="color: #0f766e; font-weight: 600; text-decoration: none;">技术报告 (TECHNICAL_REPORT.md)</a>
    </div>
  </div>
</div>

<div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'PingFang SC', 'Microsoft YaHei', sans-serif; border: 1px solid #cbd5e1; border-left: 4px solid #0f766e; border-radius: 12px; padding: 14px 20px; background: #f8fafc; margin-bottom: 20px; font-size: 13.5px; line-height: 1.7; color: #334155;">
  <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 6px;">
    <strong style="font-size: 14.5px; color: #0f172a;">配套开箱即用改写后端（新手推荐）</strong>
    <a href="https://github.com/bei-leng/rewrite" style="background: #0f766e; color: #ffffff; font-size: 12px; font-weight: 600; padding: 3px 12px; border-radius: 999px; text-decoration: none;">GitHub · bei-leng/rewrite</a>
  </div>
  <p style="margin: 0;">部署好本改写模型后，可直接配合开源配套后端 <a href="https://github.com/bei-leng/rewrite" style="color: #0f766e; font-weight: 600; text-decoration: none;">https://github.com/bei-leng/rewrite</a> 使用：后端已傻瓜式内置 <code>locate</code> 正文定位与 <code>JEVnovel</code> 句级打分全套前处理，无需手动配置，开箱支持<strong>网页端现场改文</strong>、<strong>一键接入 SillyTavern（酒馆）</strong>以及<strong>对外暴露改文 API 端口</strong>等多种用法。<code>rewrite3</code> 及之后的各代模型均通用该后端；注意不同版本模型的系统提示词不同，配置时请务必填入<strong>本模型配套的系统提示词</strong>。</p>
</div>

版本更新提示：本仓库发布的是基于 `Qwen/Qwen3.8-27B` 与 `v15` 数据集训练的 `rewrite4-medium`（27B 稠密改写模型）。目前我们已经发布了新一代基于 `Qwen/Qwen4-35B-A3B` 并经过在线强化学习（GRM + BRPO）对齐的 [rewrite4-flash中期检查点合集](https://huggingface.co/collections/beileng/rewrite4-flashbrpo-6b266c8c240dc30859539fbe)。得益于单 Token 仅激活 3B 的稀疏 MoE 结构（且 20.5B PLE 查找表可直接放进系统内存），新版在端侧部署上比 27B 稠密模型友好得多、门槛更低、推理速度也快很多，同时在去八股质量、人称与说话人一致性、逻辑稳定性及边缘领域表现上也明显更强，在速度、部署难度和质量三个方面都全面领先本版本。建议新用户直接选用新版对应档位：[NVFP4](https://huggingface.co/beileng/rewrite4-flash-in-brpo-nvfp4)、[GGUF Q4_K_M](https://huggingface.co/beileng/rewrite4-flash-in-brpo-q4km) 或 [GGUF Q3_K_M](https://huggingface.co/beileng/rewrite4-flash-in-brpo-q3km)。

`rewrite4-medium` 面向中文小说、网文与角色扮演文本的去 AI 八股改写任务，并非从零创作或续写模型，重点强化了边缘领域表达、前端状态栏与 HTML 标签无损保持以及多语种一致性。本页面仅保留部署与调用所需的必要说明，数据集构建、两次训练的 SVD 分层精准秩、采样参数翻案、MTP 蒸馏与量化细节统一收录于 [技术报告](https://huggingface.co/beileng/rewrite4-medium-fp8/blob/main/TECHNICAL_REPORT.md)。同系列全部精度版本归档于 [rewrite4-medium 合集](https://huggingface.co/collections/beileng/rewrite4-medium-6b12d7539eeb5c5782b1138e)。

rewrite 致力于探索本地模型在写作任务上的实用性边界，模型仅用作研究需求，请不要使用它进行违法违纪的生成。权重遵循 Apache-2.0 协议，具体许可条款以 Qwen 官方规定为准。

## 部署说明

本仓库为 ModelOpt W8A8 per-token FP8 权重（内嵌 BF16 精度 MTP 投机头），总计约 28.3 GiB（30.4 GB），适合 48 GiB 及以上显存的高吞吐服务部署。启动时通过 `--speculative-config` 开启原生 MTP（`k = 2`）即可获得较高并发吞吐，常规部署无需额外挂载外置草稿模型。

| 格式 | 定位 | 体积 | 仓库链接 |
| :--- | :--- | :---: | :--- |
| BF16 | 质量基准 / 二次量化母本 | 50.9 GiB | [rewrite4-medium-bf16](https://huggingface.co/beileng/rewrite4-medium-bf16) |
| FP8 | 高显存服务主力（48G 及以上） | 28.3 GiB | [rewrite4-medium-fp8](https://huggingface.co/beileng/rewrite4-medium-fp8) |
| NVFP4 | Blackwell 显卡 vLLM 专用 | 18.3 GiB | [rewrite4-medium-nvfp4](https://huggingface.co/beileng/rewrite4-medium-nvfp4) |
| GGUF Q8_0 | 32G 及以上显存高精度档 | 27.1 GiB | [rewrite4-medium-q8_0](https://huggingface.co/beileng/rewrite4-medium-q8_0) |
| GGUF IQ4_XS | 16G 显存本地主力推荐 | 13.4 GiB | [rewrite4-medium-iq4xs](https://huggingface.co/beileng/rewrite4-medium-iq4xs) |
| GGUF Q4_K_M | 24G 显存常规 4-bit 档 | 15.8 GiB | [rewrite4-medium-q4km](https://huggingface.co/beileng/rewrite4-medium-q4km) |
| GGUF Q3_K_M | 16G 显存大上下文余量档 | 12.8 GiB | [rewrite4-medium-q3km](https://huggingface.co/beileng/rewrite4-medium-q3km) |
| GGUF IQ3_XS | 12G 显存极限压缩档 | 11.4 GiB | [rewrite4-medium-iq3xs](https://huggingface.co/beileng/rewrite4-medium-iq3xs) |
| DFlash2 Draft | 可选外置草稿头（加速有限） | 3.6 GiB | [rewrite4-medium-dflash2](https://huggingface.co/beileng/rewrite4-medium-dflash2) |

## 推荐采样参数

请务必彻底关闭 `top_p`（设为 `1.0`）、`top_k`（设为 `-1`）以及重复惩罚（`repetition_penalty` 设为 `1.0`，且不要开启 `presence_penalty` 或 `frequency_penalty`），单独使用 `min_p` 进行截断。此前本版本出现的语病与漏字问题，事后控制变量复测证实源于早期 vLLM 在开启 MTP 时不支持 `min_p` 而被迫使用 `top_p / top_k` 核采样及重复惩罚所致；切回以下 `min_p` 配置后语病可大幅消除。日常推荐 `temperature = 0.90, min_p = 0.08`（若希望风格更放开，可在 `temperature = 0.88 ~ 0.92, min_p = 0.05 ~ 0.08` 区间微调）。

```json
{
  "temperature": 0.90,
  "min_p": 0.08,
  "top_p": 1.0,
  "top_k": -1,
  "repetition_penalty": 1.0,
  "max_tokens": 10240
}
```

## 快速开始

`rewrite4` 的 `INSTRUCTION.txt` 相比 `rewrite3` 有明确改动，请务必使用本仓库根目录自带的最新 `INSTRUCTION.txt`，不要沿用旧版提示词或省略提示词。服务端上下文建议设为 `14336` 或 `16384`，单次生成上限设为 `10240`，以免长思维链触顶截断。

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 \
VLLM_DISABLED_KERNELS="FlashInferCuteDslNvFp4LinearKernel,FlashInferCutlassNvFp4LinearKernel" \
vllm serve beileng/rewrite4-medium-fp8 \
  --served-model-name rewrite4-medium \
  --max-model-len 16384 --max-num-seqs 32 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8 \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":2}'
```

## 改写样例

以下为一段校园夜间操场片段，经 `jevnovel3 0.8B` 打分后由 `rewrite4-medium`（FP8）改写的效果对比。说明：该示例录制于早期 `top_p / top_k` 保守参数时期，实际部署请改用上方最新的 `temperature = 0.90, min_p = 0.08` 配方；示例中省去了句末的分数标记以便阅读。

<div style="display: flex; gap: 16px; flex-wrap: wrap; margin: 12px 0 8px 0;">
  <div style="flex: 1 1 360px; background: #fef2f2; border: 1px solid #fecaca; border-radius: 12px; padding: 16px;">
    <p style="margin: 0 0 10px 0; font-size: 12px; font-weight: 700; color: #b91c1c; letter-spacing: 0.3px;">deepseek-flash 原文（全文 1684 字 · JEV 均值 0.2556，≥0.3 占 41.0%）</p>
    <p style="margin: 0; font-size: 12.5px; color: #7f1d1d; line-height: 1.9;">夏末的晚风裹着塑胶跑道微微发烫的气味，操场主灯“啪”地一声灭了，只剩跑道边几盏昏黄路灯还撑着场面。林舟攥着许知意的手腕，脚步没停，一路把她从主席台侧面的台阶拽进看台背后的阴影里。<br><br>“林舟你疯了吧——”许知意压低声音，另一只手还抱着学生会刚收上来的签到表，文件夹边角抵在他胸口，“我九点半才开完会，你十点把我往这儿拉？”<br><br>“谁让你开完会还端着。”他把她按在台阶拐角的暗处，后背抵着粗糙的水泥墙，低头就笑，“微信里叫我‘快走别让人看见’的是谁？”<br><br>许知意瞪他，耳根先红了。她今天穿了条浅色半身裙，上衣是薄薄的短袖针织，被林舟圈在墙角和自己的胸膛之间，连呼吸都显得拥挤。十点多的操场还有零散夜跑的人，塑胶跑道上一圈一圈的脚步声忽远忽近，偶尔有人咳嗽一声，手电筒的白光就从看台缝隙里扫过来。<br><br>林舟低头要亲她，许知意偏头躲开，压着嗓子说：“有人——”<br><br>“哪儿有人。”他一只手撑在她耳侧的台阶上，另一只手已经顺着她裙腰的薄布料边缘蹭了一下，“你看那边，都在跑道外圈。”<br><br>“你手别乱动……”她声音更低了，文件夹抵在他肩头推了一下，却没真用力。林舟就趁这个空档凑上去，嘴唇贴上她唇角，先是轻轻碰了两下，像试探，又像故意磨她。许知意呼吸顿了顿，手里的签到表滑下去一点，被他另一只手稳稳扶住腰侧。<br><br>远处忽然两道手电光晃过来，脚步声顺着看台背后的消防通道往上走，还伴着男生女生说笑的声音。许知意整个人一僵，本能地往林舟怀里缩，脸埋进他颈窝，手指攥紧了他T恤下摆。<br><br>“别动。”林舟也压低了声音，侧过身把她整个挡在阴影里。他心跳快得厉害，隔着胸腔都能感觉到，偏偏嘴上还不老实，贴着她耳尖气声说：“你抱这么紧，人家以为我拐卖学生干部呢。”<br><br>许知意气得在他腰上掐了一把，没敢出声。手电光从他们斜上方扫过去，又慢慢远了，最后只剩跑道上一圈圈橡胶鞋底摩擦地面的闷响。<br><br>“走了。”林舟松开一点劲儿，低头看她，路灯从看台顶棚边缘漏下来一线，正照在她泛红的眼尾和微微张开的嘴唇上。他没再问，直接吻下去。<br><br>这次许知意没躲。她手里文件夹彻底掉了，落在他俩脚边的台阶上，啪的一声轻响，两张签到表散出来。林舟一只手扣着她后脑，另一只手从她腰侧慢慢滑到裙腰边缘，隔着那层薄薄的布料轻轻摩挲。夏末的料子太薄了，他指尖的温度清清楚楚透过来，许知意腰身一颤，仰头喘了口气，又被他追着吻住。<br><br>“你……手别往那儿放。”她含含糊糊地说，声音全闷在两个人唇间。<br><br>“哪儿？”林舟故意装傻，手指停在裙腰边缘不动，只用拇指蹭了蹭那截细软的腰线，“这儿？”<br><br>“林舟你烦死了——”<br><br>她嘴上骂着，膝盖却不由自主地往他腿侧靠了靠，整个人被他卡在台阶拐角，背后是墙，前面是他，左右都封死。跑道那边又传来脚步声，这次更近，有人边跑边喊“你等等我”，还有手电筒不太稳的光柱乱晃。许知意条件反射地把脸埋进他肩窝，林舟也下意识收拢手臂，把她往阴影更深处带了一步。<br><br>两个人就这么贴着不动，直到那阵脚步声拐上跑道另一侧。许知意憋着气抬头，正好撞上林舟低头看她的视线。他眼睛在暗处亮得过分，嘴角还压着笑，她恼得伸手推他：“你笑什么笑。”<br><br>“笑你刚才签完退把表一合，跟副部长说‘辛苦了，早点回宿舍’，转头就被我拽这儿来。”他学她刚才的语气，学得惟妙惟肖。<br><br>许知意被他气笑了，抬手要打，手腕半路被截住，林舟低头又亲了一下她指尖，声音放软：“行了，不闹你，再待五分钟就走。”<br><br>“现在就走。”她说得斩钉截铁，人却没动。<br><br>“行，现在就走。”林舟应得也快，手臂却还圈着她的腰，拇指有一搭没一搭地在那截薄衫下摆蹭。远处路灯底下又晃过来两个夜跑的人影，许知意耳朵动了动，条件反射似的把脸往他胸口一埋，过了两秒才反应过来自己这动作有多不打自招，气得闷声骂他：“都怪你。”<br><br>“嗯，都怪我。”林舟低头亲她发顶，声音里带着明显的笑意，“那再待三分钟？”<br><br>她没说话，手指却慢慢攥紧了他背后的T恤布料。跑道边的昏黄路灯照着空荡荡的看台，台阶拐角的阴影里，两个人贴得严严实实，谁也没真动。远处又一道手电光晃过来，许知意闭了闭眼，把脸埋得更深了一点。</p>
  </div>
  <div style="flex: 1 1 360px; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 12px; padding: 16px;">
    <p style="margin: 0 0 10px 0; font-size: 12px; font-weight: 700; color: #15803d; letter-spacing: 0.3px;">rewrite4-medium 改写（全文 1689 字 · JEV 均值 0.1241，≥0.3 占 12.0%）</p>
    <p style="margin: 0; font-size: 12.5px; color: #14532d; line-height: 1.9;">夏末的夜风裹着操场特有的汗味和潮气，看台的主灯已经熄灭，只剩下跑道边几盏路灯还亮着。林舟拉着许知意的手腕一路小跑，拐过主席台侧面，熟练地钻进看台底下，还不忘回头瞄一眼，确定没人跟着，才松开手。<br><br>“林舟你干嘛啊……”许知意被他拽着往前跑，衬衫领口被风吹得翻起来，她气得抬手去拍他的手背，“我刚开完学生会，现在都十点多了，你拉我来操场干什么？”<br><br>“你刚开完会不是还有十分钟？”<br><br>“谁让你等十分钟的，明明说好一起走。”<br><br>许知意瞪他，脸颊在路灯余光里慢慢红透。她今天穿的是浅色短裙，上衣是薄薄的短袖，此刻被林舟按在台阶拐角的墙边，后背抵着粗糙的水泥墙，前面是他的胸膛。<br><br>林舟低下头，想亲她。许知意往旁边偏了偏脑袋，躲开了，小声说：“有人。”<br><br>“哪里有人，你看，都在跑道上。”林舟笑着，一只手撑在她耳边的墙上。<br><br>“你干嘛……”<br><br>林舟趁她不备，飞快地在她嘴角亲了一下，一下没亲够，又凑上去在她唇上蹭了蹭。<br><br>这丫头嘴硬，刚才嘴上说“有人”，身体倒是一点没往后退。<br><br>许知意被他撩得心跳漏了一拍，干脆不躲了，抬手按住他的肩头，眼睛却忍不住往跑道那边瞟。<br><br>许知意心里暗骂他，又忍不住想，刚才他一路拉着她跑，手心里全是汗，也不知道是不是紧张。<br><br>远处两道手电筒的光晃了过来，脚步声由远及近，还有男生女生笑闹的声音。许知意一下子紧张起来，往他怀里缩了缩，下意识攥住他的衣角。<br><br>“别动。”林舟也慌了，赶紧把她往更暗的地方带了带，侧身用后背挡在两人之间。<br><br>他心跳得厉害，连自己的声音都有点发颤，但还是忍不住小声说：“你这样躲，别人还以为我欺负你呢。”<br><br>许知意气呼呼地掐了他腰上一把，没敢出声，心里却在骂他，偏偏这时候心跳又漏了一拍，不知道是气的还是别的什么。<br><br>手电筒的光从看台上方扫过，脚步声渐渐远去，只留下跑道上一阵一阵的脚步声。<br><br>许知意这才松开手，胸口起伏着，瞪他一眼，又忍不住低下头去，耳朵尖红得发烫。<br><br>“走了。”<br><br>林舟看她一眼，见她还僵着，干脆又吻了上去。<br><br>这次许知意没有躲，手还按在他肩上，却没有推他。<br><br>林舟一只手扣着她的后脑，把她往自己这边按了按，另一只手从她腰侧慢慢摸到她裙子的边上，隔着那薄薄的布料轻轻摩挲。<br><br>夏末的布料实在太薄了，他指尖的温度清清楚楚地透过来，许知意腰身一颤，仰头喘了口气，被他追着又吻住。<br><br>“你……”<br><br>“哪里？”<br><br>林舟故意问，手指停在裙子边上，拇指在那截细软的腰线上蹭了蹭，“这里？”<br><br>“你讨厌……”<br><br>许知意骂着，脸却往他胸口埋得更深了，声音闷闷的，听不出是生气还是别的什么。<br><br>她骂他，膝盖却往他腿边靠了靠，整个人被他夹在台阶拐角，背靠着墙，前面是他。<br><br>远处又有人跑过，脚步声比刚才更近，有人边跑边喊“你等等我”，手电筒的光晃晃悠悠地乱扫。<br><br>许知意条件反射地往他怀里一缩，林舟也下意识搂紧她，把她往暗处带了一步。<br><br>看台底下安静得只剩下两个人压着的心跳，水泥墙上的凉意透过薄薄的短袖，一点一点渗进她的后背，她却一点也不想挪开。<br><br>两个人就这样紧贴着，一动不动，直到那阵脚步声拐过看台另一侧，渐渐远了。<br><br>许知意憋着气抬头，正好对上林舟低头看她的目光。他眼睛亮亮的，嘴角还压着笑，一副等着她开口的样子，看得她心里发虚。她恼了，伸手推他：“你笑什么。”<br><br>“笑你刚才还在装正经呢。”<br><br>许知意被他气得笑出声，抬手要打他，手腕却半路被他截住。林舟低头又亲了一下她指尖，说：“行了，不闹你了，再待五分钟就走。”<br><br>“现在就走。”<br><br>她嘴上说得干脆，身子却纹丝不动，手指还勾着他的衣角不放。<br><br>“好，现在就走。”<br><br>林舟应得也快，手臂却还圈着她的腰，拇指在那截薄薄的衣料上蹭着。<br><br>远处路灯底下又晃过来两个跑过的人影，许知意耳朵动了动，条件反射地往他怀里一缩，过了两秒才反应过来自己这动作有多不打自招，气得闷声骂他：“都怪你……”<br><br>林舟低头亲了亲她的发顶，心想，其实她哪里是躲，分明是想让他多抱一会儿。他忍不住低笑出声，声音里带着压不住的笑意：“嗯，都怪我。那再待三分钟？”<br><br>许知意没吭声，心里却想，三分钟？你骗谁呢。</p>
  </div>
</div>

## 提示词与拼接方法

本模型采用单条 `user` 消息进行推理，不使用 `system` 角色。调用时读取本仓库根目录的 `INSTRUCTION.txt`，将其全文与带句级打分标记的待改原文直接做字符串拼接即可。`INSTRUCTION.txt` 末尾已经自带 `原文：

`，中间不需要再加额外分隔符。

输入正文需要在每个句子或切分单元末尾附上 `jevnovel3 0.8B`（[beileng/jev-novel-3-0.8b-fp8](https://huggingface.co/beileng/jev-novel-3-0.8b-fp8)）给出的 AI 味概率标记，取值范围为 `【0.000】` 到 `【1.000】`；若未部署打分器，在句尾统一填写 `【NA】` 同样可以运行。建议单次送入 800 至 3000 字正文，过长章节按场景分段处理。

```text
雨下大了，敲在窗玻璃上噼啪作响。【0.042】
他的眼神中闪过一丝不易察觉的复杂情绪，仿佛压抑着某种深沉的悸动。【0.785】
“进来吧，别淋湿了。”【0.018】
```

以下为通过 OpenAI 兼容接口调用的完整示例。模型先在 `<think>...</think>` 中整理待改段落，随后在 `</think>` 之后输出最终改写正文，按 `</think>` 切分即可取出成稿。

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
instruction = Path("INSTRUCTION.txt").read_text(encoding="utf-8")
marked_text = (
    "雨下大了，敲在窗玻璃上噼啪作响。【0.042】\n"
    "他的眼神中闪过一丝不易察觉的复杂情绪，仿佛压抑着某种深沉的悸动。【0.785】\n"
    "“进来吧，别淋湿了。”【0.018】"
)

resp = client.chat.completions.create(
    model="rewrite4-medium",
    messages=[{"role": "user", "content": instruction + marked_text}],
    temperature=0.90,
    top_p=1.0,
    extra_body={
        "min_p": 0.08,
        "top_k": -1,
        "repetition_penalty": 1.0,
    },
    max_tokens=10240,
)

raw = resp.choices[0].message.content
_, rewritten_body = raw.split("</think>", 1) if "</think>" in raw else ("", raw)
print(rewritten_body.strip())
```
