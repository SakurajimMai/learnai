---
layout: default
title: LoRA 训练实录
description: 2026 年 12 月 7 日在 Colab G4 上完成的三次 LoRA 训练实录：MOSS-Image 写实向角色 LoRA 与两个 Anima 动漫角色 LoRA，含原理、参数、验证结论与踩坑记录。
article: true
author: Brooks
redirect_from:
  - /zh-Hans/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: AI 生图
---

# LoRA 训练实录

<div class="abstract-box">
  <p><strong>摘要：</strong>本文记录了 2026 年 12 月 7 日在 Google Colab G4 上完成的三次 LoRA 训练：一次基于 MOSS-Image 底座训练写实向角色 LoRA，另两次在 Anima 底座上并发训练动漫角色 LoRA。三次训练统一采用 rank 32、数据集规模 196–238 张、总步数 1,960–2,380 步、单次墙钟耗时约 24.4–33.0 分钟，产物文件体积约 102–155 MB。验证结果表明：最佳检查点（checkpoint）所处轮次主要由学习率决定——在 1e-4 下，采样区间内最早的 epoch-1（第 2 轮末）表现最佳，其后人体结构随训练推进持续退化；而在 2e-5 下，最终的 epoch-4（第 5 轮末）最佳。同时，角色 LoRA 在强度 1.0 下会系统性改写提示词所指定的服装与环境。上述结果说明，在小数据集角色定制任务中，LoRA 能够以底座百分之一量级的存储代价实现可逆且易于分发的适配能力。</p>
  <p><strong>关键词：</strong>LoRA；扩散模型；MOSS-Image；Anima；微调</p>
</div>

## 1. LoRA 原理、作用与适用定位

### 1.1 基本原理：冻结原权重，学习低秩增量

LoRA（Low-Rank Adaptation，低秩适配）由 Hu 等人于 2021 年提出 <sup><a href="#ref-1">[1]</a></sup>。全量微调大参数模型需要更新全部权重，不仅训练开销大，产物体积也与完整底座相当。LoRA 基于如下观察：**适配下游任务所需的权重增量 <span>&#92;(&#92;Delta W&#92;)</span> 本身具有低秩结构**，因此可用两个小矩阵的乘积近似：

- 原权重 <span>&#92;(W&#92;)</span> 保持**冻结**，训练中不更新
- 在 <span>&#92;(W&#92;)</span> 旁并联低秩支路 <span>&#92;(&#92;Delta W = BA&#92;)</span>：矩阵 <span>&#92;(A&#92;)</span> 先将输入特征降至维度 <span>&#92;(r&#92;)</span>（即 rank），矩阵 <span>&#92;(B&#92;)</span> 再将其投影回原维度，其中 <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>（本文三次训练统一取 <span>&#92;(r = 32&#92;)</span>）
- 训练过程仅更新 <span>&#92;(A&#92;)</span> 与 <span>&#92;(B&#92;)</span>；有效权重为 <span>&#92;(W + (&#92;alpha / r)&#92;,&#92;Delta W&#92;)</span>，其中 <span>&#92;(&#92;alpha&#92;)</span> 为缩放系数
- 推理装载有两种方式：将增量**合并**回 <span>&#92;(W&#92;)</span>（不引入额外推理延迟），或作为独立补丁文件**旁挂**，通过 strength 实时调节强度并随时卸载——图像生成工作流普遍采用后者

低秩分解可写为式 (1)（其中 <span>&#92;(d&#92;)</span>、<span>&#92;(k&#92;)</span> 为原权重矩阵维度，<span>&#92;(r&#92;)</span> 为 LoRA 的秩）：

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

带 LoRA 支路的单层前向传播如式 (2) 所示——<span>&#92;(x&#92;)</span> 为该层输入，<span>&#92;(h&#92;)</span> 为输出，系数 <span>&#92;(&#92;alpha / r&#92;)</span> 正是推理阶段调节 strength 的数学来源：

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

由式 (1) 中的矩阵维度可知，全量微调更新的参数量与 LoRA 训练的参数量分别为式 (3) 左右两边：

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

取一个示例算术以建立量级直观：若令 <span>&#92;(d = k = 1024&#92;)</span>、<span>&#92;(r = 32&#92;)</span>，由式 (3) 可得 LoRA 参数量约为全量的 6.25%。需要说明，该数值仅为**示例算术**，不代表本文所测模型的实际张量维度；实际模型与补丁的体量差异以交付文件实测体积为准（图 1）。

推理时若将增量合并回原权重，等效权重 <span>&#92;(W'&#92;)</span> 如式 (4) 所示，其张量形状与原权重一致且无额外前向延迟；若采用旁挂模式，则可保留实时缩放与热卸载的灵活性，本文的出图工作流均使用旁挂模式：

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

简而言之，底座模型相当于画师本人，LoRA 则是递交给他的一份参考设定集——不替换画师主体，只增量补充特定设定。

### 1.2 应用类别与推理强度控制

LoRA 学到的特征分布取决于训练数据集的构成。本文涉及的实例涵盖图像生成中两类最典型的用途：

- **角色 LoRA**：使用同一角色的系列图片训练，将人物外貌特征压缩进低秩权重。本文自训的三个模型均属此类：`leeai_renqi`（MOSS，写实向）、`su_qinghan`（苏清寒）与 `mu_ningxue`（穆宁雪）。推理时在提示词中加入训练标注统一的**触发词**（例如 `su_qinghan`），即可激活对应角色特征
- **画风 LoRA**：将训练集替换为具有同一视觉质感的作品，模型学习的是渲染风格本身。本文引入的外部对照为 bantan 的 taffy 画风 LoRA：将其旁挂到 Anima 底座上时，人物主体、服装与构图保持稳定，仅画面质感切换为油亮厚涂风格（见第 6.3 节图 7(d)）

**strength（强度）** 是推理阶段控制 <span>&#92;(&#92;Delta W&#92;)</span> 贡献比例的核心超参数。强度过低时角色或画风难以显现，过高则会压制提示词中的其他约束。本文实测表明：`mu_ningxue` LoRA 在强度 1.0 下会将日常针织毛衣改写为滑肩低胸款式（图 7(f)），在同构图对照实验中甚至将裙装简化为布带（第 7.1 节）。bantan 画风 LoRA 的推荐强度区间为 0.95–1.0，本文对比实验取 0.95。

### 1.3 与全量微调的对比

全量微调与 LoRA 的工程特性对比见表 1。

<p class="table-caption">表 1 全量微调与 LoRA 的工程对比</p>

| 对比维度 | 全量微调 | LoRA |
|---|---|---|
| 可训练参数 | 底座全部权重（数十亿级） | 仅 <span>&#92;(A&#92;)</span>、<span>&#92;(B&#92;)</span> 两组低秩矩阵 |
| 产物大小（本文实测） | 等同整个底座：Anima 4.18 GB、MOSS 27.23 GB | Anima 版约 102 MB（约 98 MiB）、MOSS 版约 155 MB（见表 5） |
| 训练数据规模 | 通常需要更大规模数据 | 本文 196–238 张即可得到可用的角色 LoRA |
| 对底座的影响 | 存在灾难性遗忘风险：习得新特征时可能破坏旧能力 | 原权重完全冻结，卸载 LoRA 即恢复原始输出 |
| 分发与组合性 | 每个衍生模型均需独立存储完整权重 | 体积轻便易分发（如 Civitai 生态），且支持多 LoRA 叠加 |

如表 1 所示，LoRA 的核心优势并非“拟合上限更高”，而是**低成本、可逆且易于分发**——这也是其成为图像生成社区主流微调方案的原因。

两者在存储体积上的量级差距如图 1 所示：LoRA 产物与底座模型之间相差约两到三个数量级。

<figure>
  <img src="../assets/fig-size-zh-Hans.svg" alt="LoRA 成品体积与底座体积对比柱状图（对数刻度）">
  <figcaption>图 1 LoRA 成品体积与底座体积的对比（本文实测）。纵轴采用对数刻度（两组数值相差约 41–175 倍，线性刻度下 LoRA 柱体几乎不可见），柱顶标注十进制实测值：MOSS-Image 底座约为其 LoRA 的 ×175（27.23 GB ÷ 155 MB），Anima 底座约为 ×41（4.18 GB ÷ 102 MB）。</figcaption>
</figure>

## 2. 通用训练流程

在图像扩散模型上训练角色或画风 LoRA 的标准流程可分为七步：

1. **准备数据集**：收集目标角色或风格图片（数十至数百张），画面质量与主体一致性优先于数量
2. **编写标注（caption）**：为每张图片配置文本描述并统一嵌入触发词；既可采用统一模板标注，也可逐图细化描述（逐图细标对姿势、服装解耦更准确）
3. **选择训练底座**：应在**原始 Base 模型**上训练，避免基于蒸馏版或 SFT 微调版（如 Turbo、Aesthetic）继续训练；常规设定下冻结文本编码器，仅训练 DiT 主干
4. **设定关键超参数**：重点配置 rank、学习率（lr）、训练轮次（epoch）与数据集重复次数（repeat）
5. **执行训练**：按每个 epoch 保存一次检查点（checkpoint）
6. **控制变量选优**：使用**完全相同的提示词与随机种子（seed）**，横向生成无 LoRA 基线、各 epoch 检查点与不同推理强度的对照图并择优——末轮并非必然最优，高学习率下过拟合现象常见
7. **格式校验与交付**：确认输出权重键名兼容目标推理端并导出标准 `.safetensors` 文件

## 3. 实验底座对比：MOSS-Image 与 Anima

本文三次训练分别基于 **MOSS-Image** 与 **Anima** 两个架构、定位与生态许可截然不同的底座模型，主要规格见表 2。

<p class="table-caption">表 2 MOSS-Image 与 Anima 底座对比</p>

| 维度 | MOSS-Image | Anima |
|---|---|---|
| 发布方 | OpenMOSS 团队 <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs 与 Comfy Org 联合推出 <sup><a href="#ref-2">[2]</a></sup> |
| 模型架构 | 约 5B 单流 DiT + Qwen3.5-9B 文本编码器 + FLUX.2 小型 VAE | 2B（衍生自 NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup>）+ Qwen3-0.6B 编码器 + Qwen Image VAE |
| 适用定位 | 通用文生图：支持自然语言长文本渲染，支持 JSON 结构化版面布局 | 动漫与插画专用：主要支持 Danbooru 风格标签体系，并兼容自然语言 |
| 底座体积 | Base 版 27.23 GB | Base 版 4.18 GB（单文件，ComfyUI 原生支持） |
| 开源许可 | 权重与代码均采用 Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone 非商用许可：模型权重限非商业用途，**生成图像可商用** <sup><a href="#ref-2">[2]</a></sup> |
| 版本分工 | Base 用于 LoRA 训练，SFT 用于推理出图 | Base 用于 LoRA 训练，Aesthetic / Turbo 用于推理出图 |

在实际训练与部署过程中，两个底座在以下四点表现出显著差异（本文实测与官方文档核对）：

- **学习率敏感度差异显著**：MOSS 训练采用 1e-4，而 Anima 官方示例建议 rank 32 从 2e-5 起步 <sup><a href="#ref-2">[2]</a></sup>。两者的过拟合行为也呈反向走势——MOSS 在 1e-4 下随轮次推进过拟合崩坏（采样区间内 `epoch-1` 最佳），Anima 在 2e-5 下末轮（`epoch-4`）质量最佳
- **共同训练策略**：两者均需在 **Base** 权重上冻结文本编码器、仅训练 DiT；DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> 均提供官方训练脚本
- **权重键名兼容性差异**：MOSS 训练出的 LoRA 产物可直接用于推理；经 DiffSynth 训练的 Anima LoRA 输出为 PEFT 键名格式，ComfyUI 无法直接识别，需转换为 kohya 格式（见第 6.1 节）
- **Anima 的 LLM adapter 约束**：官方明确提醒勿单独训练其 LLM adapter（在 diffusion-pipe 中对应 `llm_adapter_lr=0`）<sup><a href="#ref-2">[2]</a></sup>，因其对成图分布影响剧烈，极易破坏底座先验

在推理端，Anima 两个出图分支的实测耗时差异同样显著（图 2）：在 832×1216 分辨率下，经 10 步蒸馏的 Turbo 版本较 30 步的 Aesthetic 版本快约 2.6 倍。

<figure>
  <img src="../assets/fig-speed-zh-Hans.svg" alt="Anima Turbo 与 Aesthetic 两个出图版本的实测生成耗时水平柱状图">
  <figcaption>图 2 Anima 两个出图版本的实测生成耗时（832×1216，Colab G4，ComfyUI 服务端执行时间）：Turbo v1.2（10 步）为 1.79 秒，Aesthetic v1.1（30 步）为 4.64 秒。</figcaption>
</figure>

## 4. MOSS-Image 写实角色 LoRA 训练实录

本节完整记录 MOSS-Image 底座上 `leeai_renqi` LoRA 的实验环境（见表 3）、训练超参数（见表 4）与最终交付产物（见表 5）。

### 4.1 实验环境与工具链

<p class="table-caption">表 3 MOSS-Image LoRA 训练环境</p>

| 项目 | 配置详情 |
|---|---|
| 云 GPU 实例 | Google Colab G4 会话（按量计费 12.35 units/小时） |
| GPU 型号与显存 | NVIDIA RTX PRO 6000 Blackwell，96 GB VRAM |
| CPU / 内存 / 磁盘 | AMD EPYC 9B45 48 核 / 约 177 GB RAM / 253 GB 磁盘 |
| 训练框架 | DiffSynth-Studio（安装于独立 Python venv） |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base（27.23 GB） |
| 调度方式 | 本地 `colab` CLI 远程执行 |

### 4.2 数据集与标注

- **数据来源**：画集 [LeeAi]《人妻实化 #1》，共 **214 张**竖向构图图像（压缩包体量约 79 MB）
- **统一标注文本**：每张训练图均使用同一描述：
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- **触发词**：`leeai_renqi`
- **训练分辨率**：启用动态分辨率分桶，单图像素上限约 100 万像素

### 4.3 训练超参数与产物

<p class="table-caption">表 4 MOSS-Image LoRA 训练参数与实测结果</p>

| 参数 | 配置或实测值 |
|---|---|
| LoRA rank | 32 |
| 学习率 | 1e-4 |
| 可训练模块 | 仅 DiT 主干，文本编码器冻结 |
| 数据集 repeat | 2 |
| 训练轮次（Epochs） | 5 |
| 总优化步数 | 214 × 2 × 5 = **2,140 步** |
| 平均吞吐 | 约 1.08 it/s |
| 实际墙钟耗时 | 约 **33.0 分钟**（含 16 张小样本冒烟测试约 1 分钟） |
| 产出检查点 | `epoch-0` 至 `epoch-4` 共 5 个文件，单文件约 155.4 MB |

### 4.4 验证与检查点选优

使用相同提示词与固定随机种子，对 `epoch-1`、`epoch-2`、`epoch-3`（强度 1.0）及 `epoch-4`（强度 0.7）进行了横向对比：

- **随轮次推进，人体结构畸变持续加重**：`epoch-2` 已出现可察觉的比例失真，`epoch-3` 结构破损最为严重
- **降强度无法消除已固化的结构缺陷**：将 `epoch-4` 的推理强度下调至 0.7 后，肢体与解剖结构仍未恢复，表明畸变已被写入低秩权重而非单纯强度过高所致
- **选优结论**：在采样评估的检查点中，**`epoch-1`（第 2 轮末）最为干净、人体结构最合理**，最终选定为交付版本

### 4.5 局限性与 v2 改进方案

- **根本原因**：训练数据源本身为 AI 生成图，其中已包含较多夸张或失真的人体比例，导致 LoRA 在拟合画风的同时吸收了错误的人体先验——数据质量上限直接约束了模型上限
- **残余缺陷**：即便选用 `epoch-1`，在全身构图提示词下仍偶发不合理的人体解剖细节
- **v2 迭代方案（按预期收益排序）**：
  1. 按人体解剖合理性**清洗数据集**，剔除严重畸变样本
  2. 将统一模板标注替换为**逐图精细标注**（显式区分姿势、服装与背景，抑制特征耦合）
  3. 采用**更温和的训练调度**（减少总步数或降低学习率）

### 4.6 交付产物

<p class="table-caption">表 5 交付产物规格（leeai_renqi LoRA）</p>

| 项目 | 内容 |
|---|---|
| 交付文件名 | `leeai_renqi_moss_lora.safetensors`（对应 `epoch-1`） |
| 文件大小 | 155,380,424 字节（约 155 MB） |
| SHA-256 校验码 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 触发词 | `leeai_renqi` |
| 推荐推理参数 | 强度 1.0、50 步、CFG 3.0（MOSS 官方推荐设置） |
| 发布目标 | civitai.red（底座分类选择 **MOSS Image**；Trained words 仅填写 `leeai_renqi`） |

## 5. 复现注意事项与问题排查

1. **DiffSynth 加载本地 MOSS 多分片权重**：`--model_paths` 必须传入**嵌套列表**——transformer 的 3 个分片为一个列表、text encoder 的 4 个分片为一个列表、VAE 为单文件路径；直接传入目录路径或扁平文件列表会导致模型类型识别失败
2. **transformers 5.26 接口兼容修复**：需将 `moss_image_text_encoder.py` 中的 `compute_default_rope_parameters(self.config, None)` 修改为 `compute_default_rope_parameters(self.config)`，否则会因多余位置参数报错
3. **Colab venv 缺少 pip**：可直接调用环境预装的 `uv`，执行 `uv pip install --python <venv>/bin/python -e .` 完成依赖安装
4. **Colab GPU 空闲回收机制**：申请到高算力会话后若长时间空闲，会话会被系统回收且仍可能按时长计费，获取实例后应立即启动训练脚本

## 6. Anima 双角色 LoRA 训练与六方生成对比

### 6.1 并发训练配置与选优

在同日后续实验中，将训练底座切换为 **Anima-Base v1.0**（采用 DiffSynth 官方 Anima 训练示例，推理端使用 ComfyUI），在同一台 Colab G4 实例上**并发执行两个角色 LoRA 训练**（实测双进程峰值显存共占用 38 / 96 GB），训练概要见表 6。

<p class="table-caption">表 6 两个 Anima 角色 LoRA 的并发训练概要</p>

| LoRA 名称 | 数据集与处理 | 训练配置 | 步数 / 墙钟耗时 | 选优结论 |
|---|---|---|---|---|
| `su_qinghan`（苏清寒） | [XXAO]《清冷师尊 - 苏清寒》196 张（剔除带标题文字的封面） | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1,960 步 / 约 24.4 分钟（1,463 秒） | **epoch-4 最优** |
| `mu_ningxue`（穆宁雪） | [半糖小菲猪]《契约兽穆宁雪》238 张全量 | 同上 | 2,380 步 / 约 27.0 分钟（约 1,620 秒） | **epoch-4 最优** |

与 MOSS 训练的走势相反：将学习率降至 2e-5 后，两项 Anima 训练在对比 `epoch-0` 与 `epoch-4` 时均为**最终检查点 `epoch-4` 表现最好，未观察到过拟合崩坏**。这表明“末轮是否最优”高度依赖学习率设定。此外需要注意一个格式兼容性问题：DiffSynth 默认导出 **PEFT 键名格式**，在 ComfyUI 中加载无效，必须先行转换为 **kohya 格式**。

将三次训练的数据量、总步数与耗时并列对比，可以直观观察整体训练规模（图 3）：三次任务的数据量、优化步数与耗时均处于同一量级，底座架构与学习率是区分收敛表现的关键变量。

<figure>
  <img src="../assets/fig-training-zh-Hans.svg" alt="三次 LoRA 训练的数据量、总步数与耗时分组柱状图">
  <figcaption>图 3 三次 LoRA 训练的数据量、总步数与墙钟耗时对比（本文实测）。三次任务均采用 rank 32、repeat 2、5 epochs；学习率方面 MOSS/leeai 为 1e-4，两次 Anima 训练为 2e-5。耗时为实际墙钟时间（MOSS 含约 1 分钟冒烟测试，两次 Anima 为同卡并发运行）。</figcaption>
</figure>

图 4 综合展示了第 4.4 节与本节的检查点选优结论——需要强调，该图并非客观指标测量曲线，而是基于相同提示词与种子目检得到的定性趋势示意。

<figure>
  <img src="../assets/fig-epoch-zh-Hans.svg" alt="最佳 checkpoint 位置随学习率变化的定性趋势图">
  <figcaption>图 4 最佳 checkpoint 位置随学习率变化的定性趋势（定性评估，无测量刻度）。纵轴表示相同提示词与固定 seed 下目检得到的相对结构质量：MOSS（lr 1e-4）在采样区间内的 epoch-1 最佳，随后持续退化（epoch-4 以强度 0.7 评估，以空心圆标注，仍未恢复）；Anima（lr 2e-5）对 epoch-0 与 epoch-4 进行了评估（虚线连接未采样区间），末轮 epoch-4 最佳。</figcaption>
</figure>

图 5 与图 6 补充记录了三次训练的吞吐率与 Anima 数据集的原始分辨率构成。对于图 5 的吞吐数据，由于 `su_qinghan` 与 `mu_ningxue` 在同一张 GPU 上并发训练、共享计算资源，实测 `it/s` 仅可用于建立量级感，不能作为不同模型训练效率的严格横比依据。

<figure>
  <img src="../assets/fig-throughput-zh-Hans.svg" alt="三次训练实测吞吐对比柱状图">
  <figcaption>图 5 三次训练的实测平均吞吐（it/s，本文实测）。MOSS/leeai 约 1.08 it/s（2,140 步 ÷ 约 33.0 分钟）；苏清寒约 1.34 it/s（1,960 步 ÷ 1,463 秒）；穆宁雪约 1.47 it/s（2,380 步 ÷ 约 1,620 秒）。两组 Anima 任务并发共享单卡 GPU，算力相互制约。</figcaption>
</figure>

在数据集分辨率分布方面（图 6），苏清寒数据集以 1328×1944 高分辨率竖图为主，穆宁雪数据集则以 832×1216 为主，两者的原始画幅比例与像素分布存在明显差异。

<figure>
  <img src="../assets/fig-resolution-zh-Hans.svg" alt="两个 Anima 角色数据集的原始分辨率分布统计图">
  <figcaption>图 6 两个 Anima 角色训练数据集的原始分辨率分布（本文统计）。苏清寒 n=196（剔除封面后），穆宁雪 n=238；横轴为原始图片像素尺寸，纵轴为对应图片张数。</figcaption>
</figure>

### 6.2 对比实验设置

为对比不同底座与 LoRA 的实际风格与侵入性，设计了统一的“学姐”测试场景：**图书馆背景、奶油色针织毛衣、格纹长裙、怀抱一摞书**，随机种子统一固定为 `seed = 0`。推理参数遵循各自底座常用设置：MOSS 使用自然语言提示词（50 步 / CFG 3.0），Anima 使用 Danbooru 标签式提示词（30 步 / CFG 4.0 / `er_sde` 采样器）。在加载角色 LoRA 的组别中，将人物主体替换为对应角色触发词，同时保持服装与环境描述不变。

### 6.3 六方生成结果

六组配置在统一场景下的生成结果如图 7 所示（点击任意子图可查看原分辨率图片）。

<figure class="fig-compare">
  <div class="fig-grid cols-3">
    <div class="fig-panel">
      <a href="../assets/senpai-moss-lora.jpg"><img src="../assets/senpai-moss-lora.jpg" alt="图 7(a) MOSS-Image 挂载 leeai_renqi LoRA 生成的图书馆人物"></a>
      <span class="fig-subcap">(a) MOSS + leeai_renqi (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-moss-base.jpg"><img src="../assets/senpai-moss-base.jpg" alt="图 7(b) 无 LoRA 的 MOSS-Image 底座生成的图书馆人物"></a>
      <span class="fig-subcap">(b) MOSS 无 LoRA</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-anima-base.jpg"><img src="../assets/senpai-anima-base.jpg" alt="图 7(c) 无 LoRA 的 Anima 底座生成的图书馆人物"></a>
      <span class="fig-subcap">(c) Anima 无 LoRA</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-bantan.jpg"><img src="../assets/senpai-bantan.jpg" alt="图 7(d) Anima 挂载 bantan 画风 LoRA（0.95）生成的图书馆人物"></a>
      <span class="fig-subcap">(d) Anima + bantan (0.95)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-su.jpg"><img src="../assets/senpai-su.jpg" alt="图 7(e) Anima 挂载苏清寒 LoRA（1.0）生成的图书馆人物"></a>
      <span class="fig-subcap">(e) Anima + su_qinghan (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-mu.jpg"><img src="../assets/senpai-mu.jpg" alt="图 7(f) Anima 挂载穆宁雪 LoRA（1.0）生成的图书馆人物"></a>
      <span class="fig-subcap">(f) Anima + mu_ningxue (1.0)</span>
    </div>
  </div>
  <figcaption>图 7 同一“学姐”主题场景下的六方定性对比（<code>seed = 0</code>）。MOSS 组使用自然语言提示词（50 步，CFG 3.0），Anima 组使用标签提示词（30 步，CFG 4.0，<code>er_sde</code>）。</figcaption>
</figure>

### 6.4 对比分析

结合图 7 的六个输出，可得出四项定性观察：

- **写实质感由 `leeai_renqi` 补丁引入**（图 7(a) vs 图 7(b)）：无 LoRA 时，MOSS 底座呈扁平干净的动画平涂风格；挂载 `leeai_renqi` 后，光影与肌肤质感显著转向厚重写实，说明写实化迁移源自 LoRA 数据集本身
- **动漫底座起始基线不同**（图 7(b) vs 图 7(c)）：在同样不加载 LoRA 时，Anima 底座在人物立体感与厚涂完成度上更成熟，在插画类题材上起点更高
- **纯画风 LoRA 的质感迁移**（图 7(d) vs 图 7(c)）：挂载 `bantan` 画风 LoRA（0.95）后，人物构图与服装语义保持稳定，而光影对比、表面高光与暗调雾气发生整体迁移，画风位移幅度在六组中最大
- **角色 LoRA 对提示词的侵入性差异**（图 7(e) vs 图 7(f)）：同为 1.0 强度下，`su_qinghan` 在替换人物外貌的同时较好保留了针织毛衣与场景设定；`mu_ningxue` 则表现出更强的风格侵入性，将提示词中的日常毛衣改写为滑肩低胸款式。训练数据集本身视觉风格越集中、越强势，高强度下对非角色类提示词的覆盖效应越明显

综合以上观察：若追求干净日常的插画风格，可直接选用 Anima 裸底座或 `su_qinghan`；若需强化特定厚涂光影质感，宜选用画风补丁 `bantan`；若追求最强角色辨识度，则需警惕如 `mu_ningxue` 在高强度下的服装偏移；而在写实方向上，`leeai_renqi` 是本组唯一向照片级质感收敛的方案。

## 7. 同构图受控对照实验（苏清寒 vs 穆宁雪）

第 6 节横跨了两种底座与两套提示词体系；为剥离底座与构图差异，本节在**同一底座（Anima-Base）与相同构图提示词**下对两个自训角色 LoRA 进行受控对照。两组构图均基于外部参考图进行合规化改编（保留机位与场景结构，要求着装完整）。其中组 B 严格保持同一随机种子（`seed = 21`）；组 A 初始同在 `seed = 8` 下测试（两版均出现服装退化现象），经调整后以 `mu_ningxue`（`seed = 8`）与强化服装提示词并切换种子的 `su_qinghan`（`seed = 18`）构成成对比较。

### 7.1 组 A：红榻正面端坐

红榻正面端坐场景的对照结果如图 8 所示。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-chaise-mu.jpg"><img src="../assets/ref-chaise-mu.jpg" alt="图 8(a) 穆宁雪 LoRA 在红榻正面端坐构图下的生成结果（seed 8）"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 8)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-chaise-su.jpg"><img src="../assets/ref-chaise-su.jpg" alt="图 8(b) 苏清寒 LoRA 在红榻正面端坐构图下的生成结果（seed 18）"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 18)</span>
    </div>
  </div>
  <figcaption>图 8 组 A（红榻正面端坐、红幕布背景）对照结果。两图基于同一基础构图提示词与 Anima-Base 底座生成；<code>su_qinghan</code> 在 <code>seed = 8</code> 发生着装崩坏后，经强化服装权重并切换至 <code>seed = 18</code> 修复。</figcaption>
</figure>

从图 8 可见，两者构图框架高度接近，但人物表现与局部细节各自向训练集先验收敛：`su_qinghan` 面部轮廓更清晰、眼部未受高腮红面积遮挡，气质偏清冷，丝带颜色由蓝转为青绿，黑丝玫瑰纹变为白色玫瑰长袜，但裙摆生成不完整、腿部露出偏多；`mu_ningxue` 保留了蓝色丝带且裙装完整度较高。值得注意的是，两版初始同在 `seed = 8` 下测试时均出现了裙身被数据集风格拉成布带、胸口暴露的失效案例，最终依靠提高着装提示词权重与切换种子才得以修复。

### 7.2 组 B：俯拍床组

在严格固定 `seed = 21` 的俯拍趴卧场景中，环境与服装的系统性偏移更为明显，结果如图 9 所示。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-bed-mu.jpg"><img src="../assets/ref-bed-mu.jpg" alt="图 9(a) 穆宁雪 LoRA 在俯拍床组同 seed 21 下的生成结果"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 21)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-bed-su.jpg"><img src="../assets/ref-bed-su.jpg" alt="图 9(b) 苏清寒 LoRA 在俯拍床组同 seed 21 下的生成结果"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 21)</span>
    </div>
  </div>
  <figcaption>图 9 组 B（俯拍趴卧构图，严格固定 <code>seed = 21</code>）对照结果。除角色 LoRA 外，底座、构图提示词与随机种子均完全一致。</figcaption>
</figure>

如图 9 所示，仅替换 LoRA 即引发了整套场景与姿态的重构：`su_qinghan` 将环境整体中式化——出现雕花木质床头与中式格栅宫灯（`mu_ningxue` 为西式床头灯），双腿姿态变为向后翘起（`mu_ningxue` 为直腿趴卧），且额间印记、唇色与美甲统一为高识别度紫色系、面部更清晰；其代价同样在于服装收敛偏短偏紧，而 `mu_ningxue` 在该构图下保留了更高的裙装完整度。

### 7.3 对照结论

同底座、同构图与同种子的对照表明，切换角色 LoRA 改变的**远不止面部身份**：背景建筑风格、服装完整度乃至整体配色系统都会随训练数据集先验同步漂移。在强度 1.0 下，角色 LoRA 对提示词中“穿着与环境”指令的改写效应真实存在（与图 7(f) 穆宁雪毛衣滑肩现象一致）。因此，实际出图时应在推理强度、服装提示词权重与随机种子三方面预留调优空间。

## 8. 结论

综合本文三次训练实验与多组对比测试，可以得出四项结论：

- **小数据集与低秩补丁足以完成角色定制**：在 196–238 张样本、rank 32、约 2,000 步与半小时以内的训练预算下即可产出可用的角色 LoRA；交付体积约 102–155 MB，仅为底座体积的约 1/175–1/41（图 1），存储、分发与回滚成本极低
- **最佳检查点高度依赖学习率，须逐轮验证选优**：学习率 1e-4 下采样区间内最早的 `epoch-1` 最佳、随后解剖结构持续退化；学习率 2e-5 下则末轮 `epoch-4` 最佳（图 4）。可靠工程实践是逐轮保存检查点，并在相同提示词与种子下横向选优
- **高强度下角色 LoRA 会跨维度改写画面语义**：强度 1.0 时，服装样式、环境陈设与配色体系均可能被训练集风格覆盖（图 7–图 9），可控生成需要为强度、提示词权重与随机种子留出调参余量
- **底座选型取决于题材与商用许可**：追求写实与通用场景、或需完整 Apache-2.0 商用许可时选择 MOSS-Image；侧重动漫插画、推理速度与训练低成本时选择 Anima，但需遵守其非商业模型许可约束（表 2）

本文结论的适用范围亦有明确边界：三次实验并未对学习率与网络秩展开正交超参数网格搜索，各轮次质量判断以定性目检为依据，结论仅适用于“百张级小数据集 + 角色/画风 LoRA”设定。过滤数据集中的结构畸变样本、逐图精细标注及系统性的学习率消融对比将作为后续工作推进。

## 参考文献 / 尾注

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> 模型卡. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> 模型卡. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (访问于 2026-12-07)</p>
