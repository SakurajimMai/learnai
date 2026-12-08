---
layout: default
title: LoRA 训练实录
description: 2026 年 12 月 7 日在 Colab G4 上完成的三次 LoRA 训练实录:MOSS-Image 写实向角色 LoRA 与两个 Anima 动漫角色 LoRA,含原理、参数、验证结论与踩坑记录。
article: true
redirect_from:
  - /zh-Hans/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: AI 生图
---

其他语言:[繁體中文](../zh-Hant/lora-training-record.md) · [English](../en/lora-training-record.md) · [日本語](../ja/lora-training-record.md)

# LoRA 训练实录

**摘要**:本文记录了 2026 年 12 月 7 日在 Google Colab G4 上完成的三次 LoRA 训练:一次是在 MOSS-Image 底座上训练写实向角色 LoRA,另两次是在 Anima 底座上并发训练动漫角色 LoRA。三次训练统一使用 rank 32,数据量 196–238 张,总步数 1960–2380 步,单次耗时 24–33 分钟,成品体积约 102–155 MB。验证表明:最佳 checkpoint 出现在哪个 epoch 主要取决于学习率——学习率 1e-4 时首个 epoch 最好、其后人体结构持续崩坏,2e-5 时则末 epoch 最好;同时,角色 LoRA 在强度 1.0 时会系统性改写提示词中的服装与环境。结果支持这样的判断:在小数据集的角色定制任务上,LoRA 以底座百分之一量级的体积代价,换来了可逆、可分发的适配能力。

**关键词**:LoRA;扩散模型;MOSS-Image;Anima;微调

> 第一次完整的 LoRA 训练记录:从概念、流程,到本次在 Colab G4 上的全部参数、验证结论和踩过的坑。
> 训练日期:2026-12-07 | 训练者:Brooks | 工具链:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA 是什么:原理、作用与为什么需要它

### 1.1 原理:冻结原权重,只学一个低秩增量

LoRA(Low-Rank Adaptation,低秩适配)由 Hu 等人于 2021 年提出 <sup><a href="#ref-1">[1]</a></sup>。它要解决的问题是:全量微调一个大模型要更新全部权重,成本高、产物大。LoRA 的出发点是一个观察——**适配新任务所需的权重变化 ΔW 本身是"低秩"的**,可以用两个小矩阵的乘积来近似:

- 原权重 W 保持**冻结**,不参与更新
- 在 W 旁并联一条支路:ΔW = B·A。A 先把维度压到 rank,再由 B 升回去;rank 远小于原矩阵的维度(本文三个 LoRA 都用 rank 32,即 <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>)
- 训练时只更新 A 和 B;有效权重是 W + (alpha / rank)·ΔW,其中 **alpha** 是缩放系数
- 装载有两种方式:把 ΔW **合并**回 W(不增加推理延迟),或作为独立文件**旁挂**,用 strength 实时调节、随时卸下——生图生态里通行的是后者

把上述文字写成公式,低秩分解如式 (1) 所示(其中 d、k 为原权重矩阵的维度,r 为 LoRA 的秩):

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

带 LoRA 支路的一层前向计算如式 (2) 所示——x 是该层输入、h 是输出,α/r 这一因子正是推理时 strength 的数学来源:

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

式 (2) 同时给出参数量的对比:全量微调更新的参数量与 LoRA 训练的参数量分别为式 (3) 的左右两边:

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

举一个具体的数:取 d = k = 1024、r = 32,由式 (3) 可得 LoRA 的参数量约为全量的 6.25%。需要强调,这只是**示例算术**,用来建立量级感,不是本文任何一个模型的实际维度——本文模型的真实规模以成品文件体积为准(图 1)。

最后,推理时若把增量合并回原权重,得到的 W′ 如式 (4) 所示,与普通权重同形、不增加推理延迟;若不合并而旁挂,则保留 strength 实时缩放与随时卸下的灵活性,本文的生图工作流用的是后者:

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

一句话:底座是"画师本人",LoRA 是给他的一本"参考设定集"——不换人,只补设定。

### 1.2 有什么作用:角色、画风,和一个强度旋钮

LoRA 学到什么,取决于喂它什么数据。本文的实例正好覆盖两大类用途:

- **角色 LoRA**:用同一个角色的大量图片训练,把"这个人长什么样"压进补丁。本文的三个都是:`leeai_renqi`(MOSS,写实向)、`su_qinghan`(苏清寒)、`mu_ningxue`(穆宁雪)。推理时把**触发词**(训练标注里统一带的词,如 `su_qinghan`)写进提示词,就能把角色"唤醒"
- **画风 LoRA**:数据换成同一种质感的图片,补丁学的就是质感本身。本文的外部例子是 bantan 的 taffy 画风 LoRA:挂到 Anima 上,人不换、服装场景不换,只有油亮厚涂的质感全换(见第 6 节六方对比的图 ④)

**strength(强度)** 是使用时最重要的旋钮:它按比例缩放 ΔW 的贡献。太低,角色和画风出不来;太高,补丁会反过来压倒提示词——本文有实测:穆宁雪 LoRA 在 1.0 强度下能把日常针织毛衣改写成滑肩低胸(第 6 节),在同构图实验里甚至能把裙装改成布带(第 7 节)。bantan 画风 LoRA 的示例强度是 0.95–1.0,本文对比图取 0.95。

### 1.3 为什么需要它:和全量微调比

<p class="table-caption">表 1 全量微调与 LoRA 的对比</p>

| | 全量微调 | LoRA |
|---|---|---|
| 可训练参数 | 底座全部权重(数十亿) | 只有 A、B 两组小矩阵 |
| 产物大小(本文实测) | 等于一整个底座:Anima 4.18 GB、MOSS 27.2 GB | Anima 版约 98 MB、MOSS 版约 155 MB |
| 训练数据量 | 通常要多得多 | 本文 196–238 张就能训出可用的角色 LoRA |
| 对底座的破坏 | 有灾难性遗忘风险:学会新东西,可能忘掉旧的 | 原权重冻结,卸下 LoRA 即恢复原样 |
| 分发与组合 | 一个模型一个大文件 | 小文件易分享(Civitai 上有大量 LoRA 生态),还能多个叠加使用 |

如表 1 所示,LoRA 的定位不是"更强的微调",而是**便宜、可逆、可分发**的微调——这也是它成为生图社区事实标准的原因。

两者的体积差距有多大,看图更直观:如图 1 所示,LoRA 成品与底座之间隔着两到三个数量级。

<figure>
  <img src="../assets/fig-size-zh-Hans.svg" alt="LoRA 成品与底座体积对比(对数刻度)" width="660" height="330" decoding="async">
  <figcaption>图 1 LoRA 成品体积与底座体积的对比(本文实测)。纵轴为对数刻度——两组数值相差约 40–175 倍,线性刻度下小体积的 LoRA 柱几乎不可见,故采用对数刻度,并在柱顶标注实际值。 倍率上,MOSS-Image 组的底座约是其 LoRA 的 ×175(27.23 GB ÷ 155 MB),Anima 组约为 ×41(4.18 GB ÷ 102 MB)。</figcaption>
</figure>


## 2. 怎么训练(通用流程)

1. **准备数据集**:收集目标角色/风格的图片(几十到几百张),质量和一致性比数量重要
2. **打标注(caption)**:每张图配一段文字描述,并统一带上触发词。标注可以统一写,也可以逐张细写(逐张更准)
3. **选底座**:在**原始 Base 版**上训,不要在蒸馏/微调版(如 SFT、Turbo)上训;文本编码器保持冻结,只训 DiT
4. **设参数**:rank、学习率、轮次(epoch)、重复次数(repeat)是关键四项
5. **训练**:每个 epoch 存一个 checkpoint
6. **验证选优**:用**相同提示词 + 相同 seed** 分别跑 无 LoRA / 各 epoch / 不同强度 的对比图,挑效果最好的一版 —— 不是最后一个 epoch 就最好,过拟合很常见
7. **交付**:最终版导出为标准 `.safetensors`,可上传 Civitai 等平台分享

## 3. 两个底座:MOSS-Image 与 Anima 的区别

本文的三个 LoRA 训在两个底座上,它们是两种完全不同的模型(见表 2):

<p class="table-caption">表 2 MOSS-Image 与 Anima 的对比</p>

| 维度 | MOSS-Image | Anima |
|---|---|---|
| 出身 | OpenMOSS 团队 <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs 与 Comfy Org 合作 <sup><a href="#ref-2">[2]</a></sup> |
| 架构 | 约 5B 单流 DiT + Qwen3.5-9B 文本编码器 + FLUX.2 小 VAE | 2B,由 NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup> 衍生 + Qwen3-0.6B 编码器 + Qwen Image VAE |
| 定位 | 通用文生图:自然语言提示词,长文本渲染是强项,还能用 JSON 做版面布局 | 动漫/插画专用:主吃 Danbooru 风格标签,也支持自然语言 |
| 底座大小 | Base 版 27.23 GB | Base 版 4.18 GB(单文件,ComfyUI 原生支持) |
| 许可证 | 权重与代码均为 Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone 非商业许可:模型本身限非商业用途,但**生成的图片可以商用** <sup><a href="#ref-2">[2]</a></sup> |
| 版本分工 | Base 训 LoRA、SFT 出图 | Base 训 LoRA、Aesthetic / Turbo 出图 |

**训练手感的差异(本文实测)**:

- **学习率天差地别**:MOSS 用 1e-4;Anima 官方示例建议 rank 32 从 2e-5 起 <sup><a href="#ref-2">[2]</a></sup>。结果正好相反——MOSS 在 1e-4 下末 epoch 过拟合崩坏、epoch-1 最好;Anima 在 2e-5 下末 epoch(epoch-4)最好
- **共同点**:两者都要在 **Base** 上训、冻结文本编码器、只训 DiT;DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> 对两者都有官方训练示例
- **格式坑只在一边**:MOSS 的 LoRA 产物可直接使用;Anima 经 DiffSynth 训出的 LoRA 是 PEFT 键名,ComfyUI 不认,必须转成 kohya 格式(见第 6 节)
- **Anima 的一条官方提醒**:不要单独训它的 LLM adapter(在 diffusion-pipe 里对应 `llm_adapter_lr=0`)<sup><a href="#ref-2">[2]</a></sup>——它对成图影响过大,容易训坏


两个出图版本的实测速度差距同样明显(图 2):同为 832×1216,Turbo 用 10 步蒸馏换来了约 2.6 倍的速度。

<figure>
  <img src="../assets/fig-speed-zh-Hans.svg" alt="Anima 两个出图版本的实测生成耗时" width="660" height="210" loading="lazy" decoding="async">
  <figcaption>图 2 Anima 两个出图版本的实测生成耗时(832×1216,Colab G4,ComfyUI 服务端执行时间):Turbo v1.2(10 步)1.79 秒,Aesthetic v1.1(30 步)4.64 秒。</figcaption>
</figure>

## 4. 本次实录:MOSS-Image 人妻实化 LoRA

本节记录这次训练的环境(见表 3)、参数(见表 4)与交付物(见表 5)。

### 4.1 环境

<p class="table-caption">表 3 本次训练的环境</p>

| 项目 | 内容 |
|---|---|
| 云 GPU | Google Colab G4 会话(按量计费 12.35 units/小时) |
| 显卡 | NVIDIA RTX PRO 6000 Blackwell,96 GB 显存 |
| CPU / 内存 / 磁盘 | AMD EPYC 9B45 48 核 / 约 177 GB / 253 GB |
| 训练框架 | DiffSynth-Studio(装在独立 venv 中) |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方式 | 本地 `colab` CLI 远程执行 |

### 4.2 数据集

- 来源画集:[LeeAi]《人妻实化 #1》,共 **214 张**竖图(约 79 MB)
- 统一标注(每张图相同):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- 触发词:**`leeai_renqi`**
- 训练分辨率:动态分辨率,约 100 万像素上限

### 4.3 训练参数

<p class="table-caption">表 4 MOSS-Image LoRA 的训练参数</p>

| 参数 | 值 |
|---|---|
| LoRA rank | 32 |
| 学习率 | 1e-4 |
| 训练范围 | 仅 DiT,文本编码器冻结 |
| 数据集 repeat | 2 |
| Epochs | 5 |
| 总步数 | 214 × 2 × 5 = **2140 步** |
| 速度 | 约 1.08 it/s |
| 实际耗时 | 约 **33 分钟**(含 16 张小样本冒烟测试 1 分钟) |
| 产物 | epoch-0 ~ epoch-4 共 5 个 checkpoint,每个 155.4 MB |

### 4.4 验证与选优(关键结论)

用同一提示词、同一 seed 对比了 epoch-1/2/3(强度 1.0)和 epoch-4(强度 0.7):

- **epoch 越大,人体畸变越严重** —— epoch-2 已明显失真,epoch-3 结构最碎
- epoch-4 把强度降到 0.7 也救不回来,畸变是学进去了,不是强度问题
- **epoch-1 最干净、人体结构最合理**,最终选定为交付版

### 4.5 已知问题与 v2 改进方向

- **根源问题**:源数据本身是 AI 生成图,包含大量夸张、畸变的人体,LoRA 把错误的身体先验也学进去了 —— 数据决定上限
- epoch-1 全身构图时仍有"不符合人体"的缺陷
- **v2 方案(按收益排序)**:
  1. 按人体合理性**筛选数据集**,剔除畸变最重的图
  2. **逐张标注**(写清姿势/服装/场景),而不是统一标注
  3. 更温和地训练(更少步数或更低学习率)

### 4.6 交付物

<p class="table-caption">表 5 交付物(leeai_renqi LoRA)</p>

| 项目 | 内容 |
|---|---|
| 文件 | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| 大小 | 155,380,424 字节 |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 触发词 | `leeai_renqi` |
| 推荐推理参数 | 强度 1.0、50 步、CFG 3.0(MOSS 官方推荐值) |
| 发布目标 | civitai.red(底座分类选 **MOSS Image**;Trained words 只填 `leeai_renqi`) |

## 5. 踩坑记录(复现时注意)

1. **DiffSynth 加载本地 MOSS 权重**:`--model_paths` 必须用**嵌套列表** —— transformer 三个分片一个列表、text encoder 四个分片一个列表、VAE 单文件;直接给目录或散文件会识别不出模型类型
2. **transformers 5.26 兼容**:`moss_image_text_encoder.py` 里 `compute_default_rope_parameters(self.config, None)` 要改为 `compute_default_rope_parameters(self.config)`,多传一个参数会报错
3. **Colab 的 venv 没有 pip**:用机器自带的 `uv` 以 `uv pip install --python <venv>/bin/python -e .` 安装
4. **Colab 空闲回收**:抢到的 GPU 会话放着不用会被回收且照常计费,开到会话后要立刻开工

## 6. 续篇:Anima 的两个 LoRA 与学姐六方对比

### 6.1 同一天又训了两个 Anima LoRA

换底座到 **Anima-Base v1.0**(DiffSynth 官方 Anima 示例训练,ComfyUI 出图),在同一台 G4 上**两个训练并发**跑(峰值显存才 38/96 GB,概要见表 6):

<p class="table-caption">表 6 两个 Anima LoRA 的训练概要</p>

| LoRA | 数据集 | 参数 | 步数/耗时 | 选优结论 |
|---|---|---|---|---|
| `su_qinghan`(苏清寒) | [XXAO]《清冷师尊 - 苏清寒》196 张(封面带标题字,排除) | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1960 步 / 约 24 分钟 | **epoch-4 最好** |
| `mu_ningxue`(穆宁雪) | [半糖小菲猪]《契约兽穆宁雪》238 张全量 | 同上 | 2380 步 / 约 27 分钟 | **epoch-4 最好** |

和 MOSS 那次正好相反:这次学习率压到 2e-5,**末轮反而最好、没有过拟合崩坏** —— "不是最后一个 epoch 就最好"要看学习率。另一个坑:DiffSynth 输出的是 **PEFT 格式**,ComfyUI 加载无效,必须先转成 **kohya 格式**。


把三次训练并排放在一起,规模感就很清楚了(图 3):数据量、步数、耗时都在同一量级,底座和学习率才是真正的变量。

<figure>
  <img src="../assets/fig-training-zh-Hans.svg" alt="三次 LoRA 训练的数据量、总步数与耗时对比" width="680" height="300" loading="lazy" decoding="async">
  <figcaption>图 3 三次 LoRA 训练的数据量、总步数与耗时对比(本文实测)。三次训练的 rank 均为 32、repeat 均为 2、epochs 均为 5;学习率 MOSS/leeai 为 1e-4,Anima 两次为 2e-5。耗时为实际墙钟时间(MOSS 含 1 分钟冒烟测试;Anima 两次为并发运行)。</figcaption>
</figure>

图 4 则把第 4.4 节与本节的选优结论画到了一起——注意它不是测量曲线,而是目检结论的示意。

<figure>
  <img src="../assets/fig-epoch-zh-Hans.svg" alt="最佳 checkpoint 位置随学习率的变化(定性评估)" width="660" height="320" loading="lazy" decoding="async">
  <figcaption>图 4 最佳 checkpoint 位置随学习率的变化(定性评估)。纵轴为相同提示词、相同 seed 下目检得到的相对结构质量,无量纲、无测量刻度,仅表示趋势:MOSS(lr 1e-4)在 epoch-1 最好,其后持续变差(epoch-4 在强度 0.7 下评估,为空心点,仍未恢复);Anima(lr 2e-5)只评估了 epoch-0 与 epoch-4 两点(虚线连接),末点最好。</figcaption>
</figure>

再补两个角度的数据。其一是训练吞吐(图 5):三个组合的 it/s 不尽相同,但苏清寒与穆宁雪是并发测得、互相分算力,这个数字只能看量级,不能据此横比模型优劣。

<figure>
  <img src="../assets/fig-throughput-zh-Hans.svg" alt="三次训练的实测吞吐对比" width="660" height="330" loading="lazy" decoding="async">
  <figcaption>图 5 三次训练的实测吞吐(it/s,本文实测)。MOSS/leeai 约 1.08 it/s(2140 步 ÷ 约 33 分钟);苏清寒约 1.34 it/s(1960 步 ÷ 1463 秒);穆宁雪约 1.47 it/s(2380 步 ÷ 约 1620 秒)。其中 Anima 两次为并发运行、共享同一张 GPU,吞吐互相影响,不可直接横比。</figcaption>
</figure>

其二是两个 Anima 数据集的分辨率分布(图 6):苏清寒以 1328×1944 的竖图为主,穆宁雪以 832×1216 为主,两组数据的原始画幅构成明显不同。

<figure>
  <img src="../assets/fig-resolution-zh-Hans.svg" alt="两个 Anima 数据集的分辨率分布" width="660" height="384" loading="lazy" decoding="async">
  <figcaption>图 6 两个 Anima 训练数据集的分辨率分布(本文统计)。苏清寒 n=196(剔除封面后),穆宁雪 n=238;分辨率为原始文件的像素尺寸,计数为各尺寸的张数。</figcaption>
</figure>

### 6.2 对比设置

同一个"学姐"场景把手头所有 LoRA 拉出来比:**图书馆、奶油色针织毛衣、格纹长裙、抱着一摞书**,seed 统一 0;MOSS 用自然语言提示词(50 步 / CFG 3),Anima 用标签式提示词(30 步 / CFG 4 / er_sde)。角色 LoRA 的版本里,人物换成对应角色,服装和场景不变。

### 6.3 对比图

**① MOSS + leeai_renqi(原样图,本文主角)**

<img src="../assets/senpai-moss-lora.jpg" alt="MOSS + leeai LoRA 学姐" width="832" height="1216" loading="lazy" decoding="async">

**② MOSS 无 LoRA**

<img src="../assets/senpai-moss-base.jpg" alt="MOSS 无 LoRA 学姐" width="832" height="1216" loading="lazy" decoding="async">

**③ Anima 无 LoRA**

<img src="../assets/senpai-anima-base.jpg" alt="Anima 无 LoRA 学姐" width="832" height="1216" loading="lazy" decoding="async">

**④ Anima + bantan 太妃糖画风 LoRA(0.95)**

<img src="../assets/senpai-bantan.jpg" alt="Anima + bantan 学姐" width="832" height="1216" loading="lazy" decoding="async">

**⑤ Anima + su_qinghan(1.0)**

<img src="../assets/senpai-su.jpg" alt="Anima + 苏清寒 学姐" width="832" height="1216" loading="lazy" decoding="async">

**⑥ Anima + mu_ningxue(1.0)**

<img src="../assets/senpai-mu.jpg" alt="Anima + 穆宁雪 学姐" width="832" height="1216" loading="lazy" decoding="async">

### 6.4 结论

- **leeai LoRA 的作用一目了然**(① vs ②):没有它,MOSS 是扁平干净的动画风;挂上后被拉向写实厚重 —— 写实味来自 LoRA,不是底座
- **底座起点不同**(② vs ③):Anima 裸底座就更成熟、更厚涂精致,这类题材起点更高
- **bantan 是纯画风 LoRA**(④):人不换、质感全换 —— 油亮、雾气、暗调,画风位移最大
- **角色 LoRA 侵入性有别**(⑤ vs ⑥):苏清寒版换了人但服装场景守得住;穆宁雪版最"霸道",连日常毛衣都被它的数据集画风拽成滑肩低胸 —— 同样 1.0 强度,数据集风格越强势,越会改写提示词

一句话:**要日常干净选 Anima 裸底座或苏清寒版,要质感选 bantan,要角色味最浓选穆宁雪版,leeai 则是唯一往写实方向走的。**

## 7. 续篇二:同构图对照组(苏清寒 vs 穆宁雪)

六方对比里换的是服装和场景,这一组更"实验室":**同一底座(Anima-Base)、同一构图、同一 seed,只换 LoRA**。两组构图都来自外部参考图的安全化改编(只保留镜头与场景,着装完整)。

### 7.1 组 A:红榻组(正面端坐 · 红幕布)

**穆宁雪版(seed 8)**

<img src="../assets/ref-chaise-mu.jpg" alt="穆宁雪 红榻版" width="832" height="1216" loading="lazy" decoding="async">

**苏清寒版(最终 seed 18)**

<img src="../assets/ref-chaise-su.jpg" alt="苏清寒 红榻版" width="832" height="1216" loading="lazy" decoding="async">

构图几乎 1:1,细节却全是各自的:苏版脸更清楚、眼睛没被腮红吃掉,气质清冷端庄,丝带从蓝变青绿、黑丝玫瑰纹变成白色玫瑰长袜;代价是裙摆没生成出来、腿部露出较多。穆版走魅惑路线,蓝丝带保留,裙装完整度更好。还有一个共同插曲:两版在 seed 8 都翻过车——裙身被数据集画风拉成两条布带、胸口裸露,最后靠强化着装提示词加换 seed 才修复。

### 7.2 组 B:俯拍床组(俯拍趴卧 · 同 seed 21)

**穆宁雪版**

<img src="../assets/ref-bed-mu.jpg" alt="穆宁雪 俯拍版" width="832" height="1216" loading="lazy" decoding="async">

**苏清寒版**

<img src="../assets/ref-bed-su.jpg" alt="苏清寒 俯拍版" width="832" height="1216" loading="lazy" decoding="async">

苏版把整个环境中式化了:雕花床头、中式格栅宫灯(穆版是西式床头灯),双腿向后翘起(穆版是直腿趴卧);紫色系(额记 / 唇 / 甲)识别度高,脸也更清楚。代价仍在服装:苏版裙身更短更贴体,穆版的裙装完整度更好。

### 7.3 结论

同底座、同构图、同 seed,换掉角色 LoRA,变的**不只是脸**:环境风格、服装完整度、整套配色系统都会跟着变。强度 1.0 时,数据集风格对提示词的侵蚀是实打实的——连"穿什么"这种明确指令都会被改写,这与第 6 节穆宁雪版毛衣滑肩是同一个现象。想要可控的出图,强度、服装提示词的权重和 seed 都要留出试错余量。

## 8. 结论

把全文的实测结果收束起来,可以得到四条结论:

- **小数据、轻补丁即可完成角色定制**:196–238 张图、rank 32、约 2000 步、半小时内,就能训出可用的角色 LoRA;成品约 102–155 MB,只有底座体积的约 1/175–1/41(图 1),存储、分发与回滚的成本都很低。
- **最佳 epoch 由学习率决定,必须逐个验证**:学习率 1e-4 时首个 epoch 最好、其后结构持续崩坏;2e-5 时末 epoch 最好(图 4)。可靠的做法是每个 epoch 都留检查点,再用同一提示词、同一 seed 横向选优。
- **角色 LoRA 的改写范围超出角色本身**:强度 1.0 时,服装、环境与配色都会被数据集风格改写(第 6、7 节)。可控出图的前提,是给强度、提示词权重与 seed 留出试错余量。
- **底座按任务与许可选择**:写实与通用题材、或在意商用许可时选 MOSS-Image(Apache-2.0);动漫题材、追求出图速度与低成本时选 Anima,但须注意其非商业许可(表 2)。

本文的局限同样明确:三次训练并未做系统的超参数对照,epoch 质量为定性目检,结论只适用于"小数据集 + 角色/画风 LoRA"这一设定。后续改进方向——过滤数据集中的结构畸变样本、逐图精细标注、系统的学习率对照实验——将另文记录。

## 参考文献 / 尾注

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> 模型卡. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> 模型卡. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (访问于 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (访问于 2026-12-07)</p>
