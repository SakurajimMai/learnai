---
layout: default
title: MOSS-Image LoRA 训练实录
article: true
date: 2026-12-07
tags: [lora, moss-image, training]
topic: AI 生图
---

其他语言:[繁體中文](../zh-Hant/moss-image-lora-training.md) · [English](../en/moss-image-lora-training.md) · [日本語](../ja/moss-image-lora-training.md)

> 第一次完整的 LoRA 训练记录:从概念、流程,到本次在 Colab G4 上的全部参数、验证结论和踩过的坑。
> 训练日期:2026-12-07 | 训练者:Brooks | 工具链:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA 是什么

**LoRA(Low-Rank Adaptation,低秩适配)** 是一种给大模型"打补丁"的微调方法:

- 不修改底座模型的原始权重,而是在旁边外挂一组很小的低秩矩阵(rank 越大,补丁容量越大)
- 训练时只更新这组小矩阵,所以文件小(本次 155 MB,底座本体 27 GB)、训练快、显存占用低
- 使用时把 LoRA 以某个**强度(alpha/strength)**叠加到底座上,就能让底座学会一个新的角色、画风或概念
- **触发词(trigger word)**:训练标注里反复出现的特定词,推理时写进提示词来"唤醒"LoRA 学到的内容

一句话:底座是"画师本人",LoRA 是给他的一本"参考设定集"。

## 2. 怎么训练(通用流程)

1. **准备数据集**:收集目标角色/风格的图片(几十到几百张),质量和一致性比数量重要
2. **打标注(caption)**:每张图配一段文字描述,并统一带上触发词。标注可以统一写,也可以逐张细写(逐张更准)
3. **选底座**:在**原始 Base 版**上训,不要在蒸馏/微调版(如 SFT、Turbo)上训;文本编码器保持冻结,只训 DiT
4. **设参数**:rank、学习率、轮次(epoch)、重复次数(repeat)是关键四项
5. **训练**:每个 epoch 存一个 checkpoint
6. **验证选优**:用**相同提示词 + 相同 seed** 分别跑 无 LoRA / 各 epoch / 不同强度 的对比图,挑效果最好的一版 —— 不是最后一个 epoch 就最好,过拟合很常见
7. **交付**:最终版导出为标准 `.safetensors`,可上传 Civitai 等平台分享

## 3. 本次实录:MOSS-Image 人妻实化 LoRA

### 3.1 环境

| 项目 | 内容 |
|---|---|
| 云 GPU | Google Colab G4 会话(按量计费 12.35 units/小时) |
| 显卡 | NVIDIA RTX PRO 6000 Blackwell,96 GB 显存 |
| CPU / 内存 / 磁盘 | AMD EPYC 9B45 48 核 / 约 177 GB / 253 GB |
| 训练框架 | DiffSynth-Studio(装在独立 venv 中) |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方式 | 本地 `colab` CLI 远程执行 |

### 3.2 数据集

- 来源画集:[LeeAi]《人妻实化 #1》,共 **214 张**竖图(约 79 MB)
- 统一标注(每张图相同):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- 触发词:**`leeai_renqi`**
- 训练分辨率:动态分辨率,约 100 万像素上限

### 3.3 训练参数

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

### 3.4 验证与选优(关键结论)

用同一提示词、同一 seed 对比了 epoch-1/2/3(强度 1.0)和 epoch-4(强度 0.7):

- **epoch 越大,人体畸变越严重** —— epoch-2 已明显失真,epoch-3 结构最碎
- epoch-4 把强度降到 0.7 也救不回来,畸变是学进去了,不是强度问题
- **epoch-1 最干净、人体结构最合理**,最终选定为交付版

### 3.5 已知问题与 v2 改进方向

- **根源问题**:源数据本身是 AI 生成图,包含大量夸张、畸变的人体,LoRA 把错误的身体先验也学进去了 —— 数据决定上限
- epoch-1 全身构图时仍有"不符合人体"的缺陷
- **v2 方案(按收益排序)**:
  1. 按人体合理性**筛选数据集**,剔除畸变最重的图
  2. **逐张标注**(写清姿势/服装/场景),而不是统一标注
  3. 更温和地训练(更少步数或更低学习率)

### 3.6 交付物

| 项目 | 内容 |
|---|---|
| 文件 | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| 大小 | 155,380,424 字节 |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 触发词 | `leeai_renqi` |
| 推荐推理参数 | 强度 1.0、50 步、CFG 3.0(MOSS 官方推荐值) |
| 发布目标 | civitai.red(底座分类选 **MOSS Image**;Trained words 只填 `leeai_renqi`) |

## 4. 踩坑记录(复现时注意)

1. **DiffSynth 加载本地 MOSS 权重**:`--model_paths` 必须用**嵌套列表** —— transformer 三个分片一个列表、text encoder 四个分片一个列表、VAE 单文件;直接给目录或散文件会识别不出模型类型
2. **transformers 5.26 兼容**:`moss_image_text_encoder.py` 里 `compute_default_rope_parameters(self.config, None)` 要改为 `compute_default_rope_parameters(self.config)`,多传一个参数会报错
3. **Colab 的 venv 没有 pip**:用机器自带的 `uv` 以 `uv pip install --python <venv>/bin/python -e .` 安装
4. **Colab 空闲回收**:抢到的 GPU 会话放着不用会被回收且照常计费,开到会话后要立刻开工

## 5. 参考

- MOSS-Image 官方仓库:OpenMOSS-Team/MOSS-Image(Base 训练 / SFT 推理)
- DiffSynth-Studio:ModelScope 出品的扩散模型训练/推理框架
- Civitai MOSS Image 生态页:civitai.com/ecosystems/moss-image
