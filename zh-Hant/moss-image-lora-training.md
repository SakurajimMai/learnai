---
layout: default
title: LoRA 訓練實錄：MOSS-Image 與 Anima 的訓練與對比
article: true
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: AI 生圖
---

其他語言:[简体中文](../zh-Hans/moss-image-lora-training.md) · [English](../en/moss-image-lora-training.md) · [日本語](../ja/moss-image-lora-training.md)

> 第一次完整的 LoRA 訓練記錄:從概念、流程,到本次在 Colab G4 上的全部參數、驗證結論和踩過的坑。
> 訓練日期:2026-12-07 | 訓練者:Brooks | 工具鏈:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA 是什麼

**LoRA(Low-Rank Adaptation,低秩適配)** 是一種給大模型「打補丁」的微調方法:

- 不修改底座模型的原始權重,而是在旁邊外掛一組很小的低秩矩陣(rank 越大,補丁容量越大)
- 訓練時只更新這組小矩陣,所以檔案小(本次 155 MB,底座本體 27 GB)、訓練快、顯存佔用低
- 使用時把 LoRA 以某個**強度(alpha/strength)**疊加到底座上,就能讓底座學會一個新的角色、畫風或概念
- **觸發詞(trigger word)**:訓練標註裡反覆出現的特定詞,推理時寫進提示詞來「喚醒」LoRA 學到的內容

一句話:底座是「畫師本人」,LoRA 是給他的一本「參考設定集」。

## 2. 怎麼訓練(通用流程)

1. **準備資料集**:收集目標角色/風格的圖片(幾十到幾百張),品質和一致性比數量重要
2. **打標註(caption)**:每張圖配一段文字描述,並統一帶上觸發詞。標註可以統一寫,也可以逐張細寫(逐張更準)
3. **選底座**:在**原始 Base 版**上訓,不要在蒸餾/微調版(如 SFT、Turbo)上訓;文字編碼器保持凍結,只訓 DiT
4. **設參數**:rank、學習率、輪次(epoch)、重複次數(repeat)是關鍵四項
5. **訓練**:每個 epoch 存一個 checkpoint
6. **驗證選優**:用**相同提示詞 + 相同 seed** 分別跑 無 LoRA / 各 epoch / 不同強度 的對比圖,挑效果最好的一版 —— 不是最後一個 epoch 就最好,過擬合很常見
7. **交付**:最終版匯出為標準 `.safetensors`,可上傳 Civitai 等平台分享

## 3. 本次實錄:MOSS-Image 人妻實化 LoRA

### 3.1 環境

| 項目 | 內容 |
|---|---|
| 雲 GPU | Google Colab G4 工作階段(按量計費 12.35 units/小時) |
| 顯示卡 | NVIDIA RTX PRO 6000 Blackwell,96 GB 顯存 |
| CPU / 記憶體 / 磁碟 | AMD EPYC 9B45 48 核 / 約 177 GB / 253 GB |
| 訓練框架 | DiffSynth-Studio(裝在獨立 venv 中) |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方式 | 本地 `colab` CLI 遠端執行 |

### 3.2 資料集

- 來源畫集:[LeeAi]《人妻實化 #1》,共 **214 張**直圖(約 79 MB)
- 統一標註(每張圖相同):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- 觸發詞:**`leeai_renqi`**
- 訓練解析度:動態解析度,約 100 萬像素上限

### 3.3 訓練參數

| 參數 | 值 |
|---|---|
| LoRA rank | 32 |
| 學習率 | 1e-4 |
| 訓練範圍 | 僅 DiT,文字編碼器凍結 |
| 資料集 repeat | 2 |
| Epochs | 5 |
| 總步數 | 214 × 2 × 5 = **2140 步** |
| 速度 | 約 1.08 it/s |
| 實際耗時 | 約 **33 分鐘**(含 16 張小樣本冒煙測試 1 分鐘) |
| 產物 | epoch-0 ~ epoch-4 共 5 個 checkpoint,每個 155.4 MB |

### 3.4 驗證與選優(關鍵結論)

用同一提示詞、同一 seed 對比了 epoch-1/2/3(強度 1.0)和 epoch-4(強度 0.7):

- **epoch 越大,人體畸變越嚴重** —— epoch-2 已明顯失真,epoch-3 結構最碎
- epoch-4 把強度降到 0.7 也救不回來,畸變是學進去了,不是強度問題
- **epoch-1 最乾淨、人體結構最合理**,最終選定為交付版

### 3.5 已知問題與 v2 改進方向

- **根源問題**:源資料本身是 AI 生成圖,包含大量誇張、畸變的人體,LoRA 把錯誤的身體先驗也學進去了 —— 資料決定上限
- epoch-1 全身構圖時仍有「不符合人體」的缺陷
- **v2 方案(按收益排序)**:
  1. 按人體合理性**篩選資料集**,剔除畸變最重的圖
  2. **逐張標註**(寫清姿勢/服裝/場景),而不是統一標註
  3. 更溫和地訓練(更少步數或更低學習率)

### 3.6 交付物

| 項目 | 內容 |
|---|---|
| 檔案 | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| 大小 | 155,380,424 位元組 |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 觸發詞 | `leeai_renqi` |
| 推薦推理參數 | 強度 1.0、50 步、CFG 3.0(MOSS 官方推薦值) |
| 發布目標 | civitai.red(底座分類選 **MOSS Image**;Trained words 只填 `leeai_renqi`) |

## 4. 踩坑記錄(復現時注意)

1. **DiffSynth 載入本地 MOSS 權重**:`--model_paths` 必須用**巢狀列表** —— transformer 三個分片一個列表、text encoder 四個分片一個列表、VAE 單檔案;直接給目錄或散檔案會辨識不出模型類型
2. **transformers 5.26 相容**:`moss_image_text_encoder.py` 裡 `compute_default_rope_parameters(self.config, None)` 要改為 `compute_default_rope_parameters(self.config)`,多傳一個參數會報錯
3. **Colab 的 venv 沒有 pip**:用機器自帶的 `uv` 以 `uv pip install --python <venv>/bin/python -e .` 安裝
4. **Colab 閒置回收**:搶到的 GPU 工作階段放著不用會被回收且照常計費,開到工作階段後要立刻開工

## 5. 參考

- MOSS-Image 官方倉庫:OpenMOSS-Team/MOSS-Image(Base 訓練 / SFT 推理)
- DiffSynth-Studio:ModelScope 出品的擴散模型訓練/推理框架
- Civitai MOSS Image 生態頁:civitai.com/ecosystems/moss-image

## 6. 續篇:Anima 的兩個 LoRA 與學姐六方對比

### 6.1 同一天又訓了兩個 Anima LoRA

換底座到 **Anima-Base v1.0**(DiffSynth 官方 Anima 範例訓練,ComfyUI 出圖),在同一台 G4 上**兩個訓練並發**跑(峰值顯存才 38/96 GB):

| LoRA | 數據集 | 參數 | 步數/耗時 | 選優結論 |
|---|---|---|---|---|
| `su_qinghan`(蘇清寒) | [XXAO]《清冷師尊 - 蘇清寒》196 張(封面帶標題字,排除) | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1960 步 / 約 24 分鐘 | **epoch-4 最好** |
| `mu_ningxue`(穆寧雪) | [半糖小菲豬]《契約獸穆寧雪》238 張全量 | 同上 | 2380 步 / 約 27 分鐘 | **epoch-4 最好** |

和 MOSS 那次正好相反:這次學習率壓到 2e-5,**末輪反而最好、沒有過擬合崩壞** —— 「不是最後一個 epoch 就最好」要看學習率。另一個坑:DiffSynth 輸出的是 **PEFT 格式**,ComfyUI 載入無效,必須先轉成 **kohya 格式**。

### 6.2 對比設置

同一個「學姐」場景把手頭所有 LoRA 拉出來比:**圖書館、奶油色針織毛衣、格紋長裙、抱著一摞書**,seed 統一 0;MOSS 用自然語言提示詞(50 步 / CFG 3),Anima 用標籤式提示詞(30 步 / CFG 4 / er_sde)。角色 LoRA 的版本裡,人物換成對應角色,服裝和場景不變。

### 6.3 對比圖

**① MOSS + leeai_renqi(原樣圖,本文主角)**

![MOSS + leeai LoRA 學姐](../assets/senpai-moss-lora.jpg)

**② MOSS 無 LoRA**

![MOSS 無 LoRA 學姐](../assets/senpai-moss-base.jpg)

**③ Anima 無 LoRA**

![Anima 無 LoRA 學姐](../assets/senpai-anima-base.jpg)

**④ Anima + bantan 太妃糖畫風 LoRA(0.95)**

![Anima + bantan 學姐](../assets/senpai-bantan.jpg)

**⑤ Anima + su_qinghan(1.0)**

![Anima + 蘇清寒 學姐](../assets/senpai-su.jpg)

**⑥ Anima + mu_ningxue(1.0)**

![Anima + 穆寧雪 學姐](../assets/senpai-mu.jpg)

### 6.4 結論

- **leeai LoRA 的作用一目了然**(① vs ②):沒有它,MOSS 是扁平乾淨的動畫風;掛上後被拉向寫實厚重 —— 寫實味來自 LoRA,不是底座
- **底座起點不同**(② vs ③):Anima 裸底座就更成熟、更厚塗精緻,這類題材起點更高
- **bantan 是純畫風 LoRA**(④):人不換、質感全換 —— 油亮、霧氣、暗調,畫風位移最大
- **角色 LoRA 侵入性有別**(⑤ vs ⑥):蘇清寒版換了人但服裝場景守得住;穆寧雪版最「霸道」,連日常毛衣都被它的數據集畫風拽成滑肩低胸 —— 同樣 1.0 強度,數據集風格越強勢,越會改寫提示詞

一句話:**要日常乾淨選 Anima 裸底座或蘇清寒版,要質感選 bantan,要角色味最濃選穆寧雪版,leeai 則是唯一往寫實方向走的。**
