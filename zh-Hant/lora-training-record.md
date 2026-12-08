---
layout: default
title: LoRA 訓練實錄
description: 2026 年 12 月 7 日在 Colab G4 上完成的三次 LoRA 訓練實錄:MOSS-Image 寫實向角色 LoRA 與兩個 Anima 動漫角色 LoRA,含原理、參數、驗證結論與踩坑記錄。
article: true
redirect_from:
  - /zh-Hant/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: AI 生圖
---

其他語言:[简体中文](../zh-Hans/lora-training-record.md) · [English](../en/lora-training-record.md) · [日本語](../ja/lora-training-record.md)

# LoRA 訓練實錄

**摘要**:本文記錄了 2026 年 12 月 7 日在 Google Colab G4 上完成的三次 LoRA 訓練:一次是在 MOSS-Image 底座上訓練寫實向角色 LoRA,另兩次是在 Anima 底座上並發訓練動漫角色 LoRA。三次訓練統一使用 rank 32,資料量 196–238 張,總步數 1960–2380 步,單次耗時 24–33 分鐘,成品體積約 102–155 MB。驗證表明:最佳 checkpoint 出現在哪個 epoch 主要取決於學習率——學習率 1e-4 時首個 epoch 最好、其後人體結構持續崩壞,2e-5 時則末 epoch 最好;同時,角色 LoRA 在強度 1.0 時會系統性改寫提示詞中的服裝與環境。結果支持這樣的判斷:在小資料集的角色定製任務上,LoRA 以底座百分之一量級的體積代價,換來了可逆、可分發的適配能力。

**關鍵詞**:LoRA;擴散模型;MOSS-Image;Anima;微調

> 第一次完整的 LoRA 訓練記錄:從概念、流程,到本次在 Colab G4 上的全部參數、驗證結論和踩過的坑。
> 訓練日期:2026-12-07 | 訓練者:Brooks | 工具鏈:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA 是什麼:原理、作用與為什麼需要它

### 1.1 原理:凍結原權重,只學一個低秩增量

LoRA(Low-Rank Adaptation,低秩適配)由 Hu 等人於 2021 年提出 <sup><a href="#ref-1">[1]</a></sup>。它要解決的問題是:全量微調一個大模型要更新全部權重,成本高、產物大。LoRA 的出發點是一個觀察——**適配新任務所需的權重變化 ΔW 本身是「低秩」的**,可以用兩個小矩陣的乘積來近似:

- 原權重 W 保持**凍結**,不參與更新
- 在 W 旁並聯一條支路:ΔW = B·A。A 先把維度壓到 rank,再由 B 升回去;rank 遠小於原矩陣的維度(本文三個 LoRA 都用 rank 32,即 <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>)
- 訓練時只更新 A 和 B;有效權重是 W + (alpha / rank)·ΔW,其中 **alpha** 是縮放係數
- 裝載有兩種方式:把 ΔW **合併**回 W(不增加推理延遲),或作為獨立檔案**旁掛**,用 strength 即時調節、隨時卸下——生圖生態裡通行的是後者

把上述文字寫成公式,低秩分解如式 (1) 所示(其中 d、k 為原權重矩陣的維度,r 為 LoRA 的秩):

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

帶 LoRA 支路的一層前向計算如式 (2) 所示——x 是該層輸入、h 是輸出,α/r 這一因子正是推理時 strength 的數學來源:

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

式 (2) 同時給出參數量的對比:全量微調更新的參數量與 LoRA 訓練的參數量分別為式 (3) 的左右兩邊:

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

舉一個具體的數:取 d = k = 1024、r = 32,由式 (3) 可得 LoRA 的參數量約為全量的 6.25%。需要強調,這只是**示例算術**,用來建立量級感,不是本文任何一個模型的實際維度——本文模型的真實規模以成品檔案體積為準(圖 1)。

最後,推理時若把增量合併回原權重,得到的 W′ 如式 (4) 所示,與普通權重同形、不增加推理延遲;若不合併而旁掛,則保留 strength 即時縮放與隨時卸下的靈活性,本文的生圖工作流用的是後者:

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

一句話:底座是「畫師本人」,LoRA 是給他的一本「參考設定集」——不換人,只補設定。

### 1.2 有什麼作用:角色、畫風,和一個強度旋鈕

LoRA 學到什麼,取決於餵它什麼資料。本文的實例正好覆蓋兩大類用途:

- **角色 LoRA**:用同一個角色的大量圖片訓練,把「這個人長什麼樣」壓進補丁。本文的三個都是:`leeai_renqi`(MOSS,寫實向)、`su_qinghan`(蘇清寒)、`mu_ningxue`(穆寧雪)。推理時把**觸發詞**(訓練標註裡統一帶的詞,如 `su_qinghan`)寫進提示詞,就能把角色「喚醒」
- **畫風 LoRA**:資料換成同一種質感的圖片,補丁學的就是質感本身。本文的外部例子是 bantan 的 taffy 畫風 LoRA:掛到 Anima 上,人不換、服裝場景不換,只有油亮厚塗的質感全換(見第 6 節六方對比的圖 ④)

**strength(強度)** 是使用時最重要的旋鈕:它按比例縮放 ΔW 的貢獻。太低,角色和畫風出不來;太高,補丁會反過來壓倒提示詞——本文有實測:穆寧雪 LoRA 在 1.0 強度下能把日常針織毛衣改寫成滑肩低胸(第 6 節),在同構圖實驗裡甚至能把裙裝改成布帶(第 7 節)。bantan 畫風 LoRA 的示例強度是 0.95–1.0,本文對比圖取 0.95。

### 1.3 為什麼需要它:和全量微調比

<p class="table-caption">表 1 全量微調與 LoRA 的對比</p>

| | 全量微調 | LoRA |
|---|---|---|
| 可訓練參數 | 底座全部權重(數十億) | 只有 A、B 兩組小矩陣 |
| 產物大小(本文實測) | 等於一整個底座:Anima 4.18 GB、MOSS 27.2 GB | Anima 版約 98 MB、MOSS 版約 155 MB |
| 訓練資料量 | 通常要多得多 | 本文 196–238 張就能訓出可用的角色 LoRA |
| 對底座的破壞 | 有災難性遺忘風險:學會新東西,可能忘掉舊的 | 原權重凍結,卸下 LoRA 即恢復原樣 |
| 分發與組合 | 一個模型一個大檔案 | 小檔案易分享(Civitai 上有大量 LoRA 生態),還能多個疊加使用 |

如表 1 所示,LoRA 的定位不是「更強的微調」,而是**便宜、可逆、可分發**的微調——這也是它成為生圖社群事實標準的原因。

兩者的體積差距有多大,看圖更直觀:如圖 1 所示,LoRA 成品與底座之間隔著兩到三個數量級。

<figure>
  <img src="../assets/fig-size-zh-Hant.svg" alt="LoRA 成品與底座體積對比(對數刻度)" width="660" height="330" decoding="async">
  <figcaption>圖 1 LoRA 成品體積與底座體積的對比(本文實測)。縱軸為對數刻度——兩組數值相差約 40–175 倍,線性刻度下小體積的 LoRA 柱幾乎不可見,故採用對數刻度,並在柱頂標註實際值。 倍率上,MOSS-Image 組的底座約是其 LoRA 的 ×175(27.23 GB ÷ 155 MB),Anima 組約為 ×41(4.18 GB ÷ 102 MB)。</figcaption>
</figure>


## 2. 怎麼訓練(通用流程)

1. **準備資料集**:收集目標角色/風格的圖片(幾十到幾百張),品質和一致性比數量重要
2. **打標註(caption)**:每張圖配一段文字描述,並統一帶上觸發詞。標註可以統一寫,也可以逐張細寫(逐張更準)
3. **選底座**:在**原始 Base 版**上訓,不要在蒸餾/微調版(如 SFT、Turbo)上訓;文字編碼器保持凍結,只訓 DiT
4. **設參數**:rank、學習率、輪次(epoch)、重複次數(repeat)是關鍵四項
5. **訓練**:每個 epoch 存一個 checkpoint
6. **驗證選優**:用**相同提示詞 + 相同 seed** 分別跑 無 LoRA / 各 epoch / 不同強度 的對比圖,挑效果最好的一版 —— 不是最後一個 epoch 就最好,過擬合很常見
7. **交付**:最終版匯出為標準 `.safetensors`,可上傳 Civitai 等平台分享

## 3. 兩個底座:MOSS-Image 與 Anima 的區別

本文的三個 LoRA 訓在兩個底座上,它們是兩種完全不同的模型(見表 2):

<p class="table-caption">表 2 MOSS-Image 與 Anima 的對比</p>

| 維度 | MOSS-Image | Anima |
|---|---|---|
| 出身 | OpenMOSS 團隊 <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs 與 Comfy Org 合作 <sup><a href="#ref-2">[2]</a></sup> |
| 架構 | 約 5B 單流 DiT + Qwen3.5-9B 文字編碼器 + FLUX.2 小 VAE | 2B,由 NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup> 衍生 + Qwen3-0.6B 編碼器 + Qwen Image VAE |
| 定位 | 通用文生圖:自然語言提示詞,長文字渲染是強項,還能用 JSON 做版面佈局 | 動漫/插畫專用:主吃 Danbooru 風格標籤,也支援自然語言 |
| 底座大小 | Base 版 27.23 GB | Base 版 4.18 GB(單檔案,ComfyUI 原生支援) |
| 許可證 | 權重與程式碼均為 Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone 非商業許可:模型本身限非商業用途,但**生成的圖片可以商用** <sup><a href="#ref-2">[2]</a></sup> |
| 版本分工 | Base 訓 LoRA、SFT 出圖 | Base 訓 LoRA、Aesthetic / Turbo 出圖 |

**訓練手感的差異(本文實測)**:

- **學習率天差地別**:MOSS 用 1e-4;Anima 官方示例建議 rank 32 從 2e-5 起 <sup><a href="#ref-2">[2]</a></sup>。結果正好相反——MOSS 在 1e-4 下末 epoch 過擬合崩壞、epoch-1 最好;Anima 在 2e-5 下末 epoch(epoch-4)最好
- **共同點**:兩者都要在 **Base** 上訓、凍結文字編碼器、只訓 DiT;DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> 對兩者都有官方訓練示例
- **格式坑只在一邊**:MOSS 的 LoRA 產物可直接使用;Anima 經 DiffSynth 訓出的 LoRA 是 PEFT 鍵名,ComfyUI 不認,必須轉成 kohya 格式(見第 6 節)
- **Anima 的一條官方提醒**:不要單獨訓它的 LLM adapter(在 diffusion-pipe 裡對應 `llm_adapter_lr=0`)<sup><a href="#ref-2">[2]</a></sup>——它對成圖影響過大,容易訓壞


兩個出圖版本的實測速度差距同樣明顯(圖 2):同為 832×1216,Turbo 用 10 步蒸餾換來了約 2.6 倍的速度。

<figure>
  <img src="../assets/fig-speed-zh-Hant.svg" alt="Anima 兩個出圖版本的實測生成耗時" width="660" height="210" loading="lazy" decoding="async">
  <figcaption>圖 2 Anima 兩個出圖版本的實測生成耗時(832×1216,Colab G4,ComfyUI 服務端執行時間):Turbo v1.2(10 步)1.79 秒,Aesthetic v1.1(30 步)4.64 秒。</figcaption>
</figure>

## 4. 本次實錄:MOSS-Image 人妻實化 LoRA

本節記錄這次訓練的環境(見表 3)、參數(見表 4)與交付物(見表 5)。

### 4.1 環境

<p class="table-caption">表 3 本次訓練的環境</p>

| 項目 | 內容 |
|---|---|
| 雲 GPU | Google Colab G4 工作階段(按量計費 12.35 units/小時) |
| 顯示卡 | NVIDIA RTX PRO 6000 Blackwell,96 GB 顯存 |
| CPU / 記憶體 / 磁碟 | AMD EPYC 9B45 48 核 / 約 177 GB / 253 GB |
| 訓練框架 | DiffSynth-Studio(裝在獨立 venv 中) |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方式 | 本地 `colab` CLI 遠端執行 |

### 4.2 資料集

- 來源畫集:[LeeAi]《人妻實化 #1》,共 **214 張**直圖(約 79 MB)
- 統一標註(每張圖相同):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- 觸發詞:**`leeai_renqi`**
- 訓練解析度:動態解析度,約 100 萬像素上限

### 4.3 訓練參數

<p class="table-caption">表 4 MOSS-Image LoRA 的訓練參數</p>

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

### 4.4 驗證與選優(關鍵結論)

用同一提示詞、同一 seed 對比了 epoch-1/2/3(強度 1.0)和 epoch-4(強度 0.7):

- **epoch 越大,人體畸變越嚴重** —— epoch-2 已明顯失真,epoch-3 結構最碎
- epoch-4 把強度降到 0.7 也救不回來,畸變是學進去了,不是強度問題
- **epoch-1 最乾淨、人體結構最合理**,最終選定為交付版

### 4.5 已知問題與 v2 改進方向

- **根源問題**:源資料本身是 AI 生成圖,包含大量誇張、畸變的人體,LoRA 把錯誤的身體先驗也學進去了 —— 資料決定上限
- epoch-1 全身構圖時仍有「不符合人體」的缺陷
- **v2 方案(按收益排序)**:
  1. 按人體合理性**篩選資料集**,剔除畸變最重的圖
  2. **逐張標註**(寫清姿勢/服裝/場景),而不是統一標註
  3. 更溫和地訓練(更少步數或更低學習率)

### 4.6 交付物

<p class="table-caption">表 5 交付物(leeai_renqi LoRA)</p>

| 項目 | 內容 |
|---|---|
| 檔案 | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| 大小 | 155,380,424 位元組 |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 觸發詞 | `leeai_renqi` |
| 推薦推理參數 | 強度 1.0、50 步、CFG 3.0(MOSS 官方推薦值) |
| 發布目標 | civitai.red(底座分類選 **MOSS Image**;Trained words 只填 `leeai_renqi`) |

## 5. 踩坑記錄(復現時注意)

1. **DiffSynth 載入本地 MOSS 權重**:`--model_paths` 必須用**巢狀列表** —— transformer 三個分片一個列表、text encoder 四個分片一個列表、VAE 單檔案;直接給目錄或散檔案會辨識不出模型類型
2. **transformers 5.26 相容**:`moss_image_text_encoder.py` 裡 `compute_default_rope_parameters(self.config, None)` 要改為 `compute_default_rope_parameters(self.config)`,多傳一個參數會報錯
3. **Colab 的 venv 沒有 pip**:用機器自帶的 `uv` 以 `uv pip install --python <venv>/bin/python -e .` 安裝
4. **Colab 閒置回收**:搶到的 GPU 工作階段放著不用會被回收且照常計費,開到工作階段後要立刻開工

## 6. 續篇:Anima 的兩個 LoRA 與學姐六方對比

### 6.1 同一天又訓了兩個 Anima LoRA

換底座到 **Anima-Base v1.0**(DiffSynth 官方 Anima 範例訓練,ComfyUI 出圖),在同一台 G4 上**兩個訓練並發**跑(峰值顯存才 38/96 GB,概要見表 6):

<p class="table-caption">表 6 兩個 Anima LoRA 的訓練概要</p>

| LoRA | 數據集 | 參數 | 步數/耗時 | 選優結論 |
|---|---|---|---|---|
| `su_qinghan`(蘇清寒) | [XXAO]《清冷師尊 - 蘇清寒》196 張(封面帶標題字,排除) | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1960 步 / 約 24 分鐘 | **epoch-4 最好** |
| `mu_ningxue`(穆寧雪) | [半糖小菲豬]《契約獸穆寧雪》238 張全量 | 同上 | 2380 步 / 約 27 分鐘 | **epoch-4 最好** |

和 MOSS 那次正好相反:這次學習率壓到 2e-5,**末輪反而最好、沒有過擬合崩壞** —— 「不是最後一個 epoch 就最好」要看學習率。另一個坑:DiffSynth 輸出的是 **PEFT 格式**,ComfyUI 載入無效,必須先轉成 **kohya 格式**。


把三次訓練並排放在一起,規模感就很清楚了(圖 3):資料量、步數、耗時都在同一量級,底座和學習率才是真正的變量。

<figure>
  <img src="../assets/fig-training-zh-Hant.svg" alt="三次 LoRA 訓練的資料量、總步數與耗時對比" width="680" height="300" loading="lazy" decoding="async">
  <figcaption>圖 3 三次 LoRA 訓練的資料量、總步數與耗時對比(本文實測)。三次訓練的 rank 均為 32、repeat 均為 2、epochs 均為 5;學習率 MOSS/leeai 為 1e-4,Anima 兩次為 2e-5。耗時為實際牆鐘時間(MOSS 含 1 分鐘冒煙測試;Anima 兩次為並發運行)。</figcaption>
</figure>

圖 4 則把第 4.4 節與本節的選優結論畫到了一起——注意它不是測量曲線,而是目檢結論的示意。

<figure>
  <img src="../assets/fig-epoch-zh-Hant.svg" alt="最佳 checkpoint 位置隨學習率的變化(定性評估)" width="660" height="320" loading="lazy" decoding="async">
  <figcaption>圖 4 最佳 checkpoint 位置隨學習率的變化(定性評估)。縱軸為相同提示詞、相同 seed 下目檢得到的相對結構質量,無量綱、無測量刻度,僅表示趨勢:MOSS(lr 1e-4)在 epoch-1 最好,其後持續變差(epoch-4 在強度 0.7 下評估,為空心點,仍未恢復);Anima(lr 2e-5)只評估了 epoch-0 與 epoch-4 兩點(虛線連接),末點最好。</figcaption>
</figure>

再補兩個角度的數據。其一是訓練吞吐(圖 5):三個組合的 it/s 不盡相同,但蘇清寒與穆寧雪是並發測得、互相分算力,這個數字只能看量級,不能據此橫比模型優劣。

<figure>
  <img src="../assets/fig-throughput-zh-Hant.svg" alt="三次訓練的實測吞吐對比" width="660" height="330" loading="lazy" decoding="async">
  <figcaption>圖 5 三次訓練的實測吞吐(it/s,本文實測)。MOSS/leeai 約 1.08 it/s(2140 步 ÷ 約 33 分鐘);蘇清寒約 1.34 it/s(1960 步 ÷ 1463 秒);穆寧雪約 1.47 it/s(2380 步 ÷ 約 1620 秒)。其中 Anima 兩次為並發運行、共享同一張 GPU,吞吐互相影響,不可直接橫比。</figcaption>
</figure>

其二是兩個 Anima 資料集的解析度分布(圖 6):蘇清寒以 1328×1944 的直圖為主,穆寧雪以 832×1216 為主,兩組數據的原始畫幅構成明顯不同。

<figure>
  <img src="../assets/fig-resolution-zh-Hant.svg" alt="兩個 Anima 資料集的解析度分布" width="660" height="384" loading="lazy" decoding="async">
  <figcaption>圖 6 兩個 Anima 訓練資料集的解析度分布(本文統計)。蘇清寒 n=196(剔除封面後),穆寧雪 n=238;解析度為原始檔案的像素尺寸,計數為各尺寸的張數。</figcaption>
</figure>

### 6.2 對比設置

同一個「學姐」場景把手頭所有 LoRA 拉出來比:**圖書館、奶油色針織毛衣、格紋長裙、抱著一摞書**,seed 統一 0;MOSS 用自然語言提示詞(50 步 / CFG 3),Anima 用標籤式提示詞(30 步 / CFG 4 / er_sde)。角色 LoRA 的版本裡,人物換成對應角色,服裝和場景不變。

### 6.3 對比圖

**① MOSS + leeai_renqi(原樣圖,本文主角)**

<img src="../assets/senpai-moss-lora.jpg" alt="MOSS + leeai LoRA 學姐" width="832" height="1216" loading="lazy" decoding="async">

**② MOSS 無 LoRA**

<img src="../assets/senpai-moss-base.jpg" alt="MOSS 無 LoRA 學姐" width="832" height="1216" loading="lazy" decoding="async">

**③ Anima 無 LoRA**

<img src="../assets/senpai-anima-base.jpg" alt="Anima 無 LoRA 學姐" width="832" height="1216" loading="lazy" decoding="async">

**④ Anima + bantan 太妃糖畫風 LoRA(0.95)**

<img src="../assets/senpai-bantan.jpg" alt="Anima + bantan 學姐" width="832" height="1216" loading="lazy" decoding="async">

**⑤ Anima + su_qinghan(1.0)**

<img src="../assets/senpai-su.jpg" alt="Anima + 蘇清寒 學姐" width="832" height="1216" loading="lazy" decoding="async">

**⑥ Anima + mu_ningxue(1.0)**

<img src="../assets/senpai-mu.jpg" alt="Anima + 穆寧雪 學姐" width="832" height="1216" loading="lazy" decoding="async">

### 6.4 結論

- **leeai LoRA 的作用一目了然**(① vs ②):沒有它,MOSS 是扁平乾淨的動畫風;掛上後被拉向寫實厚重 —— 寫實味來自 LoRA,不是底座
- **底座起點不同**(② vs ③):Anima 裸底座就更成熟、更厚塗精緻,這類題材起點更高
- **bantan 是純畫風 LoRA**(④):人不換、質感全換 —— 油亮、霧氣、暗調,畫風位移最大
- **角色 LoRA 侵入性有別**(⑤ vs ⑥):蘇清寒版換了人但服裝場景守得住;穆寧雪版最「霸道」,連日常毛衣都被它的數據集畫風拽成滑肩低胸 —— 同樣 1.0 強度,數據集風格越強勢,越會改寫提示詞

一句話:**要日常乾淨選 Anima 裸底座或蘇清寒版,要質感選 bantan,要角色味最濃選穆寧雪版,leeai 則是唯一往寫實方向走的。**

## 7. 續篇二:同構圖對照組(蘇清寒 vs 穆寧雪)

六方對比裡換的是服裝和場景,這一組更「實驗室」:**同一底座(Anima-Base)、同一構圖、同一 seed,只換 LoRA**。兩組構圖都來自外部參考圖的安全化改編(只保留鏡頭與場景,著裝完整)。

### 7.1 組 A:紅榻組(正面端坐 · 紅幕布)

**穆寧雪版(seed 8)**

<img src="../assets/ref-chaise-mu.jpg" alt="穆寧雪 紅榻版" width="832" height="1216" loading="lazy" decoding="async">

**蘇清寒版(最終 seed 18)**

<img src="../assets/ref-chaise-su.jpg" alt="蘇清寒 紅榻版" width="832" height="1216" loading="lazy" decoding="async">

構圖幾乎 1:1,細節卻全是各自的:蘇版臉更清楚、眼睛沒被腮紅吃掉,氣質清冷端莊,絲帶從藍變青綠、黑絲玫瑰紋變成白色玫瑰長襪;代價是裙擺沒生成出來、腿部露出較多。穆版走魅惑路線,藍絲帶保留,裙裝完整度更好。還有一個共同插曲:兩版在 seed 8 都翻過車——裙身被資料集畫風拉成兩條布帶、胸口裸露,最後靠強化著裝提示詞加換 seed 才修復。

### 7.2 組 B:俯拍床組(俯拍趴臥 · 同 seed 21)

**穆寧雪版**

<img src="../assets/ref-bed-mu.jpg" alt="穆寧雪 俯拍版" width="832" height="1216" loading="lazy" decoding="async">

**蘇清寒版**

<img src="../assets/ref-bed-su.jpg" alt="蘇清寒 俯拍版" width="832" height="1216" loading="lazy" decoding="async">

蘇版把整個環境中式化了:雕花床頭、中式格柵宮燈(穆版是西式床頭燈),雙腿向後翹起(穆版是直腿趴臥);紫色系(額記 / 唇 / 甲)識別度高,臉也更清楚。代價仍在服裝:蘇版裙身更短更貼體,穆版的裙裝完整度更好。

### 7.3 結論

同底座、同構圖、同 seed,換掉角色 LoRA,變的**不只是臉**:環境風格、服裝完整度、整套配色系統都會跟著變。強度 1.0 時,資料集風格對提示詞的侵蝕是實打實的——連「穿什麼」這種明確指令都會被改寫,這與第 6 節穆寧雪版毛衣滑肩是同一個現象。想要可控的出圖,強度、服裝提示詞的權重和 seed 都要留出試錯餘量。

## 8. 結論

把全文的實測結果收束起來,可以得到四條結論:

- **小數據、輕補丁即可完成角色定制**:196–238 張圖、rank 32、約 2000 步、半小時內,就能訓出可用的角色 LoRA;成品約 102–155 MB,只有底座體積的約 1/175–1/41(圖 1),儲存、分發與回滾的成本都很低。
- **最佳 epoch 由學習率決定,必須逐個驗證**:學習率 1e-4 時首個 epoch 最好、其後結構持續崩壞;2e-5 時末 epoch 最好(圖 4)。可靠的做法是每個 epoch 都留檢查點,再用同一提示詞、同一 seed 橫向選優。
- **角色 LoRA 的改寫範圍超出角色本身**:強度 1.0 時,服裝、環境與配色都會被資料集風格改寫(第 6、7 節)。可控出圖的前提,是給強度、提示詞權重與 seed 留出試錯餘量。
- **底座按任務與許可選擇**:寫實與通用題材、或在意商用許可時選 MOSS-Image(Apache-2.0);動漫題材、追求出圖速度與低成本時選 Anima,但須注意其非商業許可(表 2)。

本文的侷限同樣明確:三次訓練並未做系統的超參數對照,epoch 質量為定性目檢,結論只適用於「小數據集 + 角色/畫風 LoRA」這一設定。後續改進方向——過濾資料集中的結構畸變樣本、逐圖精細標註、系統的學習率對照實驗——將另文記錄。

## 參考文獻 / 尾注

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> 模型卡. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> 模型卡. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (訪問於 2026-12-07)</p>
