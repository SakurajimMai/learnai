---
layout: default
title: LoRA 訓練實錄
description: 2026 年 12 月 7 日在 Colab G4 上完成的三次 LoRA 訓練實錄：MOSS-Image 寫實向角色 LoRA 與兩個 Anima 動漫角色 LoRA，含原理、參數、驗證結論與踩坑記錄。
article: true
author: Brooks
redirect_from:
  - /zh-Hant/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: AI 生圖
---

# LoRA 訓練實錄

<div class="abstract-box">
  <p><strong>摘要：</strong>本文記錄了 2026 年 12 月 7 日在 Google Colab G4 上完成的三次 LoRA 訓練：一次基於 MOSS-Image 底座訓練寫實向角色 LoRA，另兩次在 Anima 底座上並發訓練動漫角色 LoRA。三次訓練統一採用 rank 32、資料集規模 196–238 張、總步數 1,960–2,380 步、單次牆鐘耗時約 24.4–33.0 分鐘，產物檔案體積約 102–155 MB。驗證結果表明：最佳檢查點（checkpoint）所處輪次主要由學習率決定——在 1e-4 下，採樣區間內最早的 epoch-1（第 2 輪末）表現最佳，其後人體結構隨訓練推進持續退化；而在 2e-5 下，最終的 epoch-4（第 5 輪末）最佳。同時，角色 LoRA 在強度 1.0 下會系統性改寫提示詞所指定的服裝與環境。上述結果說明，在小資料集角色定製任務中，LoRA 能夠以底座百分之一量級的儲存代價實現可逆且易於分發的適配能力。</p>
  <p><strong>關鍵詞：</strong>LoRA；擴散模型；MOSS-Image；Anima；微調</p>
</div>

## 1. LoRA 原理、作用與適用定位

### 1.1 基本原理：凍結原權重，學習低秩增量

LoRA（Low-Rank Adaptation，低秩適配）由 Hu 等人於 2021 年提出 <sup><a href="#ref-1">[1]</a></sup>。全量微調大參數模型需要更新全部權重，不僅訓練開銷大，產物體積也與完整底座相當。LoRA 基於如下觀察：**適配下游任務所需的權重增量 <span>&#92;(&#92;Delta W&#92;)</span> 本身具有低秩結構**，因此可用兩個小矩陣的乘積近似：

- 原權重 <span>&#92;(W&#92;)</span> 保持**凍結**，訓練中不更新
- 在 <span>&#92;(W&#92;)</span> 旁並聯低秩支路 <span>&#92;(&#92;Delta W = BA&#92;)</span>：矩陣 <span>&#92;(A&#92;)</span> 先將輸入特徵降至維度 <span>&#92;(r&#92;)</span>（即 rank），矩陣 <span>&#92;(B&#92;)</span> 再將其投影回原維度，其中 <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>（本文三次訓練統一取 <span>&#92;(r = 32&#92;)</span>）
- 訓練過程僅更新 <span>&#92;(A&#92;)</span> 與 <span>&#92;(B&#92;)</span>；有效權重為 <span>&#92;(W + (&#92;alpha / r)&#92;,&#92;Delta W&#92;)</span>，其中 <span>&#92;(&#92;alpha&#92;)</span> 為縮放係數
- 推理裝載有兩種方式：將增量**合併**回 <span>&#92;(W&#92;)</span>（不引入額外推理延遲），或作為獨立補丁檔案**旁掛**，透過 strength 即時調節強度並隨時卸載——圖像生成工作流普遍採用後者

低秩分解可寫為式 (1)（其中 <span>&#92;(d&#92;)</span>、<span>&#92;(k&#92;)</span> 為原權重矩陣維度，<span>&#92;(r&#92;)</span> 為 LoRA 的秩）：

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

帶 LoRA 支路的單層前向傳播如式 (2) 所示——<span>&#92;(x&#92;)</span> 為該層輸入，<span>&#92;(h&#92;)</span> 為輸出，係數 <span>&#92;(&#92;alpha / r&#92;)</span> 正是推理階段調節 strength 的數學來源：

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

由式 (1) 中的矩陣維度可知，全量微調更新的參數量與 LoRA 訓練的參數量分別為式 (3) 左右兩邊：

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

取一個示例算術以建立量級直觀：若令 <span>&#92;(d = k = 1024&#92;)</span>、<span>&#92;(r = 32&#92;)</span>，由式 (3) 可得 LoRA 參數量約為全量的 6.25%。需要說明，該數值僅為**示例算術**，不代表本文所測模型的實際張量維度；實際模型與補丁的體量差異以交付檔案實測體積為準（圖 1）。

推理時若將增量合併回原權重，等效權重 <span>&#92;(W'&#92;)</span> 如式 (4) 所示，其張量形狀與原權重一致且無額外前向延遲；若採用旁掛模式，則可保留即時縮放與熱卸載的靈活性，本文的出圖工作流均使用旁掛模式：

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

簡而言之，底座模型相當於畫師本人，LoRA 則是遞交給他的一份參考設定集——不替換畫師主體，只增量補充特定設定。

### 1.2 應用類別與推理強度控制

LoRA 學到的特徵分布取決於訓練資料集的構成。本文涉及的實例涵蓋圖像生成中兩類最典型的用途：

- **角色 LoRA**：使用同一角色的系列圖片訓練，將人物外貌特徵壓縮進低秩權重。本文自訓的三個模型均屬此類：`leeai_renqi`（MOSS，寫實向）、`su_qinghan`（蘇清寒）與 `mu_ningxue`（穆寧雪）。推理時在提示詞中加入訓練標註統一的**觸發詞**（例如 `su_qinghan`），即可喚醒對應角色特徵
- **畫風 LoRA**：將訓練集替換為具有同一視覺質感的作品，模型學習的是渲染風格本身。本文引入的外部對照為 bantan 的 taffy 畫風 LoRA：將其旁掛到 Anima 底座上時，人物主體、服裝與構圖保持穩定，僅畫面質感切換為油亮厚塗風格（見第 6.3 節圖 7(d)）

**strength（強度）** 是推理階段控制 <span>&#92;(&#92;Delta W&#92;)</span> 貢獻比例的核心超參數。強度過低時角色或畫風難以顯現，過高則會壓制提示詞中的其他約束。本文實測表明：`mu_ningxue` LoRA 在強度 1.0 下會將日常針織毛衣改寫為滑肩低胸款式（圖 7(f)），在同構圖對照實驗中甚至將裙裝簡化為布帶（第 7.1 節）。bantan 畫風 LoRA 的推薦強度區間為 0.95–1.0，本文對比實驗取 0.95。

### 1.3 與全量微調的對比

全量微調與 LoRA 的工程特性對比見表 1。

<p class="table-caption">表 1 全量微調與 LoRA 的工程對比</p>

| 對比維度 | 全量微調 | LoRA |
|---|---|---|
| 可訓練參數 | 底座全部權重（數十億級） | 僅 <span>&#92;(A&#92;)</span>、<span>&#92;(B&#92;)</span> 兩組低秩矩陣 |
| 產物大小（本文實測） | 等同整個底座：Anima 4.18 GB、MOSS 27.23 GB | Anima 版約 102 MB（約 98 MiB）、MOSS 版約 155 MB（見表 5） |
| 訓練資料規模 | 通常需要更大規模資料 | 本文 196–238 張即可得到可用的角色 LoRA |
| 對底座的影響 | 存在災難性遺忘風險：習得新特徵時可能破壞舊能力 | 原權重完全凍結，卸載 LoRA 即恢復原始輸出 |
| 分發與組合性 | 每個衍生模型均需獨立儲存完整權重 | 體積輕便易分發（如 Civitai 生態），且支援多 LoRA 疊加 |

如表 1 所示，LoRA 的核心優勢並非「擬合上限更高」，而是**低成本、可逆且易於分發**——這也是其成為圖像生成社群主流微調方案的原因。

兩者在儲存體積上的量級差距如圖 1 所示：LoRA 產物與底座模型之間相差約兩到三個數量級。

<figure>
  <img src="../assets/fig-size-zh-Hant.svg" alt="LoRA 成品體積與底座體積對比長條圖（對數刻度）">
  <figcaption>圖 1 LoRA 成品體積與底座體積的對比（本文實測）。縱軸採用對數刻度（兩組數值相差約 41–175 倍，線性刻度下 LoRA 柱體幾乎不可見），柱頂標註十進位實測值：MOSS-Image 底座約為其 LoRA 的 ×175（27.23 GB ÷ 155 MB），Anima 底座約為 ×41（4.18 GB ÷ 102 MB）。</figcaption>
</figure>

## 2. 通用訓練流程

在圖像擴散模型上訓練角色或畫風 LoRA 的標準流程可分為七步：

1. **準備資料集**：收集目標角色或風格圖片（數十至數百張），畫面品質與主體一致性優先於數量
2. **編寫標註（caption）**：為每張圖片配置文字描述並統一嵌入觸發詞；既可採用統一模板標註，也可逐圖細化描述（逐圖細標對姿勢、服裝解耦更準確）
3. **選擇訓練底座**：應在**原始 Base 模型**上訓練，避免基於蒸餾版或 SFT 微調版（如 Turbo、Aesthetic）繼續訓練；常規設定下凍結文字編碼器，僅訓練 DiT 主幹
4. **設定關鍵超參數**：重點配置 rank、學習率（lr）、訓練輪次（epoch）與資料集重複次數（repeat）
5. **執行訓練**：按每個 epoch 儲存一次檢查點（checkpoint）
6. **控制變數選優**：使用**完全相同的提示詞與隨機種子（seed）**，橫向生成無 LoRA 基線、各 epoch 檢查點與不同推理強度的對照圖並擇優——末輪並非必然最優，高學習率下過擬合現象常見
7. **格式校驗與交付**：確認輸出權重鍵名相容目標推理端並匯出標準 `.safetensors` 檔案

## 3. 實驗底座對比：MOSS-Image 與 Anima

本文三次訓練分別基於 **MOSS-Image** 與 **Anima** 兩個架構、定位與生態許可截然不同的底座模型，主要規格見表 2。

<p class="table-caption">表 2 MOSS-Image 與 Anima 底座對比</p>

| 維度 | MOSS-Image | Anima |
|---|---|---|
| 發布方 | OpenMOSS 團隊 <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs 與 Comfy Org 聯合推出 <sup><a href="#ref-2">[2]</a></sup> |
| 模型架構 | 約 5B 單流 DiT + Qwen3.5-9B 文字編碼器 + FLUX.2 小型 VAE | 2B（衍生自 NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup>）+ Qwen3-0.6B 編碼器 + Qwen Image VAE |
| 適用定位 | 通用文生圖：支援自然語言長文字渲染，支援 JSON 結構化版面佈局 | 動漫與插畫專用：主要支援 Danbooru 風格標籤體系，並相容自然語言 |
| 底座體積 | Base 版 27.23 GB | Base 版 4.18 GB（單檔案，ComfyUI 原生支援） |
| 開源許可 | 權重與程式碼均採用 Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone 非商用許可：模型權重限非商業用途，**生成圖像可商用** <sup><a href="#ref-2">[2]</a></sup> |
| 版本分工 | Base 用於 LoRA 訓練，SFT 用於推理出圖 | Base 用於 LoRA 訓練，Aesthetic / Turbo 用於推理出圖 |

在實際訓練與部署過程中，兩個底座在以下四點表現出顯著差異（本文實測與官方文件核對）：

- **學習率敏感度差異顯著**：MOSS 訓練採用 1e-4，而 Anima 官方範例建議 rank 32 從 2e-5 起步 <sup><a href="#ref-2">[2]</a></sup>。兩者的過擬合行為也呈反向走勢——MOSS 在 1e-4 下隨輪次推進過擬合崩壞（採樣區間內 `epoch-1` 最佳），Anima 在 2e-5 下末輪（`epoch-4`）品質最佳
- **共同訓練策略**：兩者均需在 **Base** 權重上凍結文字編碼器、僅訓練 DiT；DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> 均提供官方訓練腳本
- **權重鍵名相容性差異**：MOSS 訓練出的 LoRA 產物可直接用於推理；經 DiffSynth 訓練的 Anima LoRA 輸出為 PEFT 鍵名格式，ComfyUI 無法直接識別，需轉換為 kohya 格式（見第 6.1 節）
- **Anima 的 LLM adapter 約束**：官方明確提醒勿單獨訓練其 LLM adapter（在 diffusion-pipe 中對應 `llm_adapter_lr=0`）<sup><a href="#ref-2">[2]</a></sup>，因其對成圖分布影響劇烈，極易破壞底座先驗

在推理端，Anima 兩個出圖分支的實測耗時差異同樣顯著（圖 2）：在 832×1216 解析度下，經 10 步蒸餾的 Turbo 版本較 30 步的 Aesthetic 版本快約 2.6 倍。

<figure>
  <img src="../assets/fig-speed-zh-Hant.svg" alt="Anima Turbo 與 Aesthetic 兩個出圖版本的實測生成耗時水平長條圖">
  <figcaption>圖 2 Anima 兩個出圖版本的實測生成耗時（832×1216，Colab G4，ComfyUI 服務端執行時間）：Turbo v1.2（10 步）為 1.79 秒，Aesthetic v1.1（30 步）為 4.64 秒。</figcaption>
</figure>

## 4. MOSS-Image 寫實角色 LoRA 訓練實錄

本節完整記錄 MOSS-Image 底座上 `leeai_renqi` LoRA 的實驗環境（見表 3）、訓練超參數（見表 4）與最終交付產物（見表 5）。

### 4.1 實驗環境與工具鏈

<p class="table-caption">表 3 MOSS-Image LoRA 訓練環境</p>

| 項目 | 配置詳情 |
|---|---|
| 雲 GPU 實例 | Google Colab G4 工作階段（按量計費 12.35 units/小時） |
| GPU 型號與顯存 | NVIDIA RTX PRO 6000 Blackwell，96 GB VRAM |
| CPU / 記憶體 / 磁碟 | AMD EPYC 9B45 48 核 / 約 177 GB RAM / 253 GB 磁碟 |
| 訓練框架 | DiffSynth-Studio（安裝於獨立 Python venv） |
| 底座模型 | OpenMOSS-Team/MOSS-Image-Base（27.23 GB） |
| 排程方式 | 本地 `colab` CLI 遠端執行 |

### 4.2 資料集與標註

- **資料來源**：畫集 [LeeAi]《人妻實化 #1》，共 **214 張**直向構圖圖像（壓縮包體量約 79 MB）
- **統一標註文字**：每張訓練圖均使用同一描述：
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- **觸發詞**：`leeai_renqi`
- **訓練解析度**：啟用動態解析度分桶，單圖像素上限約 100 萬像素

### 4.3 訓練超參數與產物

<p class="table-caption">表 4 MOSS-Image LoRA 訓練參數與實測結果</p>

| 參數 | 配置或實測值 |
|---|---|
| LoRA rank | 32 |
| 學習率 | 1e-4 |
| 可訓練模組 | 僅 DiT 主幹，文字編碼器凍結 |
| 資料集 repeat | 2 |
| 訓練輪次（Epochs） | 5 |
| 總最佳化步數 | 214 × 2 × 5 = **2,140 步** |
| 平均吞吐 | 約 1.08 it/s |
| 實際牆鐘耗時 | 約 **33.0 分鐘**（含 16 張小樣本冒煙測試約 1 分鐘） |
| 產出檢查點 | `epoch-0` 至 `epoch-4` 共 5 個檔案，單檔案約 155.4 MB |

### 4.4 驗證與檢查點選優

使用相同提示詞與固定隨機種子，對 `epoch-1`、`epoch-2`、`epoch-3`（強度 1.0）及 `epoch-4`（強度 0.7）進行了橫向對比：

- **隨輪次推進，人體結構畸變持續加重**：`epoch-2` 已出現可察覺的比例失真，`epoch-3` 結構破損最為嚴重
- **降強度無法消除已固化的結構缺陷**：將 `epoch-4` 的推理強度下調至 0.7 後，肢體與解剖結構仍未恢復，表明畸變已被寫入低秩權重而非單純強度過高所致
- **選優結論**：在採樣評估的檢查點中，**`epoch-1`（第 2 輪末）最為乾淨、人體結構最合理**，最終選定為交付版本

### 4.5 侷限性與 v2 改進方案

- **根本原因**：訓練資料源本身為 AI 生成圖，其中已包含較多誇張或失真的人體比例，導致 LoRA 在擬合畫風的同時吸收了錯誤的人體先驗——資料品質上限直接約束了模型上限
- **殘餘缺陷**：即便選用 `epoch-1`，在全身構圖提示詞下仍偶發不合理的人體解剖細節
- **v2 迭代方案（按預期收益排序）**：
  1. 按人體解剖合理性**清洗資料集**，剔除嚴重畸變樣本
  2. 將統一模板標註替換為**逐圖精細標註**（顯式區分姿勢、服裝與背景，抑制特徵耦合）
  3. 採用**更溫和的訓練排程**（減少總步數或降低學習率）

### 4.6 交付產物

<p class="table-caption">表 5 交付產物規格（leeai_renqi LoRA）</p>

| 項目 | 內容 |
|---|---|
| 交付檔名 | `leeai_renqi_moss_lora.safetensors`（對應 `epoch-1`） |
| 檔案大小 | 155,380,424 位元組（約 155 MB） |
| SHA-256 校驗碼 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| 觸發詞 | `leeai_renqi` |
| 推薦推理參數 | 強度 1.0、50 步、CFG 3.0（MOSS 官方推薦設定） |
| 發布目標 | civitai.red（底座分類選擇 **MOSS Image**；Trained words 僅填寫 `leeai_renqi`） |

## 5. 復現注意事項與問題排查

1. **DiffSynth 載入本地 MOSS 多分片權重**：`--model_paths` 必須傳入**巢狀列表**——transformer 的 3 個分片為一個列表、text encoder 的 4 個分片為一個列表、VAE 為單檔案路徑；直接傳入目錄路徑或扁平檔案列表會導致模型類型辨識失敗
2. **transformers 5.26 介面相容修復**：需將 `moss_image_text_encoder.py` 中的 `compute_default_rope_parameters(self.config, None)` 修改為 `compute_default_rope_parameters(self.config)`，否則會因多餘位置參數報錯
3. **Colab venv 缺少 pip**：可直接呼叫環境預裝的 `uv`，執行 `uv pip install --python <venv>/bin/python -e .` 完成相依套件安裝
4. **Colab GPU 閒置回收機制**：申請到高算力工作階段後若長時間閒置，工作階段會被系統回收且仍可能按時長計費，取得實例後應立即啟動訓練腳本

## 6. Anima 雙角色 LoRA 訓練與六方生成對比

### 6.1 並發訓練配置與選優

在同日後續實驗中，將訓練底座切換為 **Anima-Base v1.0**（採用 DiffSynth 官方 Anima 訓練範例，推理端使用 ComfyUI），在同一台 Colab G4 實例上**並發執行兩個角色 LoRA 訓練**（實測雙進程峰值顯存共佔用 38 / 96 GB），訓練概要見表 6。

<p class="table-caption">表 6 兩個 Anima 角色 LoRA 的並發訓練概要</p>

| LoRA 名稱 | 資料集與處理 | 訓練配置 | 步數 / 牆鐘耗時 | 選優結論 |
|---|---|---|---|---|
| `su_qinghan`（蘇清寒） | [XXAO]《清冷師尊 - 蘇清寒》196 張（剔除帶標題文字的封面） | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1,960 步 / 約 24.4 分鐘（1,463 秒） | **epoch-4 最優** |
| `mu_ningxue`（穆寧雪） | [半糖小菲豬]《契約獸穆寧雪》238 張全量 | 同上 | 2,380 步 / 約 27.0 分鐘（約 1,620 秒） | **epoch-4 最優** |

與 MOSS 訓練的走勢相反：將學習率降至 2e-5 後，兩項 Anima 訓練在對比 `epoch-0` 與 `epoch-4` 時均為**最終檢查點 `epoch-4` 表現最好，未觀察到過擬合崩壞**。這表明「末輪是否最優」高度依賴學習率設定。此外需要注意一個格式相容性問題：DiffSynth 預設匯出 **PEFT 鍵名格式**，在 ComfyUI 中載入無效，必須先行轉換為 **kohya 格式**。

將三次訓練的資料量、總步數與耗時並列對比，可以直觀觀察整體訓練規模（圖 3）：三次任務的資料量、最佳化步數與耗時均處於同一量級，底座架構與學習率是區分收斂表現的關鍵變數。

<figure>
  <img src="../assets/fig-training-zh-Hant.svg" alt="三次 LoRA 訓練的資料量、總步數與耗時分組長條圖">
  <figcaption>圖 3 三次 LoRA 訓練的資料量、總步數與牆鐘耗時對比（本文實測）。三次任務均採用 rank 32、repeat 2、5 epochs；學習率方面 MOSS/leeai 為 1e-4，兩次 Anima 訓練為 2e-5。耗時為實際牆鐘時間（MOSS 含約 1 分鐘冒煙測試，兩次 Anima 為同卡並發運行）。</figcaption>
</figure>

圖 4 綜合展示了第 4.4 節與本節的檢查點選優結論——需要強調，該圖並非客觀指標測量曲線，而是基於相同提示詞與種子目檢得到的定性趨勢示意。

<figure>
  <img src="../assets/fig-epoch-zh-Hant.svg" alt="最佳 checkpoint 位置隨學習率變化的定性趨勢圖">
  <figcaption>圖 4 最佳 checkpoint 位置隨學習率變化的定性趨勢（定性評估，無測量刻度）。縱軸表示相同提示詞與固定 seed 下目檢得到的相對結構品質：MOSS（lr 1e-4）在採樣區間內的 epoch-1 最佳，隨後持續退化（epoch-4 以強度 0.7 評估，以空心圓標註，仍未恢復）；Anima（lr 2e-5）對 epoch-0 與 epoch-4 進行了評估（虛線連接未採樣區間），末輪 epoch-4 最佳。</figcaption>
</figure>

圖 5 與圖 6 補充記錄了三次訓練的吞吐率與 Anima 資料集的原始解析度構成。對於圖 5 的吞吐資料，由於 `su_qinghan` 與 `mu_ningxue` 在同一張 GPU 上並發訓練、共享計算資源，實測 `it/s` 僅可用於建立量級感，不能作為不同模型訓練效率的嚴格橫比依據。

<figure>
  <img src="../assets/fig-throughput-zh-Hant.svg" alt="三次訓練實測吞吐對比長條圖">
  <figcaption>圖 5 三次訓練的實測平均吞吐（it/s，本文實測）。MOSS/leeai 約 1.08 it/s（2,140 步 ÷ 約 33.0 分鐘）；蘇清寒約 1.34 it/s（1,960 步 ÷ 1,463 秒）；穆寧雪約 1.47 it/s（2,380 步 ÷ 約 1,620 秒）。兩組 Anima 任務並發共享單卡 GPU，算力相互制約。</figcaption>
</figure>

在資料集解析度分布方面（圖 6），蘇清寒資料集以 1328×1944 高解析度直圖為主，穆寧雪資料集則以 832×1216 為主，兩者的原始畫幅比例與像素分布存在明顯差異。

<figure>
  <img src="../assets/fig-resolution-zh-Hant.svg" alt="兩個 Anima 角色資料集的原始解析度分布統計圖">
  <figcaption>圖 6 兩個 Anima 角色訓練資料集的原始解析度分布（本文統計）。蘇清寒 n=196（剔除封面後），穆寧雪 n=238；橫軸為原始圖片像素尺寸，縱軸為對應圖片張數。</figcaption>
</figure>

### 6.2 對比實驗設定

為對比不同底座與 LoRA 的實際風格與侵入性，設計了統一的「學姐」測試場景：**圖書館背景、奶油色針織毛衣、格紋長裙、懷抱一摞書**，隨機種子統一固定為 `seed = 0`。推理參數遵循各自底座常用設定：MOSS 使用自然語言提示詞（50 步 / CFG 3.0），Anima 使用 Danbooru 標籤式提示詞（30 步 / CFG 4.0 / `er_sde` 採樣器）。在載入角色 LoRA 的組別中，將人物主體替換為對應角色觸發詞，同時保持服裝與環境描述不變。

### 6.3 六方生成結果

六組配置在統一場景下的生成結果如圖 7 所示（點擊任意子圖可查看原解析度圖片）。

<figure class="fig-compare">
  <div class="fig-grid cols-3">
    <div class="fig-panel">
      <a href="../assets/senpai-moss-lora.jpg"><img src="../assets/senpai-moss-lora.jpg" alt="圖 7(a) MOSS-Image 掛載 leeai_renqi LoRA 生成的圖書館人物"></a>
      <span class="fig-subcap">(a) MOSS + leeai_renqi (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-moss-base.jpg"><img src="../assets/senpai-moss-base.jpg" alt="圖 7(b) 無 LoRA 的 MOSS-Image 底座生成的圖書館人物"></a>
      <span class="fig-subcap">(b) MOSS 無 LoRA</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-anima-base.jpg"><img src="../assets/senpai-anima-base.jpg" alt="圖 7(c) 無 LoRA 的 Anima 底座生成的圖書館人物"></a>
      <span class="fig-subcap">(c) Anima 無 LoRA</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-bantan.jpg"><img src="../assets/senpai-bantan.jpg" alt="圖 7(d) Anima 掛載 bantan 畫風 LoRA（0.95）生成的圖書館人物"></a>
      <span class="fig-subcap">(d) Anima + bantan (0.95)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-su.jpg"><img src="../assets/senpai-su.jpg" alt="圖 7(e) Anima 掛載蘇清寒 LoRA（1.0）生成的圖書館人物"></a>
      <span class="fig-subcap">(e) Anima + su_qinghan (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-mu.jpg"><img src="../assets/senpai-mu.jpg" alt="圖 7(f) Anima 掛載穆寧雪 LoRA（1.0）生成的圖書館人物"></a>
      <span class="fig-subcap">(f) Anima + mu_ningxue (1.0)</span>
    </div>
  </div>
  <figcaption>圖 7 同一「學姐」主題場景下的六方定性對比（<code>seed = 0</code>）。MOSS 組使用自然語言提示詞（50 步，CFG 3.0），Anima 組使用標籤提示詞（30 步，CFG 4.0，<code>er_sde</code>）。</figcaption>
</figure>

### 6.4 對比分析

結合圖 7 的六個輸出，可得出四項定性觀察：

- **寫實質感由 `leeai_renqi` 補丁引入**（圖 7(a) vs 圖 7(b)）：無 LoRA 時，MOSS 底座呈扁平乾淨的動畫平塗風格；掛載 `leeai_renqi` 後，光影與肌膚質感顯著轉向厚重寫實，說明寫實化遷移源自 LoRA 資料集本身
- **動漫底座起始基線不同**（圖 7(b) vs 圖 7(c)）：在同樣不載入 LoRA 時，Anima 底座在人物立體感與厚塗完成度上更成熟，在插畫類題材上起點更高
- **純畫風 LoRA 的質感遷移**（圖 7(d) vs 圖 7(c)）：掛載 `bantan` 畫風 LoRA（0.95）後，人物構圖與服裝語義保持穩定，而光影對比、表面高光與暗調霧氣發生整體遷移，畫風位移幅度在六組中最大
- **角色 LoRA 對提示詞的侵入性差異**（圖 7(e) vs 圖 7(f)）：同為 1.0 強度下，`su_qinghan` 在替換人物外貌的同時較好保留了針織毛衣與場景設定；`mu_ningxue` 則表現出更強的風格侵入性，將提示詞中的日常毛衣改寫為滑肩低胸款式。訓練資料集本身視覺風格越集中、越強勢，高強度下對非角色類提示詞的覆蓋效應越明顯

綜合以上觀察：若追求乾淨日常的插畫風格，可直接選用 Anima 裸底座或 `su_qinghan`；若需強化特定厚塗光影質感，宜選用畫風補丁 `bantan`；若追求最強角色辨識度，則需警惕如 `mu_ningxue` 在高強度下的服裝偏移；而在寫實方向上，`leeai_renqi` 是本組唯一向照片級質感收斂的方案。

## 7. 同構圖受控對照實驗（蘇清寒 vs 穆寧雪）

第 6 節橫跨了兩種底座與兩套提示詞體系；為剝離底座與構圖差異，本節在**同一底座（Anima-Base）與相同構圖提示詞**下對兩個自訓角色 LoRA 進行受控對照。兩組構圖均基於外部參考圖進行合規化改編（保留機位與場景結構，要求著裝完整）。其中組 B 嚴格保持同一隨機種子（`seed = 21`）；組 A 初始同在 `seed = 8` 下測試（兩版均出現服裝退化現象），經調整後以 `mu_ningxue`（`seed = 8`）與強化服裝提示詞並切換種子的 `su_qinghan`（`seed = 18`）構成成對比較。

### 7.1 組 A：紅榻正面端坐

紅榻正面端坐場景的對照結果如圖 8 所示。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-chaise-mu.jpg"><img src="../assets/ref-chaise-mu.jpg" alt="圖 8(a) 穆寧雪 LoRA 在紅榻正面端坐構圖下的生成結果（seed 8）"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 8)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-chaise-su.jpg"><img src="../assets/ref-chaise-su.jpg" alt="圖 8(b) 蘇清寒 LoRA 在紅榻正面端坐構圖下的生成結果（seed 18）"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 18)</span>
    </div>
  </div>
  <figcaption>圖 8 組 A（紅榻正面端坐、紅幕布背景）對照結果。兩圖基於同一基礎構圖提示詞與 Anima-Base 底座生成；<code>su_qinghan</code> 在 <code>seed = 8</code> 發生著裝崩壞後，經強化服裝權重並切換至 <code>seed = 18</code> 修復。</figcaption>
</figure>

從圖 8 可見，兩者構圖框架高度接近，但人物表現與局部細節各自向訓練集先驗收斂：`su_qinghan` 面部輪廓更清晰、眼部未受高腮紅面積遮擋，氣質偏清冷，絲帶顏色由藍轉為青綠，黑絲玫瑰紋變為白色玫瑰長襪，但裙擺生成不完整、腿部露出偏多；`mu_ningxue` 保留了藍色絲帶且裙裝完整度較高。值得注意的是，兩版初始同在 `seed = 8` 下測試時均出現了裙身被資料集風格拉成布帶、胸口暴露的失效案例，最終依靠提高著裝提示詞權重與切換種子才得以修復。

### 7.2 組 B：俯拍床組

在嚴格固定 `seed = 21` 的俯拍趴臥場景中，環境與服裝的系統性偏移更為明顯，結果如圖 9 所示。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-bed-mu.jpg"><img src="../assets/ref-bed-mu.jpg" alt="圖 9(a) 穆寧雪 LoRA 在俯拍床組同 seed 21 下的生成結果"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 21)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-bed-su.jpg"><img src="../assets/ref-bed-su.jpg" alt="圖 9(b) 蘇清寒 LoRA 在俯拍床組同 seed 21 下的生成結果"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 21)</span>
    </div>
  </div>
  <figcaption>圖 9 組 B（俯拍趴臥構圖，嚴格固定 <code>seed = 21</code>）對照結果。除角色 LoRA 外，底座、構圖提示詞與隨機種子均完全一致。</figcaption>
</figure>

如圖 9 所示，僅替換 LoRA 即引發了整套場景與姿態的重構：`su_qinghan` 將環境整體中式化——出現雕花木質床頭與中式格柵宮燈（`mu_ningxue` 為西式床頭燈），雙腿姿態變為向後翹起（`mu_ningxue` 為直腿趴臥），且額間印記、唇色與美甲統一為高識別度紫色系、面部更清晰；其代價同樣在於服裝收斂偏短偏緊，而 `mu_ningxue` 在該構圖下保留了更高的裙裝完整度。

### 7.3 對照結論

同底座、同構圖與同種子的對照表明，切換角色 LoRA 改變的**遠不止面部身分**：背景建築風格、服裝完整度乃至整體配色系統都會隨訓練資料集先驗同步漂移。在強度 1.0 下，角色 LoRA 對提示詞中「穿著與環境」指令的改寫效應真實存在（與圖 7(f) 穆寧雪毛衣滑肩現象一致）。因此，實際出圖時應在推理強度、服裝提示詞權重與隨機種子三方面預留調優空間。

## 8. 結論

綜合本文三次訓練實驗與多組對比測試，可以得出四項結論：

- **小資料集與低秩補丁足以完成角色定製**：在 196–238 張樣本、rank 32、約 2,000 步與半小時以內的訓練預算下即可產出可用的角色 LoRA；交付體積約 102–155 MB，僅為底座體積的約 1/175–1/41（圖 1），儲存、分發與回滾成本極低
- **最佳檢查點高度依賴學習率，須逐輪驗證選優**：學習率 1e-4 下採樣區間內最早的 `epoch-1` 最佳、隨後解剖結構持續退化；學習率 2e-5 下則末輪 `epoch-4` 最佳（圖 4）。可靠工程實踐是逐輪儲存檢查點，並在相同提示詞與種子下橫向選優
- **高強度下角色 LoRA 會跨維度改寫畫面語義**：強度 1.0 時，服裝樣式、環境陳設與配色體系均可能被訓練集風格覆蓋（圖 7–圖 9），可控生成需要為強度、提示詞權重與隨機種子留出調參餘量
- **底座選型取決於題材與商用許可**：追求寫實與通用場景、或需完整 Apache-2.0 商用許可時選擇 MOSS-Image；側重動漫插畫、推理速度與訓練低成本時選擇 Anima，但需遵守其非商業模型許可約束（表 2）

本文結論的適用範圍亦有明確邊界：三次實驗並未對學習率與網路秩展開正交超參數網格搜尋，各輪次品質判斷以定性目檢為依據，結論僅適用於「百張級小資料集 + 角色/畫風 LoRA」設定。過濾資料集中的結構畸變樣本、逐圖精細標註及系統性的學習率消融對比將作為後續工作推進。

## 參考文獻 / 尾注

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> 模型卡. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> 模型卡. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (訪問於 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (訪問於 2026-12-07)</p>
