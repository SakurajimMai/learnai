---
layout: default
title: LoRA 学習記録
description: 2026年12月7日に Colab G4 で行った3回の LoRA 学習の実録:MOSS-Image の写実系キャラクター LoRA と Anima のアニメキャラクター LoRA 2本。原理・パラメータ・検証結果・落とし穴を収録。
article: true
redirect_from:
  - /ja/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: 画像生成
---

他の言語:[简体中文](../zh-Hans/lora-training-record.md) · [繁體中文](../zh-Hant/lora-training-record.md) · [English](../en/lora-training-record.md)

# LoRA 学習記録

**要旨**:本記事は、2026 年 12 月 7 日に Google Colab G4 上で完了した 3 本の LoRA 学習の記録である。1 本は MOSS-Image をベースにした写実寄りのキャラクター LoRA、残る 2 本は Anima をベースに同時実行で学習したアニメキャラクター LoRA である。3 本とも rank 32、データ量 196〜238 枚、総ステップ数 1,960〜2,380、所要時間 24〜33 分、成果物は約 102〜155 MB であった。検証の結果、最良のチェックポイントがどの epoch に現れるかは主に学習率で決まること(1e-4 では最初の epoch が最良で、その後人体構造が崩れ続けたのに対し、2e-5 では最終 epoch が最良)、そして強度 1.0 のキャラクター LoRA はプロンプトで指定した服装や環境を体系的に書き換えることが分かった。小規模データセットによるキャラクター特化において、LoRA はベースモデルの百分の一程度の容量で、可逆かつ配布可能な適応能力を提供する。

**キーワード**:LoRA;拡散モデル;MOSS-Image;Anima;ファインチューニング

> 初めての本格的な LoRA 学習の記録:概念、流れ、そして Colab G4 上での今回の全パラメータ、検証結果、落とし穴まで。
> 学習日:2026-12-07 | 作成者:Brooks | ツールチェーン:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA とは:原理・役割・なぜ必要なのか

### 1.1 原理:元の重みを凍結し、低ランクな増分だけを学ぶ

LoRA(Low-Rank Adaptation、低ランク適応)は Hu らが 2021 年に提案した手法である <sup><a href="#ref-1">[1]</a></sup>。解こうとした問題は、フルファインチューニングがモデルの全重みを更新するため、学習コストが高く、成果物も巨大になることだった。LoRA の出発点は一つの観察である——**新しいタスクへの適応に必要な重みの変化 ΔW 自体が「低ランク」であり**、二つの小さな行列の積で近似できる:

- 元の重み W は**凍結**され、更新されない
- W の横に分岐を並列に付ける:ΔW = B·A。A が次元を rank まで圧縮し、B が元に戻す。rank は元の行列の次元よりはるかに小さい(本記事の 3 本はいずれも rank 32、すなわち <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>)
- 学習で更新されるのは A と B だけ。有効な重みは W + (alpha / rank)·ΔW で、**alpha** はスケーリング係数
- 読み込み方は二通り:ΔW を W に**マージ**する(推論遅延が増えない)、あるいは独立ファイルとして**外付け**し、strength で实时調整・いつでも取り外せるようにする——画像生成のエコシステムでは後者が主流

以上の文章を数式で書くと、低ランク分解は式 (1) のようになる（d、k は元の重み行列の次元、r は LoRA のランク）:

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

LoRA 分岐を持つ 1 層の順伝播は式 (2) の通りである。x はその層の入力、h は出力で、α/r という係数こそが推論時の strength の数学的な由来である:

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

式 (2) からはパラメータ数の比較も得られる。フルファインチューニングが更新するパラメータ数と LoRA が学習するパラメータ数が、それぞれ式 (3) の両辺である:

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

具体的な数で見ると、d = k = 1024、r = 32 のとき、式 (3) から LoRA のパラメータ数は全体の約 6.25% となる。強調しておくが、これは桁感をつかむための**例示的な計算**であり、本記事のいずれのモデルの実際の次元ではない。実際のモデルの規模は成果物ファイルの容量（図 1）を参照されたい。

最後に、推論時に増分を元の重みにマージすると式 (4) の W′ が得られ、通常の重みと同形で推論遅延は増えない。マージせず外付けのままにすれば、strength のリアルタイム調整と着脱の自由度が残る。本記事の画像生成ワークフローは後者である:

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

一言で言えば、ベースモデルは「画家本人」、LoRA はその画家に渡す「設定資料集」である。人を替えず、設定だけを足す。

### 1.2 役割:キャラクター、画風、そして強度という一つのつまみ

LoRA が何を学ぶかは、与えるデータで決まる。本記事の実例は二大用途をちょうどカバーしている:

- **キャラクター LoRA**:同一キャラクターの画像を大量に学習させ、「この人がどう見えるか」をパッチに圧縮する。本記事の 3 本はいずれもこれ:`leeai_renqi`(MOSS、写実寄り)、`su_qinghan`(蘇清寒)、`mu_ningxue`(穆寧雪)。推論時に**トリガーワード**(学習時のキャプションに統一して入れた語、例:`su_qinghan`)をプロンプトに入れると、キャラクターを「呼び出せる」
- **画風 LoRA**:同じ質感の画像で学習させると、パッチが学ぶのは質感そのものになる。本記事の外部事例は bantan の taffy 画風 LoRA:Anima に付けると、人も服も場面も変わらず、艶のある厚塗りの質感だけが全て変わる(6 節の 6 者比較の図 ④ を参照)

**strength(強度)** は推論時で最も重要なつまみで、ΔW の寄与を比例的に拡大縮小する。低すぎればキャラも画風も出ず、高すぎればパッチがプロンプトを上書きする——本記事の実測では、穆寧雪 LoRA は強度 1.0 で日常のニットセーターを肩滑りの胸元が開いた服に書き換え(6 節)、同構図実験ではドレスを布切れ同然に変えた(7 節)。bantan 画風 LoRA の提示強度は 0.95〜1.0 で、本記事の比較図では 0.95 を使った。

### 1.3 なぜ必要か:フルファインチューニングとの比較

<p class="table-caption">表 1 フルファインチューニングと LoRA の比較</p>

| | フルファインチューニング | LoRA |
|---|---|---|
| 学習対象パラメータ | ベースの全重み(数十億) | A と B の小さな行列だけ |
| 成果物の大きさ(本記事の実測) | ベース一式そのもの:Anima 4.18 GB、MOSS 27.2 GB | Anima 版は約 98 MB、MOSS 版は約 155 MB |
| 学習データ量 | 通常ははるかに多い | 本記事では 196〜238 枚で実用的なキャラクター LoRA ができた |
| ベースへのダメージ | 破滅的忘却のリスク:新しいことを覚えて古いことを忘れる | 元の重みは凍結。LoRA を外せば元通り |
| 配布と組み合わせ | 1 モデル 1 巨大ファイル | 小さいので共有しやすく(Civitai には大きな LoRA エコシステムがある)、複数を重ねても使える |

表 1 に示すように、LoRA の位置づけは「より強い微調整」ではなく、**安く・可逆で・配布しやすい**微調整である。これが画像生成コミュニティの事実上の標準になった理由だ。

その差は図で見ると分かりやすい。図 1 のように、LoRA 成果物とベースモデルの間には 2〜3 桁の差がある。

<figure>
  <img src="../assets/fig-size-ja.svg" alt="LoRA 成果物とベースモデルの容量比較(対数スケール)" width="660" height="330" decoding="async">
  <figcaption>図 1 LoRA 成果物の容量とベースモデルの容量の比較(本記事の実測)。縦軸は対数スケールである。2 組の値の比は約 40〜175 倍で、線形スケールでは LoRA の棒がほぼ見えなくなるため対数刻度を採用し、棒の上に実測値を記した。 倍率で見ると、MOSS-Image のベースは LoRA の約 ×175（27.23 GB ÷ 155 MB）、Anima は約 ×41（4.18 GB ÷ 102 MB）である。</figcaption>
</figure>


## 2. 学習の流れ(一般的な手順)

1. **データセットを用意する**:対象のキャラクター/画風の画像を集める(数十〜数百枚)。量より質と一貫性が重要です
2. **キャプションを付ける**:各画像に説明文を付け、すべてにトリガーワードを含めます。統一キャプションでも構いませんが、画像ごとに書く方が正確です
3. **ベースを選ぶ**:蒸留/微調整版(SFT、Turbo など)ではなく、**素の Base 版**で学習します。テキストエンコーダーは凍結し、DiT のみを学習します
4. **パラメータを決める**:rank、学習率、エポック数(epoch)、繰り返し回数(repeat)が重要な4項目です
5. **学習する**:エポックごとにチェックポイントを保存します
6. **検証して選ぶ**:**同じプロンプト・同じ seed** で、LoRA なし / 各エポック / 異なる強度 の比較画像を生成し、最良のものを選びます。最後のエポックが最良とは限りません。過学習はよく起こります
7. **納品する**:最終版を標準の `.safetensors` として書き出し、Civitai などのプラットフォームで共有できます

## 3. 二つのベースモデル:MOSS-Image と Anima の違い

本記事の 3 本の LoRA は二つのベースモデルで学習されており、この二つは全く性格の異なるモデルである（表 2）:

<p class="table-caption">表 2 MOSS-Image と Anima の比較</p>

| 項目 | MOSS-Image | Anima |
|---|---|---|
| 出自 | OpenMOSS チーム <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs と Comfy Org の協力 <sup><a href="#ref-2">[2]</a></sup> |
| 構成 | 約 5B の単一ストリーム DiT + Qwen3.5-9B テキストエンコーダ + FLUX.2 小型 VAE | 2B。NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup> 派生 + Qwen3-0.6B エンコーダ + Qwen Image VAE |
| 位置づけ | 汎用テキスト画像生成:自然言語プロンプト、長文テキスト描画が強みで、JSON によるレイアウト制御も可能 | アニメ/イラスト専用:Danbooru 式タグ体系が中心で、自然言語にも対応 |
| ベースの大きさ | Base 版 27.23 GB | Base 版 4.18 GB(単一ファイル、ComfyUI がネイティブ対応) |
| ライセンス | 重みとコードは Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone の非商用ライセンス:モデル自体は非商用限定だが、**生成した画像は商用可** <sup><a href="#ref-2">[2]</a></sup> |
| バージョン分担 | Base で LoRA 学習、SFT で生成 | Base で LoRA 学習、Aesthetic / Turbo で生成 |

**学習の手触りの違い(本記事の実測)**:

- **学習率が桁違い**:MOSS は 1e-4、Anima の公式例は rank 32 で 2e-5 から始めることを推奨 <sup><a href="#ref-2">[2]</a></sup>。結果も正反対で、MOSS は 1e-4 では最終 epoch が過学習で崩壊し epoch-1 が最良、Anima は 2e-5 で最終 epoch(epoch-4)が最良だった
- **共通点**:どちらも **Base** で学習し、テキストエンコーダを凍結して DiT だけを学習する。DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> には両方とも公式の学習例がある
- **形式の落とし穴は片方だけ**:MOSS の LoRA 成果物はそのまま使えるが、Anima を DiffSynth で学習すると PEFT 形式のキー名で出力され、ComfyUI では読み込めないため kohya 形式への変換が必要(6 節参照)
- **Anima の公式注意**:LLM アダプタを単独で学習させないこと(diffusion-pipe では `llm_adapter_lr=0` に相当)<sup><a href="#ref-2">[2]</a></sup>——生成結果への影響が大きすぎて壊しやすいため


2 つの生成バージョンの実測速度の差も明瞭である(図 2)。同じ 832×1216 で、Turbo は 10 ステップの蒸留により約 2.6 倍の速度を得ている。

<figure>
  <img src="../assets/fig-speed-ja.svg" alt="Anima の 2 つの生成バージョンの実測生成時間" width="660" height="210" loading="lazy" decoding="async">
  <figcaption>図 2 Anima の 2 つの生成バージョンの実測生成時間(832×1216、Colab G4、ComfyUI のサーバ側実行時間):Turbo v1.2(10 ステップ)1.79 秒、Aesthetic v1.1(30 ステップ)4.64 秒。</figcaption>
</figure>

## 4. 今回の実録:MOSS-Image LoRA

本節では今回の学習の環境（表 3）、パラメータ（表 4）、納品物（表 5）を記録する。

### 4.1 環境

<p class="table-caption">表 3 今回の学習環境</p>

| 項目 | 内容 |
|---|---|
| クラウド GPU | Google Colab G4 セッション(従量課金 12.35 units/時間) |
| GPU | NVIDIA RTX PRO 6000 Blackwell、VRAM 96 GB |
| CPU / メモリ / ディスク | AMD EPYC 9B45 48コア / 約 177 GB / 253 GB |
| 学習フレームワーク | DiffSynth-Studio(専用 venv にインストール) |
| ベースモデル | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方法 | ローカルの `colab` CLI からリモート実行 |

### 4.2 データセット

- 元画集:[LeeAi]『人妻実化 #1』、**全214枚**の縦画像(約 79 MB)
- 統一キャプション(全画像共通):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- トリガーワード:**`leeai_renqi`**
- 学習解像度:動的解像度、上限は約100万画素

### 4.3 学習パラメータ

<p class="table-caption">表 4 MOSS-Image LoRA の学習パラメータ</p>

| パラメータ | 値 |
|---|---|
| LoRA rank | 32 |
| 学習率 | 1e-4 |
| 学習範囲 | DiT のみ、テキストエンコーダーは凍結 |
| データセット repeat | 2 |
| Epochs | 5 |
| 総ステップ数 | 214 × 2 × 5 = **2140 ステップ** |
| 速度 | 約 1.08 it/s |
| 実所要時間 | 約 **33 分**(16枚のスモークテスト 1 分を含む) |
| 成果物 | epoch-0 〜 epoch-4 の 5 つのチェックポイント、各 155.4 MB |

### 4.4 検証と選定(重要な結論)

同じプロンプト・同じ seed で epoch-1/2/3(強度 1.0)と epoch-4(強度 0.7)を比較しました。

- **エポックが進むほど人体の歪みが悪化** —— epoch-2 ですでに明らかな歪み、epoch-3 が最も構造が崩れていました
- epoch-4 を強度 0.7 に下げても直りませんでした。歪みは「学習されてしまった」もので、強度の問題ではありません
- **epoch-1 が最もクリーンで人体構造も最も自然**だったため、最終版として選定しました

### 4.5 既知の問題と v2 改善方針

- **根本原因**:元データ自体が AI 生成画像で、誇張・歪曲された人体が大量に含まれており、LoRA が誤った身体の事前知識まで学んでしまった —— データが上限を決めます
- epoch-1 でも全身構図では「人体として不自然」な欠陥が残ります
- **v2 計画(効果の大きい順)**:
  1. 人体の自然さで**データセットを選別**し、歪みの激しい画像を除外する
  2. 統一キャプションではなく、**画像ごとにキャプション**(ポーズ/服装/場面)を書く
  3. より穏やかに学習する(ステップ数を減らす、または学習率を下げる)

### 4.6 納品物

<p class="table-caption">表 5 納品物（leeai_renqi LoRA）</p>

| 項目 | 内容 |
|---|---|
| ファイル | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| サイズ | 155,380,424 バイト |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| トリガーワード | `leeai_renqi` |
| 推奨推論パラメータ | 強度 1.0、50 ステップ、CFG 3.0(MOSS 公式推奨値) |
| 公開先 | civitai.red(ベースモデル分類は **MOSS Image** を選択;Trained words には `leeai_renqi` のみ入力) |

## 5. 落とし穴(再現時の注意)

1. **DiffSynth でローカルの MOSS 重みを読む場合**:`--model_paths` は**ネストしたリスト**で渡す必要があります —— transformer の3シャードで1リスト、text encoder の4シャードで1リスト、VAE は単一ファイル。ディレクトリやバラのファイルを渡すとモデル種別を認識できません
2. **transformers 5.26 互換性**:`moss_image_text_encoder.py` の `compute_default_rope_parameters(self.config, None)` を `compute_default_rope_parameters(self.config)` に変更します。余分な引数を渡すとエラーになります
3. **Colab の venv には pip がない**:マシン付属の `uv` を使い、`uv pip install --python <venv>/bin/python -e .` でインストールします
4. **Colab のアイドル回収**:確保した GPU セッションを放置すると回収され、課金だけ続きます。セッションを取ったらすぐに作業を始めてください

## 6. 続編：Anima の LoRA 2 本とセンパイ 6 者比較

### 6.1 同じ日に Anima でも 2 本学習した

ベースを **Anima-Base v1.0** に替えて（学習は DiffSynth 公式 Anima 例、推論は ComfyUI）、同じ G4 上で **2 つの学習を同時実行**（ピーク VRAM は 38/96 GB のみ、概要は表 6）：

<p class="table-caption">表 6 Anima LoRA 2 本の学習概要</p>

| LoRA | データセット | 設定 | ステップ数 / 時間 | 最良チェックポイント |
|---|---|---|---|---|
| `su_qinghan`（蘇清寒） | [XXAO]『清冷師尊 - 蘇清寒』196 枚（タイトル文字入りの表紙を除外） | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1,960 steps / 約 24 分 | **epoch-4** |
| `mu_ningxue`（穆寧雪） | [半糖小菲猪]『契约兽穆宁雪』238 枚全量 | 同上 | 2,380 steps / 約 27 分 | **epoch-4** |

MOSS の時とは正反対で、学習率を 2e-5 に下げた今回は **最終 epoch が最良で、過学習の崩壊は起きなかった** ——「最終 epoch が最良とは限らない」は学習率次第。もう一つの落とし穴：DiffSynth の出力は **PEFT 形式** で ComfyUI では読み込めず、**kohya 形式への変換** が必要。


3 本の学習を並べると規模感が掴める(図 3)。データ量・ステップ数・所要時間は同程度で、変数はベースモデルと学習率である。

<figure>
  <img src="../assets/fig-training-ja.svg" alt="3 本の LoRA 学習のデータ量、総ステップ数、所要時間の比較" width="680" height="300" loading="lazy" decoding="async">
  <figcaption>図 3 3 本の LoRA 学習のデータ量、総ステップ数、所要時間の比較(本記事の実測)。3 本とも rank 32、repeat 2、5 epochs で、学習率は MOSS/leeai が 1e-4、Anima の 2 本が 2e-5。所要時間は実測の壁時計時間である(MOSS は 1 分のスモークテストを含み、Anima の 2 本は同時実行)。</figcaption>
</figure>

図 4 は 4.4 節と本節の選定結果を一枚にまとめたものだが、これは測定曲線ではなく、目視評価の結論を図示したものである点に注意したい。

<figure>
  <img src="../assets/fig-epoch-ja.svg" alt="最良チェックポイントの位置と学習率の関係(定性評価)" width="660" height="320" loading="lazy" decoding="async">
  <figcaption>図 4 最良チェックポイントの位置と学習率の関係(定性評価)。縦軸は同一プロンプト・同一 seed での目視による相対的な構造品質で、無次元であり測定目盛りはなく、傾向のみを示す。MOSS(lr 1e-4)は epoch-1 が最良でその後悪化し続けた(epoch-4 は強度 0.7 で評価した白抜きの点で、回復しなかった)。Anima(lr 2e-5)は epoch-0 と epoch-4 の 2 点のみを評価し(破線で接続)、最終点が最良だった。</figcaption>
</figure>

もう二つの角度からデータを補う。第一は学習スループット（図 5）である。3 組合の it/s は一様ではないが、蘇清寒と穆寧雪は同時実行で測っており計算資源を分け合っているため、この数字は桁感を見るためのもので、モデルの優劣を直接比べる根拠にはならない。

<figure>
  <img src="../assets/fig-throughput-ja.svg" alt="3 本の学習の実測スループット比較" width="660" height="330" loading="lazy" decoding="async">
  <figcaption>図 5 3 本の学習の実測スループット（it/s、本記事の実測）。MOSS/leeai は約 1.08 it/s（2,140 steps ÷ 約 33 分）、蘇清寒は約 1.34 it/s（1,960 steps ÷ 1,463 秒）、穆寧雪は約 1.47 it/s（2,380 steps ÷ 約 1,620 秒）。Anima の 2 本は 1 枚の GPU を共有して同時実行したため、スループットは互いに影響しており、直接の横比較はできない。</figcaption>
</figure>

第二は Anima のデータセット 2 本の解像度分布（図 6）である。蘇清寒は 1328×1944 の縦画像が中心、穆寧雪は 832×1216 が中心で、元画像のアスペクト構成が明確に異なる。

<figure>
  <img src="../assets/fig-resolution-ja.svg" alt="Anima のデータセット 2 本の解像度分布" width="660" height="384" loading="lazy" decoding="async">
  <figcaption>図 6 Anima の学習データセット 2 本の解像度分布（本記事の集計）。蘇清寒 n=196（表紙を除く）、穆寧雪 n=238。解像度は元ファイルのピクセル寸法、数値は各サイズの枚数である。</figcaption>
</figure>

### 6.2 比較の条件

「センパイ」の同一シーンで手持ちの LoRA を総当たり：**図書館、クリーム色のニットセーター、チェックのロングスカート、本を抱える**、seed は全て 0。MOSS は自然言語プロンプト（50 steps / CFG 3）、Anima はタグ式プロンプト（30 steps / CFG 4 / er_sde）。キャラクター LoRA 版では人物だけがそのキャラクターに替わり、服装と場面は固定。

### 6.3 比較画像

**① MOSS + leeai_renqi（原画、本記事の主役）**

<img src="../assets/senpai-moss-lora.jpg" alt="MOSS + leeai LoRA のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

**② MOSS（LoRA なし）**

<img src="../assets/senpai-moss-base.jpg" alt="素の MOSS のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

**③ Anima（LoRA なし）**

<img src="../assets/senpai-anima-base.jpg" alt="素の Anima のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

**④ Anima + bantan タフィー画風 LoRA（0.95）**

<img src="../assets/senpai-bantan.jpg" alt="Anima + bantan のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

**⑤ Anima + su_qinghan（1.0）**

<img src="../assets/senpai-su.jpg" alt="Anima + 蘇清寒のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

**⑥ Anima + mu_ningxue（1.0）**

<img src="../assets/senpai-mu.jpg" alt="Anima + 穆寧雪のセンパイ" width="832" height="1216" loading="lazy" decoding="async">

### 6.4 結論

- **leeai LoRA の効果は一目瞭然**（① vs ②）：無しでは MOSS はフラットで清潔なアニメ調、付けると写実寄りの重厚さに引っ張られる —— 写実味はベースではなく LoRA 由来
- **ベースの出発点が違う**（② vs ③）：素の Anima の方がすでに成熟して厚塗り寄りで、この題材ではスタート地点が高い
- **bantan は純粋な画風 LoRA**（④）：人物は同じで質感だけが全替わり —— ツヤ、靄、暗い図書館。6 枚の中で画風の移動量が最大
- **キャラクター LoRA の侵入度はそれぞれ**（⑤ vs ⑥）：蘇清寒版は人物が替わっても服装と場面を守る。穆寧雪版は最も「強引」で、普通のセーターまでデータセットの画風に引きずられてオフショルダーの深い胸元に書き換えられた —— 同じ強度 1.0 でも、データセットの画風が強いほどプロンプトを上書きする

一言で：**日常的で清潔な絵なら素の Anima か蘇清寒版、質感なら bantan、キャラクター味最濃なら穆寧雪版、leeai は唯一写実方向へ歩く LoRA。**

## 7. 続編その二:同構図対照組(蘇清寒 vs 穆寧雪)

6 者比較では服と場面を変えたが、この組はより「実験室」的である:**同じベース(Anima-Base)、同じ構図、同じ seed で、LoRA だけを替える**。二つの構図はいずれも外部の参考画像を安全化した改変で、カメラワークと場面だけを残し、服装は完全なものにした。

### 7.1 グループ A:赤い長椅子組(正面・着座・赤い幕)

**穆寧雪版(seed 8)**

<img src="../assets/ref-chaise-mu.jpg" alt="穆寧雪 赤い長椅子版" width="832" height="1216" loading="lazy" decoding="async">

**蘇清寒版(最終 seed 18)**

<img src="../assets/ref-chaise-su.jpg" alt="蘇清寒 赤い長椅子版" width="832" height="1216" loading="lazy" decoding="async">

構図はほぼ 1:1 なのに、細部はすべて各キャラクターのものになった:蘇版は顔がはっきりし、目がチークに埋もれず、雰囲気は冷ややかで端正。リボンは青から青緑に変わり、黒ストッキングの薔薇柄は白い薔薇柄のロングソックスになった——代償としてドレスの裾が生成されず、脚の露出が多め。穆版は妖艶な路線で、青いリボンを保ち、服装の完全度も高い。共通の小さな事件もある:両版とも seed 8 では一度失敗した——ドレスがデータセットの画風に引っ張られて二本の布になり胸元が露出した——最終的には服装のプロンプトを強めて seed を変えることで直した。

### 7.2 グループ B:俯瞰ベッド組(俯瞰・うつ伏せ・同 seed 21)

**穆寧雪版**

<img src="../assets/ref-bed-mu.jpg" alt="穆寧雪 俯瞰版" width="832" height="1216" loading="lazy" decoding="async">

**蘇清寒版**

<img src="../assets/ref-bed-su.jpg" alt="蘇清寒 俯拍版" width="832" height="1216" loading="lazy" decoding="async">

蘇版は環境ごと中華風になった:彫刻入りの木製ヘッドボードと中華風の格子宮灯(穆版は洋風のベッドサイドランプ)、脚は後ろに跳ね上げ(穆版はまっすぐうつ伏せ)。紫の系統(額の印/唇/爪)の識別度が高く、顔もはっきりしている。代償はやはり服装で、蘇版のドレスは短くタイトになり、穆版の方が服装の完全度は高かった。

### 7.3 結論

同じベース・同じ構図・同じ seed でも、キャラクター LoRA を替えると変わるのは**顔だけではない**:環境の様式、服装の完全度、配色システム全体が一緒に動く。強度 1.0 ではデータセット画風によるプロンプトの侵食は本物で、「何を着るか」という明確な指示さえ書き換えられる。これは 6 節の穆寧雪版でセーターが滑り落ちたのと同じ現象である。思い通りの出力を得るには、強度、服装プロンプトの重み、seed に試行錯誤の余地を残しておく必要がある。

## 8. 結論

本記事の実測結果は、次の 4 点に集約できる:

- **少量データと軽いパッチでキャラクター定制が可能**:196–238 枚、rank 32、約 2,000 ステップ、30 分以内で実用的なキャラクター LoRA が得られる。成品は約 102–155 MB で、ベースモデルの約 1/175–1/41(図 1)にすぎず、保存・配布・ロールバックのコストは低い。
- **最良の epoch は学習率で決まり、個別検証が必須**:学習率 1e-4 では最初の epoch が最良で、その後構造が崩れ続けた。2e-5 では最終 epoch が最良だった(図 4)。全 epoch のチェックポイントを残し、同一プロンプト・同一 seed で選ぶのが確実な手順である。
- **キャラクター LoRA の書き換えはキャラクター以外にも及ぶ**:強度 1.0 では服装・環境・配色までデータセットの画風に書き換えられる(6・7 節)。思い通りの出力を得るには、強度、プロンプトの重み、seed に試行錯誤の余地が必要である。
- **ベースモデルは用途とライセンスで選ぶ**:写実・汎用題材や商用ライセンスを重視するなら MOSS-Image(Apache-2.0)、アニメ題材・生成速度・低コストを優先するなら Anima——ただしその非商用ライセンスに注意する(表 2)。

限界も明確である:3 回の学習はハイパーパラメータの系統的比較ではなく、epoch の品質は目視による定性評価であり、結論は「少量データ + キャラクター/画風 LoRA」という設定の範囲に限られる。データセット中の構造破綻サンプルの除去、画像ごとの詳細キャプション、学習率の系統的比較実験は、続編の記録に譲る。

## 参考文献 / 尾注

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> モデルカード. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> モデルカード. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (2026-12-07 閲覧)</p>
