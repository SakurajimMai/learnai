---
layout: default
title: LoRA 学習記録：MOSS-Image と Anima の学習と比較
article: true
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: 画像生成
---

他の言語:[简体中文](../zh-Hans/moss-image-lora-training.md) · [繁體中文](../zh-Hant/moss-image-lora-training.md) · [English](../en/moss-image-lora-training.md)

> 初めての本格的な LoRA 学習の記録:概念、流れ、そして Colab G4 上での今回の全パラメータ、検証結果、落とし穴まで。
> 学習日:2026-12-07 | 作成者:Brooks | ツールチェーン:Google Colab CLI + DiffSynth-Studio

---

## 1. LoRA とは

**LoRA(Low-Rank Adaptation、低ランク適応)** は、大規模モデルに「パッチを当てる」ファインチューニング手法です。

- ベースモデルの元の重みは変更せず、横に小さな低ランク行列のセットを追加します(rank が大きいほどパッチの容量が大きくなります)
- 学習ではその小さな行列だけを更新するため、ファイルが小さく(今回は 155 MB、ベース本体は 27 GB)、学習が速く、VRAM 使用量も少なくて済みます
- 推論時は LoRA を任意の**強度(alpha / strength)**でベースに重ねることで、新しいキャラクター・画風・概念を覚えさせることができます
- **トリガーワード(trigger word)**:学習キャプションに繰り返し登場する特定の単語。プロンプトに入れることで、LoRA が学んだ内容を「呼び覚まし」ます

一言で言うと:ベースモデルが「画家本人」、LoRA はその画家に渡す「参考設定資料」です。

## 2. 学習の流れ(一般的な手順)

1. **データセットを用意する**:対象のキャラクター/画風の画像を集める(数十〜数百枚)。量より質と一貫性が重要です
2. **キャプションを付ける**:各画像に説明文を付け、すべてにトリガーワードを含めます。統一キャプションでも構いませんが、画像ごとに書く方が正確です
3. **ベースを選ぶ**:蒸留/微調整版(SFT、Turbo など)ではなく、**素の Base 版**で学習します。テキストエンコーダーは凍結し、DiT のみを学習します
4. **パラメータを決める**:rank、学習率、エポック数(epoch)、繰り返し回数(repeat)が重要な4項目です
5. **学習する**:エポックごとにチェックポイントを保存します
6. **検証して選ぶ**:**同じプロンプト・同じ seed** で、LoRA なし / 各エポック / 異なる強度 の比較画像を生成し、最良のものを選びます。最後のエポックが最良とは限りません。過学習はよく起こります
7. **納品する**:最終版を標準の `.safetensors` として書き出し、Civitai などのプラットフォームで共有できます

## 3. 今回の実録:MOSS-Image LoRA

### 3.1 環境

| 項目 | 内容 |
|---|---|
| クラウド GPU | Google Colab G4 セッション(従量課金 12.35 units/時間) |
| GPU | NVIDIA RTX PRO 6000 Blackwell、VRAM 96 GB |
| CPU / メモリ / ディスク | AMD EPYC 9B45 48コア / 約 177 GB / 253 GB |
| 学習フレームワーク | DiffSynth-Studio(専用 venv にインストール) |
| ベースモデル | OpenMOSS-Team/MOSS-Image-Base(27.23 GB) |
| 操作方法 | ローカルの `colab` CLI からリモート実行 |

### 3.2 データセット

- 元画集:[LeeAi]『人妻実化 #1』、**全214枚**の縦画像(約 79 MB)
- 統一キャプション(全画像共通):
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- トリガーワード:**`leeai_renqi`**
- 学習解像度:動的解像度、上限は約100万画素

### 3.3 学習パラメータ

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

### 3.4 検証と選定(重要な結論)

同じプロンプト・同じ seed で epoch-1/2/3(強度 1.0)と epoch-4(強度 0.7)を比較しました。

- **エポックが進むほど人体の歪みが悪化** —— epoch-2 ですでに明らかな歪み、epoch-3 が最も構造が崩れていました
- epoch-4 を強度 0.7 に下げても直りませんでした。歪みは「学習されてしまった」もので、強度の問題ではありません
- **epoch-1 が最もクリーンで人体構造も最も自然**だったため、最終版として選定しました

### 3.5 既知の問題と v2 改善方針

- **根本原因**:元データ自体が AI 生成画像で、誇張・歪曲された人体が大量に含まれており、LoRA が誤った身体の事前知識まで学んでしまった —— データが上限を決めます
- epoch-1 でも全身構図では「人体として不自然」な欠陥が残ります
- **v2 計画(効果の大きい順)**:
  1. 人体の自然さで**データセットを選別**し、歪みの激しい画像を除外する
  2. 統一キャプションではなく、**画像ごとにキャプション**(ポーズ/服装/場面)を書く
  3. より穏やかに学習する(ステップ数を減らす、または学習率を下げる)

### 3.6 納品物

| 項目 | 内容 |
|---|---|
| ファイル | `leeai_renqi_moss_lora.safetensors`(= epoch-1) |
| サイズ | 155,380,424 バイト |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| トリガーワード | `leeai_renqi` |
| 推奨推論パラメータ | 強度 1.0、50 ステップ、CFG 3.0(MOSS 公式推奨値) |
| 公開先 | civitai.red(ベースモデル分類は **MOSS Image** を選択;Trained words には `leeai_renqi` のみ入力) |

## 4. 落とし穴(再現時の注意)

1. **DiffSynth でローカルの MOSS 重みを読む場合**:`--model_paths` は**ネストしたリスト**で渡す必要があります —— transformer の3シャードで1リスト、text encoder の4シャードで1リスト、VAE は単一ファイル。ディレクトリやバラのファイルを渡すとモデル種別を認識できません
2. **transformers 5.26 互換性**:`moss_image_text_encoder.py` の `compute_default_rope_parameters(self.config, None)` を `compute_default_rope_parameters(self.config)` に変更します。余分な引数を渡すとエラーになります
3. **Colab の venv には pip がない**:マシン付属の `uv` を使い、`uv pip install --python <venv>/bin/python -e .` でインストールします
4. **Colab のアイドル回収**:確保した GPU セッションを放置すると回収され、課金だけ続きます。セッションを取ったらすぐに作業を始めてください

## 5. 参考

- MOSS-Image 公式リポジトリ:OpenMOSS-Team/MOSS-Image(Base で学習 / SFT で推論)
- DiffSynth-Studio:ModelScope による拡散モデルの学習/推論フレームワーク
- Civitai MOSS Image エコシステムページ:civitai.com/ecosystems/moss-image

## 6. 続編：Anima の LoRA 2 本とセンパイ 6 者比較

### 6.1 同じ日に Anima でも 2 本学習した

ベースを **Anima-Base v1.0** に替えて（学習は DiffSynth 公式 Anima 例、推論は ComfyUI）、同じ G4 上で **2 つの学習を同時実行**（ピーク VRAM は 38/96 GB のみ）：

| LoRA | データセット | 設定 | ステップ数 / 時間 | 最良チェックポイント |
|---|---|---|---|---|
| `su_qinghan`（蘇清寒） | [XXAO]『清冷師尊 - 蘇清寒』196 枚（タイトル文字入りの表紙を除外） | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1,960 steps / 約 24 分 | **epoch-4** |
| `mu_ningxue`（穆寧雪） | [半糖小菲猪]『契约兽穆宁雪』238 枚全量 | 同上 | 2,380 steps / 約 27 分 | **epoch-4** |

MOSS の時とは正反対で、学習率を 2e-5 に下げた今回は **最終 epoch が最良で、過学習の崩壊は起きなかった** ——「最終 epoch が最良とは限らない」は学習率次第。もう一つの落とし穴：DiffSynth の出力は **PEFT 形式** で ComfyUI では読み込めず、**kohya 形式への変換** が必要。

### 6.2 比較の条件

「センパイ」の同一シーンで手持ちの LoRA を総当たり：**図書館、クリーム色のニットセーター、チェックのロングスカート、本を抱える**、seed は全て 0。MOSS は自然言語プロンプト（50 steps / CFG 3）、Anima はタグ式プロンプト（30 steps / CFG 4 / er_sde）。キャラクター LoRA 版では人物だけがそのキャラクターに替わり、服装と場面は固定。

### 6.3 比較画像

**① MOSS + leeai_renqi（原画、本記事の主役）**

![MOSS + leeai LoRA のセンパイ](../assets/senpai-moss-lora.jpg)

**② MOSS（LoRA なし）**

![素の MOSS のセンパイ](../assets/senpai-moss-base.jpg)

**③ Anima（LoRA なし）**

![素の Anima のセンパイ](../assets/senpai-anima-base.jpg)

**④ Anima + bantan タフィー画風 LoRA（0.95）**

![Anima + bantan のセンパイ](../assets/senpai-bantan.jpg)

**⑤ Anima + su_qinghan（1.0）**

![Anima + 蘇清寒のセンパイ](../assets/senpai-su.jpg)

**⑥ Anima + mu_ningxue（1.0）**

![Anima + 穆寧雪のセンパイ](../assets/senpai-mu.jpg)

### 6.4 結論

- **leeai LoRA の効果は一目瞭然**（① vs ②）：無しでは MOSS はフラットで清潔なアニメ調、付けると写実寄りの重厚さに引っ張られる —— 写実味はベースではなく LoRA 由来
- **ベースの出発点が違う**（② vs ③）：素の Anima の方がすでに成熟して厚塗り寄りで、この題材ではスタート地点が高い
- **bantan は純粋な画風 LoRA**（④）：人物は同じで質感だけが全替わり —— ツヤ、靄、暗い図書館。6 枚の中で画風の移動量が最大
- **キャラクター LoRA の侵入度はそれぞれ**（⑤ vs ⑥）：蘇清寒版は人物が替わっても服装と場面を守る。穆寧雪版は最も「強引」で、普通のセーターまでデータセットの画風に引きずられてオフショルダーの深い胸元に書き換えられた —— 同じ強度 1.0 でも、データセットの画風が強いほどプロンプトを上書きする

一言で：**日常的で清潔な絵なら素の Anima か蘇清寒版、質感なら bantan、キャラクター味最濃なら穆寧雪版、leeai は唯一写実方向へ歩く LoRA。**
