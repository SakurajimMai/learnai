---
layout: default
title: LoRA 学習記録
description: 2026年12月7日に Colab G4 で行った 3 回の LoRA 学習の実録：MOSS-Image の写実系キャラクター LoRA と Anima のアニメキャラクター LoRA 2 本。原理・パラメータ・検証結果・落とし穴を収録。
article: true
author: Brooks
redirect_from:
  - /ja/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: 画像生成
---

# LoRA 学習記録

<div class="abstract-box">
  <p><strong>要旨：</strong>本稿は、2026 年 12 月 7 日に Google Colab G4 上で実施した 3 本の LoRA 学習の記録である。1 本は MOSS-Image をベースとした写実寄りキャラクター LoRA、残る 2 本は Anima をベースに同時実行で学習したアニメキャラクター LoRA である。3 本とも rank 32、データ枚数 196〜238 枚、総ステップ数 1,960〜2,380 ステップ、所要時間約 24.4〜33.0 分で、成果物のファイル容量は約 102〜155 MB であった。検証の結果、最良のチェックポイント位置は主に学習率で決まることが示された。すなわち、1e-4 ではサンプリング範囲内で最も早い epoch-1（第 2 エポック末）が最良であり、その後は人体構造が継続的に劣化したのに対し、2e-5 では最終の epoch-4（第 5 エポック末）が最良であった。同時に、強度 1.0 のキャラクター LoRA はプロンプトで指定した服装や環境を体系的に書き換える。以上より、小規模データセットによるキャラクター特化において、LoRA はベースモデルの百分の一程度の容量で可逆かつ配布可能な適応能力をもたらすことが確認された。</p>
  <p><strong>キーワード：</strong>LoRA；拡散モデル；MOSS-Image；Anima；ファインチューニング</p>
</div>

## 1. LoRA の原理・役割・位置づけ

### 1.1 基本原理：元の重みを凍結し、低ランクの増分を学ぶ

LoRA（Low-Rank Adaptation、低ランク適応）は Hu らが 2021 年に提案した手法である <sup><a href="#ref-1">[1]</a></sup>。大規模モデルのフルファインチューニングは全重みを更新するため、学習コストが高いうえ成果物も元のモデルと同規模になる。LoRA は、**新しいタスクへの適応に必要な重み変化 <span>&#92;(&#92;Delta W&#92;)</span> 自体が低ランク構造を持つ**という観察に基づき、二つの小さな行列の積で近似する：

- 元の重み <span>&#92;(W&#92;)</span> は**凍結**され、学習中に更新されない
- <span>&#92;(W&#92;)</span> に並列な低ランク分岐 <span>&#92;(&#92;Delta W = BA&#92;)</span> を追加する：<span>&#92;(A&#92;)</span> が入力次元をランク <span>&#92;(r&#92;)</span> に圧縮し、<span>&#92;(B&#92;)</span> が元の次元へ射影し直す（<span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>、本稿の 3 本はすべて <span>&#92;(r = 32&#92;)</span>）
- 学習で更新されるのは <span>&#92;(A&#92;)</span> と <span>&#92;(B&#92;)</span> のみであり、有効重みは <span>&#92;(W + (&#92;alpha / r)&#92;,&#92;Delta W&#92;)</span> となる（<span>&#92;(&#92;alpha&#92;)</span> はスケーリング係数）
- 推論時の読み込み方法は二通りある。<span>&#92;(&#92;Delta W&#92;)</span> を <span>&#92;(W&#92;)</span> に**マージ**して推論遅延を増やさない方法と、独立ファイルとして**外付け**し strength でリアルタイム調整・着脱する方法であり、画像生成エコシステムでは後者が主流である

低ランク分解は式 (1) のように表される（<span>&#92;(d&#92;)</span>、<span>&#92;(k&#92;)</span> は元の重み行列の次元、<span>&#92;(r&#92;)</span> は LoRA のランクである）：

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

LoRA 分岐を含む 1 層の順伝播は式 (2) の通りである。<span>&#92;(x&#92;)</span> は層の入力、<span>&#92;(h&#92;)</span> は出力であり、係数 <span>&#92;(&#92;alpha / r&#92;)</span> が推論時 strength の数学的根拠に対応する：

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

式 (1) の行列次元から、フルファインチューニングと LoRA が更新するパラメータ数はそれぞれ式 (3) の左辺と右辺で与えられる：

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

桁感をつかむための例として <span>&#92;(d = k = 1024&#92;)</span>、<span>&#92;(r = 32&#92;)</span> を式 (3) に代入すると、LoRA のパラメータ数は全体の約 6.25% となる。なおこれはあくまで**例示的な計算**であり、本稿で扱うモデルの実際のテンソル次元ではない。実モデルの規模差は成果物ファイル容量の実測値（図 1）を参照されたい。

推論時に増分を元の重みに統合すると、式 (4) の等価重み <span>&#92;(W'&#92;)</span> が得られ、元の層と同形で追加の推論遅延が生じない。一方、外付けのまま保持すればリアルタイムのスケーリングと着脱の柔軟性を保てるため、本稿の生成ワークフローでは後者を採用した：

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

要するに、ベースモデルは「画家本人」、LoRA はその画家に手渡す「設定資料集」にあたり、主体を替えずに特定の知識だけを上乗せする仕組みである。

### 1.2 用途の分類と強度による制御

LoRA が獲得する表現は学習データの構成に依存する。本稿の事例は画像生成における二大用途を網羅している：

- **キャラクター LoRA**：同一キャラクターの画像を多数学習させ、人物の外見的特徴を低ランク重みに圧縮する。本稿で学習した 3 本はいずれもこれに該当する（`leeai_renqi`、蘇清寒 `su_qinghan`、穆寧雪 `mu_ningxue`）。推論時は学習キャプションに統一して含めた**トリガーワード**（例：`su_qinghan`）をプロンプトへ記述してキャラクターを呼び出す
- **画風 LoRA**：同一の質感や筆致を持つ画像群で学習させ、描画スタイルそのものを獲得させる。本稿の外部対照例である bantan の taffy 画風 LoRA を Anima に適用すると、人物・服装・構図を保ったまま艶のある厚塗り質感のみが切り替わる（図 7(d)）

**strength（強度）** は推論時に <span>&#92;(&#92;Delta W&#92;)</span> の寄与倍率を制御する最も重要なパラメータである。低すぎるとキャラクターや画風が現れず、高すぎるとプロンプトの他条件を上書きする。実測では、穆寧雪 LoRA は強度 1.0 で日常のニットセーターをオフショルダーの胸元が開いた服に書き換え（図 7(f)）、同構図実験ではドレスを紐状の布にまで簡略化した（7.1 節）。bantan 画風 LoRA の推奨強度は 0.95〜1.0 であり、本稿の比較では 0.95 を使用した。

### 1.3 フルファインチューニングとの比較

フルファインチューニングと LoRA の工学的特性を表 1 にまとめる。

<p class="table-caption">表 1 フルファインチューニングと LoRA の比較</p>

| 比較項目 | フルファインチューニング | LoRA |
|---|---|---|
| 学習対象パラメータ | ベースの全重み（数十億規模） | 低ランク行列 <span>&#92;(A&#92;)</span>・<span>&#92;(B&#92;)</span> のみ |
| 成果物の容量（本稿実測） | ベース一式と同等：Anima 4.18 GB、MOSS 27.23 GB | Anima 版は約 102 MB（約 98 MiB）、MOSS 版は約 155 MB（表 5） |
| 必要な学習データ量 | 一般に大規模なデータが必要 | 本稿では 196〜238 枚で実用的なキャラクター LoRA を学習できた |
| ベースへの影響 | 破滅的忘却のリスク（新規学習に伴い既存能力が劣化） | 元の重みを凍結するため、LoRA を外せば完全に元へ戻る |
| 配布と組み合わせ | 派生モデルごとに巨大ファイルを保持 | 軽量で共有しやすく（Civitai 等）、複数の重ね掛けが可能 |

表 1 の通り、LoRA の利点は「より強い適合」ではなく、**低コスト・可逆性・配布の容易さ**にある。これが画像生成コミュニティにおける事実上の標準手法となった理由である。

ファイル容量の桁違いの差を図 1 に示す。LoRA 成果物とベースモデルの間には 2〜3 桁の開きがある。

<figure>
  <img src="../assets/fig-size-ja.svg" alt="LoRA 成果物とベースモデルの容量比較棒グラフ（対数スケール）">
  <figcaption>図 1 LoRA 成果物の容量とベースモデルの容量の比較（本稿実測）。2 組の差が約 41〜175 倍に達し線形軸では LoRA の棒が視認しにくいため、縦軸に対数スケールを用い、棒の上に 10 進数基準の実測値を記した。MOSS-Image ベースは LoRA の約 ×175（27.23 GB ÷ 155 MB）、Anima ベースは約 ×41（4.18 GB ÷ 102 MB）である。</figcaption>
</figure>

## 2. 一般的な学習手順

画像拡散モデル（DiT）上でキャラクターまたは画風の LoRA を学習する標準手順は以下の 7 段階で構成される：

1. **データセットの準備**：対象キャラクターまたは画風の画像を収集する（数十〜数百枚）。枚数よりも画質と一貫性を重視する
2. **キャプション付与**：全画像に説明文を付け、トリガーワードを統一的に含める。統一テンプレートでも学習可能だが、ポーズや服装を画像ごとに記述する方が特徴の分離精度が高い
3. **ベースモデルの選定**：蒸留版や SFT 済み派生モデル（Turbo、Aesthetic 等）ではなく、**素の Base 版**を用いる。テキストエンコーダは凍結し、DiT 本体のみを学習する
4. **ハイパーパラメータ設定**：rank、学習率（lr）、エポック数（epoch）、繰り返し回数（repeat）の 4 項目を中心に設定する
5. **学習の実行**：各エポック終了ごとにチェックポイントを保存する
6. **統制条件での検証と選定**：**同一プロンプト・同一シード**を用いて LoRA なし・各 epoch・異なる強度の比較画像を生成し、最良版を選ぶ。過学習が起きやすいため最終 epoch が常に最良とは限らない
7. **形式確認と納品**：推論エンジンに適合するキー形式を確認し、標準的な `.safetensors` ファイルとして書き出す

## 3. ベースモデル比較：MOSS-Image と Anima

本稿の 3 本の LoRA は性格の大きく異なる二つのベースモデル（**MOSS-Image** と **Anima**）上で学習した。主要仕様を表 2 に示す。

<p class="table-caption">表 2 MOSS-Image と Anima の仕様比較</p>

| 項目 | MOSS-Image | Anima |
|---|---|---|
| 開発元 | OpenMOSS チーム <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs と Comfy Org の共同開発 <sup><a href="#ref-2">[2]</a></sup> |
| アーキテクチャ | 約 5B 単一ストリーム DiT + Qwen3.5-9B テキストエンコーダ + FLUX.2 小型 VAE | 2B（NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup> 派生）+ Qwen3-0.6B エンコーダ + Qwen Image VAE |
| 用途の位置づけ | 汎用テキスト画像生成：自然言語プロンプト・長文描画に強く、JSON によるレイアウト制御も可能 | アニメ・イラスト特化：主に Danbooru タグ体系を用い、自然言語にも対応 |
| ベース容量 | Base 版 27.23 GB | Base 版 4.18 GB（単一ファイル、ComfyUI ネイティブ対応） |
| ライセンス | 重み・コードとも Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone 非商用ライセンス：モデル自体は非商用限定だが**生成画像は商用利用可** <sup><a href="#ref-2">[2]</a></sup> |
| バージョン分担 | Base で LoRA 学習、SFT で画像生成 | Base で LoRA 学習、Aesthetic / Turbo で画像生成 |

実機での学習と運用において、両モデルには以下の 4 点で明確な違いが認められた（本稿の実測および公式仕様に基づく）：

- **学習率感度の違い**：MOSS では 1e-4 を用いた一方、Anima の公式例では rank 32 に対し 2e-5 からの開始を推奨している <sup><a href="#ref-2">[2]</a></sup>。収束傾向も逆となり、MOSS（1e-4）では `epoch-1` 以降で過学習による崩壊が進み、Anima（2e-5）では最終の `epoch-4` が最良となった
- **共通の学習前提**：いずれも **Base** チェックポイント上でテキストエンコーダを凍結し、DiT のみを学習する。DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> には両者とも公式の学習スクリプトが用意されている
- **キー名形式の非対称性**：MOSS の出力 LoRA はそのまま推論に使用できるが、DiffSynth で学習した Anima LoRA は PEFT 形式で出力されるため、ComfyUI で読み込む前に kohya 形式へ変換する必要がある（6.1 節）
- **Anima の LLM アダプタに関する注意**：公式ドキュメントでは LLM アダプタの単独学習を避けるよう明記されている（diffusion-pipe では `llm_adapter_lr=0`）<sup><a href="#ref-2">[2]</a></sup>。生成分布への影響が過大であり、出力品質を損ねやすいためである

推論面でも Anima の 2 つの生成ブランチには明確な速度差がある（図 2）。832×1216 解像度において、10 ステップ蒸留の Turbo 版は 30 ステップの Aesthetic 版より約 2.6 倍高速であった。

<figure>
  <img src="../assets/fig-speed-ja.svg" alt="Anima Turbo と Aesthetic の実測生成時間の横棒グラフ">
  <figcaption>図 2 Anima の 2 つの生成バージョンの実測生成時間（832×1216、Colab G4、ComfyUI サーバ側実行時間）。Turbo v1.2（10 ステップ）は 1.79 秒、Aesthetic v1.1（30 ステップ）は 4.64 秒であった。</figcaption>
</figure>

## 4. MOSS-Image 写実系キャラクター LoRA 学習実録

本節では MOSS-Image ベースの `leeai_renqi` LoRA について、実験環境（表 3）、学習パラメータ（表 4）、検証結果、および納品仕様（表 5）を記録する。

### 4.1 実験環境とツールチェーン

<p class="table-caption">表 3 MOSS-Image LoRA の学習環境</p>

| 項目 | 内容 |
|---|---|
| クラウド GPU | Google Colab G4 セッション（従量課金 12.35 units/時間） |
| GPU / VRAM | NVIDIA RTX PRO 6000 Blackwell、96 GB VRAM |
| CPU / メモリ / ディスク | AMD EPYC 9B45 48 コア / 約 177 GB RAM / 253 GB ディスク |
| 学習フレームワーク | DiffSynth-Studio（独立 Python venv に構築） |
| ベースモデル | OpenMOSS-Team/MOSS-Image-Base（27.23 GB） |
| 実行方式 | ローカルの `colab` CLI からのリモート実行 |

### 4.2 データセットとキャプション

- **元データ**：画集 [LeeAi]『人妻実化 #1』、縦長画像 **214 枚**（圧縮時約 79 MB）
- **統一キャプション**：全画像に対して同一テキストを付与した：
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- **トリガーワード**：`leeai_renqi`
- **学習解像度**：動的バケット解像度（上限約 100 万画素）

### 4.3 学習ハイパーパラメータと成果物

<p class="table-caption">表 4 MOSS-Image LoRA の学習パラメータと実測結果</p>

| パラメータ | 設定・実測値 |
|---|---|
| LoRA rank | 32 |
| 学習率 | 1e-4 |
| 学習対象 | DiT 本体のみ（テキストエンコーダ凍結） |
| データセット repeat | 2 |
| エポック数 | 5 |
| 総ステップ数 | 214 × 2 × 5 = **2,140 ステップ** |
| 平均スループット | 約 1.08 it/s |
| 実測所要時間 | 約 **33.0 分**（16 枚の小規模スモークテスト約 1 分を含む） |
| 出力チェックポイント | `epoch-0` 〜 `epoch-4` の計 5 個（各約 155.4 MB） |

### 4.4 検証とチェックポイント選定

同一プロンプト・固定シードの下で、`epoch-1`・`epoch-2`・`epoch-3`（強度 1.0）および `epoch-4`（強度 0.7）を比較検証した：

- **エポック進行に伴い人体構造の破綻が悪化**：`epoch-2` の段階で明らかなプロポーション崩れが生じ、`epoch-3` で最も顕著な構造破綻を確認した
- **強度低下では定着した破綻を修復できない**：`epoch-4` の適用強度を 0.7 に下げても骨格の歪みは解消せず、推論強度ではなく重み自体に誤った事前分布が学習されたと判断した
- **選定結果**：評価したチェックポイントの中で **`epoch-1`（第 2 エポック末）が最もクリーンかつ自然な人体構造を保っており**、これを最終納品版とした

### 4.5 既知の課題と v2 改善計画

- **根本原因**：元データセット自体が AI 生成画像であり、誇張・歪曲された人体表現を多く含んでいたため、LoRA が画風と同時に誤った人体事前分布を学習した。データ品質がモデルの上限を規定する
- **残存課題**：`epoch-1` を用いても全身構図では不自然な解剖学的破綻が生じる場合がある
- **v2 改善方針（期待効果順）**：
  1. 人体構造の妥当性に基づいて**データセットを選別**し、歪みの大きい画像を除外する
  2. 統一キャプションを廃止し、ポーズ・服装・背景を区別した**画像ごとの個別キャプション**へ切り替える
  3. ステップ数削減または学習率引き下げにより、より穏やかなスケジュールで学習する

### 4.6 納品物仕様

<p class="table-caption">表 5 納品物仕様（leeai_renqi LoRA）</p>

| 項目 | 内容 |
|---|---|
| ファイル名 | `leeai_renqi_moss_lora.safetensors`（`epoch-1` に対応） |
| 正確なサイズ | 155,380,424 バイト（約 155 MB） |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| トリガーワード | `leeai_renqi` |
| 推奨推論設定 | 強度 1.0、50 ステップ、CFG 3.0（MOSS 公式推奨値） |
| 公開先 | civitai.red（ベース分類は **MOSS Image**、Trained Words は `leeai_renqi` のみ指定） |

## 5. 再現時の注意点とトラブルシューティング

1. **DiffSynth でのローカル MOSS 分割重みの指定**：`--model_paths` には**入れ子リスト**を渡す必要がある（transformer 3 シャードのリスト、text encoder 4 シャードのリスト、単一 VAE パスの組）。ディレクトリや平坦なファイルリストを指定するとモデル種別判定に失敗する
2. **transformers 5.26 互換修正**：`moss_image_text_encoder.py` 内の `compute_default_rope_parameters(self.config, None)` を `compute_default_rope_parameters(self.config)` に修正しないと引数過多エラーが発生する
3. **Colab venv に pip が存在しない問題**：環境付属の `uv` を用い、`uv pip install --python <venv>/bin/python -e .` で依存パッケージを導入する
4. **Colab GPU のアイドル回収仕様**：確保した GPU セッションを放置すると回収されるうえ課金も継続するため、割り当て直後に学習処理を開始する必要がある

## 6. Anima キャラクター LoRA 2 本の学習と 6 者比較

### 6.1 同時実行設定と選定結果

同日の後続実験として、ベースモデルを **Anima-Base v1.0**（学習は DiffSynth 公式 Anima 例、推論は ComfyUI）へ切り替え、同一 Colab G4 上で **2 本のキャラクター LoRA を同時実行で学習**した（2 プロセス合計のピーク VRAM は 38 / 96 GB）。概要を表 6 に示す。

<p class="table-caption">表 6 Anima キャラクター LoRA 2 本の同時学習概要</p>

| LoRA 名称 | データセットと前処理 | 学習設定 | ステップ数 / 所要時間 | 選定結果 |
|---|---|---|---|---|
| `su_qinghan`（蘇清寒） | [XXAO]『清冷師尊 - 蘇清寒』196 枚（タイトル文字入り表紙を除外） | rank 32、lr 2e-5、repeat 2 × 5 epochs | 1,960 ステップ / 約 24.4 分（1,463 秒） | **epoch-4** |
| `mu_ningxue`（穆寧雪） | [半糖小菲猪]『契約獣穆寧雪』238 枚全量 | 同上 | 2,380 ステップ / 約 27.0 分（約 1,620 秒） | **epoch-4** |

MOSS の場合とは対照的に、学習率を 2e-5 まで抑えた本実験では、`epoch-0` と `epoch-4` の比較において両者とも**最終チェックポイント（`epoch-4`）が最良となり、過学習による崩壊は確認されなかった**。つまり「最終 epoch が最良か否か」は学習率設定に強く依存する。また、DiffSynth は **PEFT 形式のキー名**で出力するため ComfyUI では直接読み込めず、事前に **kohya 形式**へ変換する必要がある。

3 回の学習のデータ量・総ステップ数・所要時間を並べて比較すると（図 3）、データ規模と計算量は同水準にあり、ベースモデルと学習率が収束挙動を分けた主要因であることがわかる。

<figure>
  <img src="../assets/fig-training-ja.svg" alt="3 本の LoRA 学習のデータ量・総ステップ数・所要時間のグループ棒グラフ">
  <figcaption>図 3 3 本の LoRA 学習におけるデータ量・総ステップ数・壁時計所要時間の比較（本稿実測）。全実験とも rank 32、repeat 2、5 epochs とし、学習率は MOSS/leeai が 1e-4、Anima の 2 本が 2e-5 である。MOSS は 1 分間のスモークテストを含み、Anima 2 本は単一 GPU 上で同時実行した。</figcaption>
</figure>

図 4 は 4.4 節と本節の選定結果をまとめたものである。なお本図は定量測定曲線ではなく、同一プロンプト・同一シードでの目視評価から得た定性的傾向の模式図である。

<figure>
  <img src="../assets/fig-epoch-ja.svg" alt="学習率ごとの最良チェックポイント位置を示す定性傾向図">
  <figcaption>図 4 最良チェックポイント位置と学習率の関係（定性評価・無次元）。縦軸は同一プロンプト・同一シードでの目視による相対的な構造品質を示す。MOSS（lr 1e-4）は epoch-1 で最良となり以後悪化した（白丸は強度 0.7 で再評価した epoch-4 であり未回復）。Anima（lr 2e-5）は epoch-0 と epoch-4 を評価し（未サンプリング区間は破線）、最終点が最良であった。</figcaption>
</figure>

図 5 と図 6 に学習スループットおよび Anima データセット 2 本の解像度構成を補足する。図 5 について、蘇清寒と穆寧雪は同一 GPU を共有して同時実行したため、各 `it/s` 値は桁感の把握にとどめ、モデル間の直接的な速度優劣の根拠とはしない。

<figure>
  <img src="../assets/fig-throughput-ja.svg" alt="3 本の学習における実測スループット比較棒グラフ">
  <figcaption>図 5 3 本の学習の平均スループット比較（it/s、本稿実測）。MOSS/leeai は約 1.08 it/s（2,140 ステップ ÷ 約 33.0 分）、蘇清寒は約 1.34 it/s（1,960 ステップ ÷ 1,463 秒）、穆寧雪は約 1.47 it/s（2,380 ステップ ÷ 約 1,620 秒）。Anima 2 本は単一 GPU を共有して同時実行された。</figcaption>
</figure>

データセットの解像度分布（図 6）では、蘇清寒が 1328×1944 の縦長画像を中心とする一方、穆寧雪は 832×1216 が主体であり、元画像の解像度構成が明確に異なる。

<figure>
  <img src="../assets/fig-resolution-ja.svg" alt="Anima 用データセット 2 本の元解像度分布ヒストグラム">
  <figcaption>図 6 Anima 学習データセット 2 本の元画像解像度分布（本稿集計）。蘇清寒 n=196（表紙除外後）、穆寧雪 n=238。横軸はピクセル寸法、縦軸は該当枚数である。</figcaption>
</figure>

### 6.2 比較実験の設定

ベースモデルと LoRA による表現差を検証するため、共通の「センパイ」シーン（**図書館、クリーム色のニットセーター、チェック柄ロングスカート、本の束を抱える**、全組 `seed = 0`）を設定した。MOSS は自然言語プロンプト（50 ステップ / CFG 3.0）、Anima は Danbooru タグプロンプト（30 ステップ / CFG 4.0 / `er_sde`）を用い、キャラクター LoRA 適用組では服装と背景を固定したまま人物のみを対象キャラクターへ置き換えた。

### 6.3 6 者生成結果

共通シーンにおける 6 通りの生成結果を図 7 に示す（各パネルをクリックすると原寸画像を閲覧できる）。

<figure class="fig-compare">
  <div class="fig-grid cols-3">
    <div class="fig-panel">
      <a href="../assets/senpai-moss-lora.jpg"><img src="../assets/senpai-moss-lora.jpg" alt="図 7(a) MOSS-Image に leeai_renqi LoRA（強度 1.0）を適用した図書館人物画像"></a>
      <span class="fig-subcap">(a) MOSS + leeai_renqi (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-moss-base.jpg"><img src="../assets/senpai-moss-base.jpg" alt="図 7(b) LoRA なしの素の MOSS-Image による図書館人物画像"></a>
      <span class="fig-subcap">(b) MOSS（LoRA なし）</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-anima-base.jpg"><img src="../assets/senpai-anima-base.jpg" alt="図 7(c) LoRA なしの素の Anima による図書館人物画像"></a>
      <span class="fig-subcap">(c) Anima（LoRA なし）</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-bantan.jpg"><img src="../assets/senpai-bantan.jpg" alt="図 7(d) Anima に bantan 画風 LoRA（強度 0.95）を適用した図書館人物画像"></a>
      <span class="fig-subcap">(d) Anima + bantan (0.95)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-su.jpg"><img src="../assets/senpai-su.jpg" alt="図 7(e) Anima に蘇清寒 LoRA（強度 1.0）を適用した図書館人物画像"></a>
      <span class="fig-subcap">(e) Anima + su_qinghan (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-mu.jpg"><img src="../assets/senpai-mu.jpg" alt="図 7(f) Anima に穆寧雪 LoRA（強度 1.0）を適用した図書館人物画像"></a>
      <span class="fig-subcap">(f) Anima + mu_ningxue (1.0)</span>
    </div>
  </div>
  <figcaption>図 7 同一「センパイ」図書館シーンでの 6 者定性比較（<code>seed = 0</code>）。MOSS 組は自然言語プロンプト（50 ステップ、CFG 3.0）、Anima 組はタグ式プロンプト（30 ステップ、CFG 4.0、<code>er_sde</code>）を用いた。</figcaption>
</figure>

### 6.4 比較分析

図 7 の 6 枚の比較から、次の 4 点の定性的知見が得られる：

- **写実質感は `leeai_renqi` パッチに由来する**（図 7(a) vs 図 7(b)）：LoRA なしの MOSS はフラットで端正なアニメ調であるが、`leeai_renqi` を適用すると陰影と肌質が大きく写実的かつ重厚な方向へ移行する
- **ベースモデル間の出発点の差**（図 7(b) vs 図 7(c)）：同じ LoRA なし条件でも、素の Anima はイラスト題材における陰影の立体感や塗りの密度が高く、初期完成度で先行している
- **純粋な画風 LoRA による質感変換**（図 7(d) vs 図 7(c)）：`bantan` 画風 LoRA（0.95）を適用すると構図や服装の意味内容を保ったまま、光沢・霧感・暗調の図書館ライティングへと質感が全面的に変化し、6 枚中で最大の様式変化を示した
- **キャラクター LoRA 間のプロンプト侵食度の差**（図 7(e) vs 図 7(f)）：同じ強度 1.0 でも、`su_qinghan` は人物置換を行いつつ日常的なセーターと背景を維持する一方、`mu_ningxue` は通常のニットセーターをオフショルダーの胸元が開いた服へ書き換えた。データセットの視覚的傾向が均一かつ強いほど、高強度時に人物以外の指定を上書きしやすい

総括すると、清潔感のある日常イラストには素の Anima または `su_qinghan`、特定のアナログ厚塗り質感には `bantan`、強いキャラクター性（ただし服装プロンプトの補強が必要）には `mu_ningxue`、写実方向への誘導には `leeai_renqi` がそれぞれ適している。

## 7. 同構図統制対照実験（蘇清寒 vs 穆寧雪）

6 節が 2 つのベースとプロンプト体系を跨いでいたのに対し、本節では**単一ベース（Anima-Base）と同一構図プロンプト**に統制して 2 つの自学習キャラクター LoRA を比較する。2 組の構図は外部参考図からカメラワークと場面のみを抽出し、着衣を完全化した改変である。グループ B ではシードを厳密に固定し（`seed = 21`）、グループ A では当初の両者共通 `seed = 8` で衣装崩れが発生したため、プロンプト調整後の `mu_ningxue`（`seed = 8`）と服装強調およびシード変更を施した `su_qinghan`（`seed = 18`）を対比した。

### 7.1 グループ A：赤い長椅子・正面着座

赤い長椅子構図の比較結果を図 8 に示す。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-chaise-mu.jpg"><img src="../assets/ref-chaise-mu.jpg" alt="図 8(a) 赤い長椅子構図における穆寧雪 LoRA の生成結果（seed 8）"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 8)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-chaise-su.jpg"><img src="../assets/ref-chaise-su.jpg" alt="図 8(b) 赤い長椅子構図における蘇清寒 LoRA の生成結果（seed 18）"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 18)</span>
    </div>
  </div>
  <figcaption>図 8 グループ A（赤い長椅子・正面着座・赤幕背景）の比較結果。いずれも Anima-Base 上の同一基本構図から生成しており、<code>seed = 8</code> で発生した衣装崩れに対し、<code>su_qinghan</code> は服装プロンプト強化と <code>seed = 18</code> への変更で修復した。</figcaption>
</figure>

図 8 に示す通り、構図はほぼ 1:1 でありながら細部は各データセットの事前分布へ収束している。`su_qinghan` は顔の造形が明瞭でチークに目が埋もれず清冷な印象となり、リボンは青から青緑へ、黒の薔薇柄ストッキングは白の薔薇柄ロングソックスへ変化した一方、スカートの裾が欠損し脚部の露出が増えた。`mu_ningxue` は青いリボンと衣装の完全性を維持した。なお、当初の両者同一 `seed = 8` ではドレスが二本の布帯へ崩れる失敗が共通して起き、衣装重みの強化とシード変更によって解消した。

### 7.2 グループ B：俯瞰ベッド構図（同一 seed 21）

`seed = 21` を厳密に固定した俯瞰うつ伏せ構図では、環境様式と衣装完全性の差異がさらに明瞭に現れた（図 9）。

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-bed-mu.jpg"><img src="../assets/ref-bed-mu.jpg" alt="図 9(a) 俯瞰ベッド構図・seed 21 における穆寧雪 LoRA の生成結果"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 21)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-bed-su.jpg"><img src="../assets/ref-bed-su.jpg" alt="図 9(b) 俯瞰ベッド構図・seed 21 における蘇清寒 LoRA の生成結果"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 21)</span>
    </div>
  </div>
  <figcaption>図 9 グループ B（俯瞰うつ伏せ構図、厳密固定 <code>seed = 21</code>）の比較結果。ベース・構図プロンプト・シードのすべてを固定し、キャラクター LoRA のみを切り替えた。</figcaption>
</figure>

図 9 の通り、LoRA のみの切り替えによって空間様式と姿勢までが変化した。`su_qinghan` では彫刻入りの木製ヘッドボードと中華風の格子宮灯（`mu_ningxue` では洋風ベッドサイドランプ）へ環境全体が中華化され、脚部も後方へ跳ね上げる姿勢となり、額の印・唇・爪にかけて識別性の高い紫の配色系が統一された。ただし代償としてスカートはより短くタイトになり、衣装の完全性では `mu_ningxue` が上回った。

### 7.3 対照実験からの知見

同一ベース・同一構図・同一シードでの比較により、キャラクター LoRA の変更は**顔貌のみならず背景様式、服装の維持度、配色体系全体に波及する**ことが確認された。強度 1.0 における「何を着るか」という明示的プロンプトへの侵食は実在する（図 7(f) と同一の現象）。したがって再現性の高い制御には、適用強度・服装トークン重み・シード値の三要素で調整余地を確保することが不可欠である。

## 8. 結論

本稿の 3 本の学習実験および多条件比較から、以下の 4 点が結論づけられる：

- **少量データと軽量パッチでキャラクター特化が可能**：196〜238 枚、rank 32、約 2,000 ステップ、35 分以内の学習で実用的なキャラクター LoRA を構築でき、成果物容量は約 102–155 MB（ベースモデルの約 1/175–1/41、図 1）と保存・配布・切り戻しコストが極めて低い
- **最良エポックは学習率に依存し、各輪検証が必須**：学習率 1e-4 ではサンプリング範囲内最早期の `epoch-1` が最良で以後構造が劣化し、2e-5 では最終の `epoch-4` が最良であった（図 4）。全エポックを保存して同一プロンプト・同一シードで比較選定する手順が確実である
- **強度 1.0 では服装や環境まで書き換えられる**：キャラクター LoRA は顔だけでなく服装・背景・配色へもデータセット先験を波及させるため（図 7〜図 9）、制御には強度・プロンプト重み・シードの調整余地が必要となる
- **ベース選定は題材とライセンスで決める**：写実・汎用題材や Apache-2.0 の商用利用要件には MOSS-Image、アニメ題材と高速生成・低学習コストには Anima（ただし非商用モデルライセンスに留意）が適合する（表 2）

本研究の限界も明確である。3 回の学習は網羅的なハイパーパラメータ対照実験ではなく、各エポックの品質評価は目視による定性判断に基づいており、結論は「百枚規模の小データセット＋キャラクター/画風 LoRA」という条件の範囲に限定される。構造破綻サンプルのデータセット除去、画像ごとの詳細キャプション付与、および系統的な学習率比較実験は今後の課題とする。

## 参考文献

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> モデルカード. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> モデルカード. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (2026-12-07 閲覧)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (2026-12-07 閲覧)</p>
