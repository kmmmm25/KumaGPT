# KumaGPT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kmmmm25/KumaGPT/blob/main/Kuma_GPT.ipynb)

KumaGPTは、**小規模な日本語GPTモデルをPyTorchで実装し、事前学習から教師ありファインチューニング（SFT）まで行う個人学習プロジェクト**です。

中心となるのは [Kuma_GPT.ipynb](Kuma_GPT.ipynb) です。Transformerの実装、SentencePieceトークナイザーの学習、日本語Wikipediaによる次トークン予測、会話データによるSFT、文章生成、チェックポイント保存までを扱っています。学習済みモデルを試すためのReact / FastAPI製ローカルチャットアプリも付属しています。

限られた計算資源を考慮したモデル設計に加え、学習の安定化を目的とした各種手法を取り入れ、事前学習からSFTまで一貫して実装しました。


## 現在の開発状況

現在は、初期モデルで確認された反復生成や意味の不整合、文脈保持能力の不足を改善するため、生成品質の評価基盤の整備と事前学習条件の最適化に取り組んでいます。

### 生成品質の評価基盤の整備

改善前後のモデルを同一条件で比較するため、日常応答・複数ターン会話・雑談・長めの応答・基本的な依頼理解からなる50シナリオの固定評価セットを作成しました。

各シナリオを0〜2点、合計100点で評価し、反復・意味破綻・文脈の取り違えなどの問題も記録することで、生成品質を定量的・定性的に比較できるようにしました。

### 事前学習条件の最適化

先行研究を参考に、限られた計算資源の下では、同一データの反復学習よりも学習データの拡充が汎化性能の向上につながるという仮説を立て、比較実験を実施しました。

総学習トークン数を約200Mに統一し、共通のTokenizer・検証データ・評価方法を用いて比較しました。

| Epoch |      学習データ量 | Train Loss | Validation Loss |
| ----: | ----------: | ---------: | --------------: |
|    20 | 約10M tokens |     3.2182 |          3.2594 |
|    10 | 約20M tokens |     3.2607 |          3.2115 |
|     5 | 約40M tokens |     3.2950 |      **3.1710** |

学習データ量を増やし、反復回数を減らすことで、Validation Lossが約2.71%低下しました。

今回の実験結果と計算コストを踏まえ、今後の事前学習では5エポックを採用する方針です。

なお、Validation Lossの改善が実際の会話品質の向上につながるかは未検証です。今後はContext長の拡張やSFTの改善を行い、固定評価セットによる生成品質の比較を実施します。

※ 現在公開しているNotebookおよびWebアプリの生成例は、これらの改善を反映する前のモデルに基づいています。

## Webアプリ画面

![KumaGPTのローカルWebアプリ](images/kumagpt-webapp.png)

ローカルWebアプリで実際に会話した画面です。同じ質問でもサンプリングによって回答が変わり、この例では首都を誤って「中国」と答えた後、次の生成では「東京」と正答しています。

## モデル構造

既存の学習済みモデルを使用せず、GPT-2系を参考にしたdecoder-only Transformerを定義し、ランダム初期化した重みから学習します。

| 項目 | ノートブックの設定 |
| --- | --- |
| トークナイザー | SentencePiece Unigram |
| 語彙サイズ | 8,000 |
| コンテキスト長 | 256トークン |
| Transformer層数 | 10 |
| 埋め込み次元 | 256 |
| Attentionヘッド数 | 4（各64次元） |
| FFN中間次元 | 1,024 |
| 活性化関数 | GELU |
| Dropout | 0.1（Attention / FFNの残差加算前） |
| 位置表現 | 学習可能な位置埋め込み |
| 正規化 | Pre-LayerNorm、最終LayerNorm |
| 重み共有 | 入力のトークン埋め込みと出力層の重み |
| パラメータ数 | 10,019,648（約10M） |

### 設計上の工夫

- **SentencePiece Unigram・語彙サイズ8,000：** 日本語のサブワード表現とEmbeddingのパラメータ数のバランスを考慮。
- **Weight Tying：** 入力Embeddingと出力層の重みを共有し、削減したパラメータをTransformer層に再配分。Colab上で実験可能な約10Mパラメータのモデルを構成。
- **Pre-LayerNorm・Dropout：** 勾配の伝播と学習の安定性を考慮し、Dropoutで過学習を抑制。

Attentionには `F.scaled_dot_product_attention(..., is_causal=True)` を使用し、未来のトークンを参照せずに次トークンを予測します。

> コード中の `d_head` は全ヘッドを合わせた投影次元（256）です。1ヘッドの次元は `d_head / h = 64` になります。

## 学習の流れ

### 1. データとトークナイザー

事前学習にはHugging Faceの [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) の日本語スナップショット `20231101.ja` を使用します。weikipediaなら広範囲な知識と日本語を同時に学べると考えたからです。

- 最初の95,000記事を学習用、次の5,000記事を検証用に使用。
- 学習用本文から、語彙数8,000、character coverage 0.9995のUnigramトークナイザーを学習。
- `<user>`、`<assistant>`、`<|endoftext|>` を独自の特殊トークンとして登録。

トークナイザーの出力は `kumagpt_unigram.model` と `kumagpt_unigram.vocab` です。**推論には、重みの学習時と同じ `.model` が必要**です。同じ語彙数でも、再学習でトークンIDが変われば互換性はありません。

### 2. 事前学習

記事をトークン化し、末尾に `<|endoftext|>` を付けて連結します。これを257トークンずつに分割し、先頭256トークンを入力、1トークンずらした256トークンを正解として学習します。端数は切り捨てます。

```python
input = batch_token[:, :-1]
target = batch_token[:, 1:]
logits, loss = model(input, target)
```

| 項目 | 設定 | 意図 |
| --- | --- | --- |
| バッチサイズ | 32 | 既存の実績を参考に採用。 |
| 最大入力長 | 256 | 既存の実績を参考に採用。 |
| 通常の1ステップの予測対象数 | 8,192トークン（32 × 256） |  |
| エポック数 | 20 | 推論モードでの検証用データのlossが最低になるのが20epoch以内だったのでこの数字を採用。 |
| Optimizer | AdamW | 既存の実績を参考に採用。 |
| 初期学習セルの学習率 | 5e-4 | 学習の更新幅が安定する数字を経験的に採用。 |
| 学習率スケジュール | 500ステップのLinear warmup → Cosine decay | 学習初期の急激なパラメータ更新による不安定な学習を避けるために導入。 |
| 最小学習率 | 1e-5 | 既存の実績を参考に採用。 |
| 損失 | 次トークン予測のCross Entropy | 既存の実績を参考に採用。 |

### 3. 会話データによるSFT

[llm-jp/oasst1-21k-ja](https://huggingface.co/datasets/llm-jp/oasst1-21k-ja) の会話を次の形式に変換し、事前学習後のモデルを全パラメータ更新でファインチューニングします。

```text
<user>ユーザーの発言
<assistant>アシスタントの回答<|endoftext|>
```

**入力には会話全体を含め、損失はアシスタントの回答と回答終了トークンだけで計算**します。ユーザー発言、ロールトークン、paddingのラベルは `-1` とし、`ignore_index=-1` で除外します。

```python
input = batch_token[:, :-1]
target = batch_label[:, 1:]
# model.forward内
loss = F.cross_entropy(
    logits.reshape(-1, logits.size(-1)),
    target.reshape(-1),
    ignore_index=-1,
)
```

- データは先頭19,047件を学習用、残りを検証用に分割します。
- 会話ごとに先頭257トークンまで切り詰め、短い会話はpaddingします。
- バッチサイズ32、学習率5e-4、20エポックを設定しています。
- 事前学習とは別のAdamWとwarmup / cosine schedulerを作成します。

## 記録された結果

| 段階 | 出力上のepoch | Train loss | Validation loss |
| --- | --- | --- | --- |
| 事前学習 | 19 | 3.269116 | 3.231879 |
| SFT | 0 | 3.114350 | 2.823942 |
| SFT | 15 | 1.564673 | 1.974916 |
| SFT | 19 | 1.511642 | 1.977618 |

loss集計はバッチごとの平均です。

最後の方はValidation lossが若干悪化しており、過学習の兆候が見られます。過学習も考えられますが、lossは小さいので事前学習済みのモデルの品質の低さやsftデータの品質の低さによる特定の応答パターンへの偏りなども考慮できます。もう少しepochを伸ばしてlossの行く先を観察して検討したいです。


使用しているモデルは汎化性能を重視するためValidation lossが最も低いものを使用しています。

### 代表的な生成例

以下は改善前の初期モデルの生成例です。基本的な質問には適切に応答できる場合がある一方、反復・意味の不整合・文脈保持には課題があります。

#### 1. 基本的な応答の成功例（Webアプリ）

```text
User: 日本の首都はどこですか？一文で答えてください。
KumaGPT: 日本の首都は東京です。
```

#### 2. 反復・意味の不整合（Notebook、SFT終盤の出力の一部）

```text
<user>犬ってどんな動物? <assistant>犬の祖先が犬の祖先だと仮定すると、犬の祖先が犬の祖先に移るか、犬が祖先に移るかどうかは、異なります。
```

#### 3. 文脈保持の失敗例（Webアプリ）

```text
User: 私の名前はタロウです。好きな食べ物はカレーです。覚えてください。
KumaGPT: カレーはカレーを食べないので、カレーを食べないのは恐れません。カレーを食べないのは、カレーを食べないのは恐れません。でも、カレーを食べないのは恐れません。カレーを食べないのは恐れません。

User: 私の名前と好きな食べ物は何でしたか？
KumaGPT: お役に立ててうれしいです。
```

Webアプリでの生成条件：`Temperature: 0.7` / `Top-k: 30`。掲載した応答は編集していません。

## 文章生成

生成は自己回帰方式で、直近256トークンを入力に次の1トークンをサンプリングします。`<user>` または `<|endoftext|>` を生成すると停止します。

## リポジトリ構成

```text
KumaGPT/
├── Kuma_GPT.ipynb                 # モデル実装・事前学習・SFT・生成
├── KumaGPT4.pt                    # Webアプリが使用するSFT済みモデル（Git管理外）
├── kumagpt_unigram.model          # KumaGPT4と組になるTokenizer（Git管理外）
├── kumagpt_unigram.vocab          # Tokenizer語彙表（Git管理外・推論には不要）
├── KumaGPT_backend_requirements.md
├── backend/
│   ├── app/                      # FastAPI・DB・推論処理
│   ├── requirements.txt
│   ├── requirements-model.txt
│   └── tests/
└── frontend/
    └── src/                      # Reactのチャット画面
```

## 付属のWebアプリ

学習結果をブラウザーから試すためのローカルアプリです。React / Viteのフロントエンドと、FastAPI / SQLAlchemy / SQLiteのバックエンドをHTTP APIで接続します。保存会話、一時会話、タイトル変更、会話削除に対応します。認証とストリーミングは未対応です。

### 生成設定

Webアプリの「生成設定」からTemperatureとTop-kを変更できます。

### 起動（Windows / PowerShell）

Python 3.11または3.12を推奨します。ターミナルを2つ開いて実行してください。

```powershell
# バックエンド
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

```powershell
# 別ターミナルでフロントエンド
cd frontend
Copy-Item .env.example .env
npm.cmd install
npm.cmd run dev
```

画面は http://localhost:5173 、APIドキュメントは http://localhost:8000/docs で開けます。現在の既定設定は `torch` モードで、プロジェクト直下の `KumaGPT4.pt` をKumaGPT本体として読み込みます。

### Webアプリが使用するモデル

現在のローカル構成では、次の2ファイルを組にして推論します。

- `KumaGPT4.pt`: Webアプリで実際に使用するSFT済みモデル本体。掲載してるジュピターノートブックと同じ内容を事前学習、sftともに19epoch学習済み。
- `kumagpt_unigram.model`: KumaGPT4の学習時に使用したSentencePiece Tokenizer

バックエンドを`backend`ディレクトリから起動する場合、設定は次のとおりです。

```dotenv
KUMAGPT_MODEL_BACKEND=torch
KUMAGPT_MODEL_PATH=../KumaGPT4.pt
KUMAGPT_TOKENIZER_PATH=../kumagpt_unigram.model
```

必要なライブラリは、バックエンドの仮想環境で `python -m pip install -r requirements-model.txt` を実行して導入します。モデルまたはTokenizerが見つからない場合は、バックエンド起動時にエラーになります。

推論時はCUDAが利用可能ならGPU、そうでなければCPUを使用します。Webアプリは直近10件のメッセージから、NotebookのSFT形式に合わせて `<user>`、`<assistant>`、`<|endoftext|>` を含むプロンプトを組み立てます。モデルに実際に渡るのは最大256トークンです。

APIテスト：

```powershell
cd backend
python -m pytest -q
```

## 現在の課題と改善方針

### 1. 生成品質の改善と定量的な評価

初期モデルでは、単語やフレーズの反復、意味の不整合、会話文脈の取り違えが確認されています。

事前学習条件の見直しによってValidation Lossの改善が得られましたが、実際の会話品質への影響は未検証です。

- 固定評価セットを用いた改善前後のモデルの比較
- 会話成立スコアや反復・意味破綻の発生率による改善効果の検証
- 生成結果の分析に基づく、さらなる改善方針の検討

### 2. Context長の拡張

現在のContext長は256トークンであり、長い文章の学習や複数ターンの会話において、必要な文脈を十分に扱えない可能性があります。

- 事前学習データおよびSFTデータのトークン長分布の調査
- Context長の拡張と、それに伴う計算コストの検証
- 文脈保持能力や文章の一貫性への影響の評価

### 3. SFT条件の最適化

初期モデルのSFTでは、学習終盤にValidation Lossがわずかに悪化する傾向が確認されました。また、会話データの切り詰めやデータ品質が生成品質に影響している可能性があります。

- SFTデータの品質・会話長・切り詰め率の調査
- 学習率やEpoch数などの学習条件の再検討
- 複数ターンの文脈を活用できる学習方法の検討
- 改善した事前学習済みモデルを用いたSFTと生成品質の評価

### 4. 限られた計算資源における学習効率の改善

総学習トークン数を統一した比較実験により、学習データ量を増やし、反復回数を減らすことでValidation Lossが改善することを確認しました。

今後も、モデル規模・学習データ量・学習条件のバランスを検討し、限られた計算資源の下で効率的に生成品質を向上させることを目指します。

### 関連ドキュメント

- [事前学習の改善実験](./docs/pretrain_experiments.md)
- [固定評価セット・採点基準](./docs/evaluation.md)
