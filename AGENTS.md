# AGENTS.md

このリポジトリは、**Google Colab（Gemini AI Pro 利用可能）** を使って、LLM などの機械学習モデルを自分の手で実装しながら勉強するためのプレイグラウンドです。

## 1. リポジトリの目的と方針

- **学習ファースト**: 動けばよいだけのコードではなく、仕組みをコードから読み解けることを最優先します。
- **自己完結・見返しやすさ（初学者フレンドリー）**: あとでノートブックを見返したとき、**そのノートブック単体を読むだけで初学者が「何をしているか・なぜそうするか」をある程度理解できる**状態を目指します。外部資料や口頭説明がないと分からない省略は避けます。
- **スクラッチ重視**: 最初の理解が必要な段階では、フレームワークの高レベル API で隠蔽せず、PyTorch などの基本部品で明示的に書きます。
- **再現性と手軽さ**: Google Colab 上でノートブックを上から順に実行すれば完結する構成を基本とします。
- **Gemini AI Pro の活用**: ユーザーが Colab 内の Gemini AI Pro に質問・解説依頼・改造依頼しやすいよう、セルの粒度とコメントを明確にします。

## 2. 想定環境

- 実行環境: **Google Colab**（GPU ランタイム T4 / L4 / A100 など。CPU でも動作確認できるようフォールバックを用意）
- 主なツール・ライブラリ: Python 3, PyTorch, Hugging Face `datasets`（必要に応じて `transformers`, `matplotlib` など）
- データソース: 原則として Hugging Face Hub などのオープンデータを使用し、取得に時間がかかりすぎないようサブセットや `streaming=True` を活用します。

## 3. ディレクトリ構成

題材ごとに連番ディレクトリを作成して管理します。

```text
ai-playground/
├── AGENTS.md
├── README.md
├── ROADMAP.md
├── 00_llm_fundamentals/
│   └── llm_fundamentals.ipynb            # LLM 実装前の基礎知識（テンソル・勾配・NN・softmax など）
├── 01_basic_llm/
│   └── basic_transformer_llm.ipynb       # Decoder-only Transformer のスクラッチ実装
├── 02_tokenizer_bpe/
│   └── bpe_tokenizer.ipynb               # Byte-level BPE のスクラッチ実装と日英効率比較
├── 03_modern_llm/
│   └── modern_transformer_llm.ipynb      # RMSNorm / RoPE / SwiGLU / GQA / Weight Tying とアブレーション
├── 04_training_basics/
│   └── training_and_kv_cache.ipynb       # SDPA / AMP / 勾配累積 / Cosine LR / KV Cache
├── 05_scaling_and_eval/
│   └── scaling_and_eval.ipynb            # スケーリング則の直感と選択式タスク評価
├── 06_sft_lora/
│   └── sft_lora.ipynb                    # LoRA / QLoRA SFT と Prompt Masking
├── 07_preference_tuning/
│   └── preference_tuning_dpo.ipynb       # DPO Loss スクラッチ実装と LoRA 選好学習
├── 08_abliteration_interp/
│   └── interp_and_steering.ipynb         # Difference-in-Means / Steering Vector / 直交化
└── 09_merging_and_data/
    └── merging_and_synthetic_data.ipynb  # Linear / SLERP / TIES マージと合成データ処理
```

新しい題材を追加する場合は、`10_.../`, `11_.../` のように番号を振って整理します。

## 4. ノートブック作成ルール（`.ipynb`）

Colab のコードを見ながら勉強でき、**後から見返してもそのノートブック単体で初学者が理解できる**形式にするため、以下を守ります。

1. **自己完結の解説（専門用語は初出でかみ砕く）**:
   - 各セクションの冒頭 Markdown セルに「何を実装するか」「なぜそれが必要か」「数式・データフローの直感」を書く。
   - `logits`, `softmax`, `Embedding`, `Cross-Entropy`, `勾配`, `残差接続`, `LayerNorm` などの専門用語は、**そのノートブック内の初出箇所で一言の定義やたとえ話を添える**。
   - 冒頭に「このノートブックの前提知識・ゴール・全体のデータフロー図（テキスト図で OK）」を置き、末尾に「振り返りチェック（用語まとめ）」を置く。
2. **テンソル形状をコメントで明記する**:
   - 例: `# x: (B, T, C)  B=バッチサイズ, T=系列長, C=埋め込み次元`
   - 処理が複雑な行には「何の値がどんな意味か」を短く補足する。
3. **1セル1責務**:
   - 準備・データ取得・モデル部品・確認・学習・生成を細かく分け、途中で値を表示して確認できるようにする。
4. **動作確認と可視化を入れる**:
   - モデルの入力・出力 shape の確認、Attention 重みの可視化、学習曲線（Train / Val Loss）のプロット、学習前後の生成結果の比較など、挙動を目で確認できるセルを必ず入れる。
5. **Colab 完結 & 軽量デフォルト**:
   - 先頭に `!pip install ...` など必要なセットアップを置く（Colab 標準で入っているものは重複インストールを避けてもよい）。
   - 乱数シードを固定し、`device = "cuda" if torch.cuda.is_available() else "cpu"` のように自動選択する。
   - ハイパーパラメータは 1 箇所（設定セル）にまとめ、無料〜T4 GPU で数分以内に試せるデフォルト値にする。
6. **次のステップ・質問ヒントを添える**:
   - ノートブック末尾に「実験アイデア」「Gemini AI Pro に投げてみると理解が深まる質問例」を載せる。

## 5. AI エージェントの作業規約

- **過度な抽象化・最適化をしない**: 学習の妨げになるトリッキーな実装や不要なクラス分割は避ける。
- **外部依存を増やしすぎない**: 題材の本質に必要なライブラリだけを使う。
- **変更後の検証**:
  - `.ipynb` を作成・更新したら、JSON として正しい `nbformat` 形式であることと、コードセル（シェルマジック `!` 等を除く）に Python 構文エラーがないことを検証する。
  - ローカルに GPU や依存パッケージがない場合は、実行確認できなかった範囲を正直に報告する。
- **コメントと言語**: ドキュメント・解説・コードコメントは原則日本語で記述する（変数名・クラス名・専門用語の英単語はそのまま使ってよい）。
