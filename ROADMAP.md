# LLM 個人開発ロードマップ

Google Colab（Gemini AI Pro 併用）を使って、**「基礎実装 → オープンモデルの改造・ポストトレーニング → 独自アーキテクチャの設計・検証」** まで到達するための実践ロードマップです。

各フェーズはリポジトリの連番ディレクトリ（`01_...`, `02_...`）としてノートブック化していく想定です。

---

## 全体像

```text
Phase 1: LLM の基礎をスクラッチで掴む
   ↓
Phase 2: 現代的 LLM の標準アーキテクチャ & 高速化
   ↓
Phase 3: オープンモデルの改造・Post-training（LoRA / DPO / Abliteration）
   ↓
Phase 4: 独自アーキテクチャの設計・実験・評価（個人開発の中核）
   ↓
Phase 5: 実用化（推論最適化・量子化・アプリ組み込み）
```

---

## Phase 1: LLM の基礎をスクラッチで掴む

**ゴール**: 「テキスト → トークン → Transformer → Loss → 自己回帰生成」の全工程を自分のコードで説明できる。

| 教材 | 学ぶこと | 完了の目安 |
| --- | --- | --- |
| `00_llm_fundamentals/` | テンソル `(B, T, C)`、自動微分・勾配降下法、`nn.Linear`/`GELU`、`Embedding`、`logits`/`softmax`/`Cross-Entropy`、Bigram モデル | ✅ 作成済み（CPU で数秒で完走） |
| `01_basic_llm/` | Decoder-only Transformer、Causal Self-Attention、文字トークナイザー、AdamW、Loss 曲線、サンプリング | ✅ 作成済み（Colab で学習〜生成を通せる） |
| `02_tokenizer_bpe/` | BPE（Byte-Pair Encoding）のスクラッチ実装、日本語/英語でのトークン効率・語彙サイズの違い | ✅ 作成済み（自作 BPE で encode/decode・日英比較・ミニ GPT 学習まで完結） |

**この段階で身につけたい感覚**
- テンソル形状 `(B, T, C)` を頭の中で追える
- train Loss と val Loss を見て「未学習 / 過学習 / ちょうど良い」を判断できる

---

## Phase 2: 現代的 LLM の標準アーキテクチャ & 高速化

**ゴール**: Llama / Qwen / Gemma など現代のオープンモデルの設計図（config と modeling コード）が読めるようになる。

| 教材 | 学ぶこと | 完了の目安 |
| --- | --- | --- |
| `03_modern_llm/` | **RMSNorm**（LayerNorm との違い）、**RoPE**（回転位置埋め込み）、**SwiGLU**（FFN）、**GQA**（Grouped-Query Attention）、**Weight Tying** | ✅ 作成済み（5 要素をスクラッチ実装しアブレーション比較） |
| `04_training_basics/` | **FlashAttention**（`F.scaled_dot_product_attention`）、**Mixed Precision（bf16/fp16）**、勾配累積（Gradient Accumulation）、Cosine LR Scheduler、Gradient Clipping、**KV Cache** による高速生成 | ✅ 作成済み（学習高速化・安定化と KV Cache 一致・速度比較） |
| `05_scaling_and_eval/` | パラメータ数・データ量・計算量の関係（スケーリング則の直感）、Perplexity 以外のベンチマーク評価（簡単な選択問題やタスク正答率） | ✅ 作成済み（XS〜L スケーリング実験と選択式評価） |

**重要ポイント**
- ここから **「1 要素だけ変えて Loss・速度・メモリを比較する（アブレーション実験）」** 癖をつけると、後の独自アーキテクチャ開発が圧倒的に強くなります。

---

## Phase 3: オープンモデルの改造・Post-training（挙動制御・無検閲化研究含む）

**ゴール**: ゼロから作らずに既存のオープンウェイトモデル（Qwen / Llama / Gemma 等）を自分の目的に合わせて改造・再学習できる。

| 教材 | 学ぶこと | 完了の目安 |
| --- | --- | --- |
| `06_sft_lora/` | `transformers` + `peft` での **LoRA / QLoRA** による指示チューニング（SFT）。Chat Template とデータ品質の重要性 | ✅ 作成済み（LoRA スクラッチ確認 + `peft` SFT + マスキング） |
| `07_preference_tuning/` | **DPO / ORPO / SimPO** などの選好学習（Preference Optimization）。望む回答・望まない回答のペアデータで挙動・口調・安全度合いを調整する | ✅ 作成済み（DPO Loss スクラッチ + LoRA 学習・比較） |
| `08_abliteration_interp/` | **Mechanistic Interpretability（機械論的解釈可能性）と表現工学**。モデル内部の活性（Residual Stream）を観察し、拒否方向（Refusal Direction）ベクトルを特定・直交化して**過剰な拒否を抑える（Abliteration）**手法や、Steering Vector で挙動をリアルタイム制御する実験 | ✅ 作成済み（無害な対比データで方向抽出・Steering・直交化を実装） |
| `09_merging_and_data/` | モデルマージ（Linear / SLERP / TIES）、合成データ（Synthetic Data）作成パイプライン、日本語継続事前学習（CPT）のコツ | ✅ 作成済み（3 手法スクラッチ + 合成データフィルタ + CPT 整理） |

> **安全・運用メモ**  
> Abliteration やアライメント解除は「モデルの内部表現がどう振る舞いを決めているか」を学ぶ上で非常に面白いテーマです。実験・公開時は、違法行為や他者への実害につながる用途を避け、ローカル／個人検証および各モデルのライセンス遵守を徹底しましょう。

---

## Phase 4: 独自アーキテクチャの設計・実験・評価（個人開発の中核）

**ゴール**: 自分の仮説をもとに新しい構造を実装し、「既存ベースライン（Llama 型）より何が良いか／悪いか」を定量的に検証できる。

### ステップの進め方
1. **既存モデルの小さな実験台（Testbed）を作る**
   - 10M〜100M パラメータ規模で、同じデータ・同じトークナイザー・同じ計算予算（FLOPs or 時間）で比較できるテンプレートを用意する。
2. **先行する非標準アーキテクチャを真似して実装する**
   - 例: **MoE（Mixture of Experts）**、**Linear Attention / Mamba（SSM）**、**Recurrent Depth / Loop Transformer**、**ハイブリッド（Attention + RNN/SSM）**、**Multi-Token Prediction**、**Sliding Window Attention**
3. **自分のアイデアを 1 つだけ足して比較する**
   - 一度に全部変えると何が効いたかわからなくなるため、**1 仮説 1 実験** を徹底する。
4. **計測項目を揃える**
   - 学習曲線（Token あたりの Loss、時間あたりの Loss）
   - VRAM 使用量・学習スループット（tokens/sec）
   - 推論速度（KV Cache サイズ含む）
   - 長文対応力（Needle-in-a-Haystack など）や下流タスク性能

---

## Phase 5: 実用化・リリース

**ゴール**: 自分で作った／改造したモデルを日常のツールやアプリから使えるようにする。

- **量子化 & ローカル推論**: GGUF（`llama.cpp`）、EXL2、bitsandbytes（4-bit / 8-bit）
- **API / 推論サーバー**: vLLM、Ollama、SGLang
- **モデル公開・共有**: Hugging Face Hub へのアップロード、Model Card の書き方（再現手順・評価結果・制限事項）
- **継続的改善**: 実際の使用ログから失敗ケースを集め、データセットを改善して再学習するサイクル

---

## 個人開発で挫折しないコツ

- **最初から大きいモデルを作ろうとしない**: Colab 無料〜T4/L4 で 5〜15 分で結果が出るサイズ（数M〜50M）でアイデアを検証し、当たったものだけ大きくする。
- **「実装 → 可視化 → 実験ノート」をセットにする**: 数値だけでなく Attention マップや内部活性、生成例の変化を見ると理解とモチベーションが続く。
- **Gemini AI Pro をペアプログラマにする**: 論文の数式を PyTorch コードに落とす、実装のバグや shape ミスを調べる、実験結果の考察を壁打ちする。
- **ハードウェア戦略**: 基礎〜独自アーキテクチャ検証は Colab T4 / L4 で十分。より大きいモデルの学習が必要になったら、A100（Colab）やスポット GPU レンタル（RunPod 等）をスポットで使う。
