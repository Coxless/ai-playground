# AI Playground

Google Colab（Gemini AI Pro 利用可能）を使って、LLM などのモデルを自分の手で実装しながら勉強するためのリポジトリです。

## 教材一覧

| No. | 題材 | ノートブック | 内容 |
| --- | --- | --- | --- |
| 00 | LLM の基礎知識（PyTorch 入門） | [llm_fundamentals.ipynb](00_llm_fundamentals/llm_fundamentals.ipynb) | テンソル `(B, T, C)`、自動微分・勾配降下法、`nn.Linear`/`GELU`、`Embedding`、`softmax`/`Cross-Entropy`、最小の Bigram 言語モデル |
| 01 | 基本の LLM（ミニ GPT） | [basic_transformer_llm.ipynb](01_basic_llm/basic_transformer_llm.ipynb) | Hugging Face のオープンデータ（`roneneldan/TinyStories`）を使い、Decoder-only Transformer を PyTorch でスクラッチ実装・学習・生成する |
| 02 | BPE トークナイザー（スクラッチ実装） | [bpe_tokenizer.ipynb](02_tokenizer_bpe/bpe_tokenizer.ipynb) | Byte-level BPE をスクラッチ実装し、日英トークン効率・語彙サイズ実験、自作 BPE でのミニ GPT 学習まで体験する |
| 03 | 現代的 LLM（Llama 型）& アブレーション | [modern_transformer_llm.ipynb](03_modern_llm/modern_transformer_llm.ipynb) | RMSNorm・RoPE・SwiGLU・GQA・Weight Tying をスクラッチ実装し、1 要素ずつ差し替えるアブレーション実験を行う |
| 04 | 実践学習テクニック & KV Cache | [training_and_kv_cache.ipynb](04_training_basics/training_and_kv_cache.ipynb) | SDPA (FlashAttention)・Mixed Precision・勾配累積・Cosine LR・Gradient Clipping・KV Cache 高速生成を実装・計測する |
| 05 | スケーリング則 & タスク評価 | [scaling_and_eval.ipynb](05_scaling_and_eval/scaling_and_eval.ipynb) | Chinchilla 則の直感、XS/S/M/L モデルのスケーリング実験、Perplexity 以外の選択式ベンチマーク評価を実装する |
| 06 | LoRA / QLoRA 指示チューニング (SFT) | [sft_lora.ipynb](06_sft_lora/sft_lora.ipynb) | LoRA のスクラッチ確認、`transformers` + `peft` による SFT、Chat Template と Prompt Masking（`-100`）を学ぶ |
| 07 | 選好学習 (DPO) | [preference_tuning_dpo.ipynb](07_preference_tuning/preference_tuning_dpo.ipynb) | DPO Loss のスクラッチ実装、Chosen / Rejected ペアデータと LoRA による選好チューニング、報酬マージンの可視化 |
| 08 | 解釈可能性 & 表現工学 (Steering / 直交化) | [interp_and_steering.ipynb](08_abliteration_interp/interp_and_steering.ipynb) | Residual Stream の Difference-in-Means 抽出、Forward Hook での Steering Vector 制御、直交射影（Abliteration の数学）を実験する |
| 09 | モデルマージ・合成データ・CPT のコツ | [merging_and_synthetic_data.ipynb](09_merging_and_data/merging_and_synthetic_data.ipynb) | Linear / SLERP / TIES Merging のスクラッチ実装、合成データ作成パイプライン、日本語継続事前学習（CPT）のチェックリスト |

## ロードマップ

LLM の個人開発（基礎実装 → オープンモデルの改造・ポストトレーニング → 独自アーキテクチャ設計）に向けた全体ロードマップは [ROADMAP.md](ROADMAP.md) を参照してください。

## Google Colab での実行方法

1. Google Colab を開く（<https://colab.research.google.com/>）
2. 「アップロード」から `.ipynb` ファイルを選択（または GitHub に push した場合は GitHub タブから開く）
3. メニューの **ランタイム → ランタイムのタイプを変更 → GPU（T4 など）** を選択
4. ノートブックの上から順にセルを実行し、解説や途中の可視化を確認しながら進める

## リポジトリ方針

AI エージェント向けの方針・規約は [AGENTS.md](AGENTS.md) を参照してください。
