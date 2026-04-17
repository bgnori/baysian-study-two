# Ollama 運用ガイド

## 1. このプロジェクトでの位置づけ
このプロジェクトでは Q&A CLI のバックエンドとして以下を使えます。

- `kb`: ローカル知識ベース
- `openai`: OpenAI Responses API
- `ollama`: ローカルで動かすオープンLLM

Ollama を使うと外部APIキーなしで質問応答できますが、Codespace では CPU・メモリ制約の影響を強く受けます。

## 2. 基本コマンド
### サーバー起動
```bash
ollama serve
```

### モデル取得
```bash
ollama pull qwen2.5:0.5b
ollama pull llama3.2:3b
```

### 動作確認
```bash
curl http://127.0.0.1:11434/api/tags
```

### CLI から質問
```bash
python qa_cli.py ask "Beta 分布を使う理由は？" --backend ollama --model qwen2.5:0.5b
```

## 3. Codespace での推奨構成
Codespace ではまず軽量モデルから始めるのが安全です。

推奨順:
1. `qwen2.5:0.5b`
2. `llama3.2:3b`

理由:
- `qwen2.5:0.5b` は応答が速く、Codespace の CPU / 約8GiB メモリでも比較的安定
- `llama3.2:3b` はロード自体は通っても、生成中に runner が停止しやすい

## 4. このリポジトリで使う環境変数
[qa/llm_adapter.py](qa/llm_adapter.py) では以下を参照します。

- `OLLAMA_BASE_URL`
  - 既定値: `http://localhost:11434`
- `OLLAMA_TIMEOUT_SEC`
  - 既定値: `180`
  - 応答待ち秒数
- `OLLAMA_NUM_CTX`
  - 既定値: `2048`
  - コンテキスト長
- `OLLAMA_NUM_PREDICT`
  - 既定値: `192`
  - 最大生成トークン数

### 低リソース環境の推奨値
```bash
export OLLAMA_TIMEOUT_SEC=180
export OLLAMA_NUM_CTX=1024
export OLLAMA_NUM_PREDICT=128
```

## 5. 典型的な問題と対処
### 問題1: `timed out`
原因:
- モデルが重い
- 生成が長い
- CPU 推論が遅い

対処:
1. モデルを `qwen2.5:0.5b` に変える
2. `OLLAMA_TIMEOUT_SEC` を上げる
3. `OLLAMA_NUM_CTX` と `OLLAMA_NUM_PREDICT` を下げる

### 問題2: `runner stopped unexpectedly`
原因:
- Codespace のメモリ制約で runner が落ちている

確認できた症状:
- HTTP 500
- `runner process has terminated`
- `post predict ... EOF`

対処:
1. より軽いモデルを使う
2. 他プロセスを止めてメモリを空ける
3. より大きい Codespace マシンへ変更する

### 問題3: `server is not reachable`
原因:
- `ollama serve` 未起動
- `OLLAMA_BASE_URL` が違う

対処:
```bash
ollama serve
curl http://127.0.0.1:11434/api/tags
```

## 6. 初回セットアップ手順
### ネイティブ実行
```bash
ollama serve
ollama pull qwen2.5:0.5b
python qa_cli.py ask "Beta 分布を使う理由は？" --backend ollama --model qwen2.5:0.5b
```

### スクリプト利用
```bash
./init-ollama.sh qwen2.5:0.5b
```

このラッパーは実体である [.devcontainer/init-ollama.sh](.devcontainer/init-ollama.sh) を呼びます。

## 7. いま分かっている運用知見
- Codespace では `llama3.2:3b` は不安定になりやすい
- `qwen2.5:0.5b` は実用的な応答速度で動く
- Q&A の入力サイズ自体は大きすぎず、主因はプロンプト長より計算資源
- 現状の実装は失敗時に KB 回答へフォールバックするため、完全停止は避けられる

## 8. 推奨運用
学習用に安定性を優先するなら以下です。

```bash
export OLLAMA_TIMEOUT_SEC=180
export OLLAMA_NUM_CTX=1024
export OLLAMA_NUM_PREDICT=128
ollama serve
ollama pull qwen2.5:0.5b
python qa_cli.py ask "Beta 分布を使う理由は？" --backend ollama --model qwen2.5:0.5b
```

より大きいモデルを試すのは、軽量モデルでワークフローが安定した後に行うのが安全です。
