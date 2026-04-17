# baysian-study-two

Continuous Bayesian study project for a black-box that returns real values in `[0, 1]`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy matplotlib pytest
```

## Quick Start

```bash
python run_demo.py
```

## Learning Path

1. Basic tutorial: `docs/tutorial.md`
2. Design details: `docs/continuous_prediction_design.md`
3. Advanced topics: `docs/advanced_continuous_topics.md`
4. Ollama operations: `docs/ollama_guide.md`

## Demo Scripts

- `run_demo.py`: Basic estimation output
- `analyze_convergence.py`: Mean convergence and interval width shrinkage
- `prior_sensitivity_demo.py`: Prior strength sensitivity
- `posterior_predictive_demo.py`: Observed vs posterior predictive
- `inference_comparison_demo.py`: Moment estimator vs MCMC

## Grounded Q&A

The repository now includes a CLI that answers questions using:

- project docs
- latest sample execution logs
- current code-change context from git diff

Run and capture a sample execution:

```bash
python qa_cli.py run run_demo.py
```

Ask a question with grounded context:

```bash
python qa_cli.py ask "Beta分布を使う理由は?"
```

Use Plan B (OpenAI API backend):

```bash
pip install openai
export OPENAI_API_KEY="your_api_key"
python qa_cli.py ask "この実験の推定結果を説明して" --backend openai --model gpt-4o-mini
```

API details for Plan B:

- Provider: OpenAI
- Endpoint style: Responses API via `openai` Python SDK
- Call used in code: `client.responses.create(...)`
- Model switch: CLI `--model` option
- Fallback: if API key/package is missing, the system falls back to KB answers

Use an open LLM backend (Ollama):

Detailed operational notes, resource constraints, and troubleshooting are documented in `docs/ollama_guide.md`.

This Codespace is configured with Ollama as a Dev Container service (`.devcontainer/devcontainer.json`).

```bash
# Option 1: In Codespace (recommended for this project)
# After Codespace initializes, Ollama service is ready at http://localhost:11434
# Initialize models:
bash .devcontainer/init-ollama.sh llama3.2:3b

# Then ask questions:
python qa_cli.py ask "この実験の推定結果を説明して" --backend ollama --model llama3.2:3b
```

```bash
# Option 2: Run locally with docker-compose
docker-compose up -d ollama
bash .devcontainer/init-ollama.sh llama3.2:3b
python qa_cli.py ask "この実験の推定結果を説明して" --backend ollama --model llama3.2:3b
```

```bash
# Option 3: Install Ollama natively (Mac/Linux/Windows)
# See https://ollama.ai for platform-specific installation
ollama serve &
bash .devcontainer/init-ollama.sh llama3.2:3b
python qa_cli.py ask "この実験の推定結果を説明して" --backend ollama --model llama3.2:3b
```

### Qwen (軽量モデル) を使う場合

Codespace のようなメモリの少ない環境では `qwen2.5:0.5b` が推奨です。397MB と小さく Runner クラッシュが起きにくいモデルです。

```bash
# モデルを取得
ollama pull qwen2.5:0.5b

# 1問だけ聞く
python qa_cli.py ask "Beta 分布を使う理由は？" --backend ollama --model qwen2.5:0.5b

# スクリプトを実行してから質問
python qa_cli.py run-and-ask run_demo.py "推定結果を説明して" --backend ollama --model qwen2.5:0.5b

# 対話モード
python qa_cli.py repl --backend ollama --model qwen2.5:0.5b
```

> モデル比較:
> | モデル | サイズ | Codespace 安定性 |
> |---|---|---|
> | `qwen2.5:0.5b` | 397 MB | ✅ 安定 (推奨) |
> | `llama3.2:3b` | 1.9 GB | ⚠️ メモリ不足でクラッシュの可能性あり |

Ollama backend notes:

- Endpoint: `${OLLAMA_BASE_URL:-http://localhost:11434}/api/chat`
- No external API key required
- Model persistence: stored in Docker volume `ollama-models` or `~/.ollama`
- If Ollama is not running, the system falls back to KB answers

Dev Container setup:

- `.devcontainer/devcontainer.json` defines Ollama as a companion service
- Port 11434 is forwarded for local access
- Run `bash .devcontainer/init-ollama.sh <model>` to pull and initialize models
- `docker-compose.yml` supports standalone Ollama deployment

Run a sample and ask immediately:

```bash
python qa_cli.py run-and-ask run_demo.py "さっきの出力の要点は?"
```

Interactive mode:

```bash
python qa_cli.py repl
```

## Tests

```bash
pytest -q
```