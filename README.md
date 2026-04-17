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