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

## Tests

```bash
pytest -q
```