## Why

University quantitative finance clubs (such as UChicago Maroon Capital) need an offline-capable, mathematically rigorous trainer for market-making and probability interviews where pricing, Bayesian updating, order-book fills, and PnL attribution are strictly deterministic rather than hallucinated by an LLM. Building a deterministic-first Phase 1 local prototype with an optional local Ollama AI interviewer coach delivers realistic desk-style drills today while preserving clean decoupling for Phase 2 cloud deployment on Streamlit Community Cloud.

## What Changes

- Introduce the `quant-interview-lab/` Python application with a strict deterministic-first architecture separating quantitative math (`engine/`), optional local LLM coaching (`coach/`), and interactive UI (`app.py`).
- Add a deterministic Market-Making Engine (`engine/scenarios.py`, `engine/market_sim.py`) supporting 4 built-in probabilistic interview scenarios with dynamic mid-game Bayesian/Kalman signal reveals, a 10-round order-book simulator with informed vs. noise flow, real-time PnL attribution, and exact settlement against true value.
- Add a vectorized Monte Carlo Probability Lab (`engine/monte_carlo.py`) implementing 6 classic quant interview problems with interactive parameters, closed-form analytical solutions, LaTeX derivations, distribution samples, and Law of Large Numbers convergence trajectories executing 50,000 trials in under 0.5 seconds.
- Add a Local AI Interviewer Coach (`coach/interviewer.py`) connecting to the local Ollama OpenAI-compatible endpoint (`http://localhost:11434/v1`) defaulting to `qwen3.8:27b-mlx` (with selectable fallbacks `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, and `gpt-oss:20b`), returning Pydantic-validated `MarketMakerCritique` structured outputs grounded strictly in deterministic session JSON, with an automatic deterministic rule-based debrief fallback when Ollama is disabled or unavailable.
- Add a Streamlit web interface (`app.py`) providing sidebar mode/scenario/coach controls, the Market-Making Arena (KPI cards, Bayesian information feed, quote submission form, Plotly PnL/inventory & attribution charts, and end-of-game critique card), and the Monte Carlo Probability Lab (parameter sliders, KPI cards, distribution histogram, convergence curve, and expandable LaTeX derivation).

## Capabilities

### New Capabilities
- `market-making-engine`: Probabilistic market-making scenarios with exact Bayesian/Kalman mid-game reveals, 10-round counterparty order flow (noise and informed traders), PnL attribution, and final settlement.
- `monte-carlo-lab`: Fast vectorized NumPy Monte Carlo simulation solvers and exact closed-form analytical benchmarks for 6 classic quant interview probability problems.
- `ai-interviewer-coach`: Local Ollama OpenAI-compatible structured coaching rubric (`MarketMakerCritique`) strictly grounded in deterministic session summaries, with seamless deterministic rule-based fallback.
- `streamlit-trainer-ui`: Interactive two-mode Streamlit web UI (`Market-Making Arena` and `Monte Carlo Probability Lab`) with Plotly visualizations and Phase-2 cloud-ready AI Coach toggle.

### Modified Capabilities
<!-- None: greenfield project with no existing specs. -->

## Impact

- **New Project Directory**: `quant-interview-lab/` containing `app.py`, `requirements.txt`, `engine/` (`__init__.py`, `scenarios.py`, `market_sim.py`, `monte_carlo.py`), `coach/` (`__init__.py`, `interviewer.py`), and automated unit tests (`tests/`).
- **Dependencies**: `streamlit`, `numpy`, `pandas`, `plotly`, `pydantic`, `openai`, `scipy` (and `pytest` for verification).
- **External Integrations**: Optional local HTTP connection to Ollama at `http://localhost:11434/v1`; zero external financial APIs or internet access required at runtime.
