## 1. Project Scaffold & Dependencies

- [x] 1.1 Create the `quant-interview-lab/` directory structure (`engine/__init__.py`, `coach/__init__.py`, `tests/`, `requirements.txt`) with Python 3.9+ compatible `from __future__ import annotations` headers and verify all expected directories and package files exist.
- [x] 1.2 Populate `quant-interview-lab/requirements.txt` with `streamlit`, `numpy`, `pandas`, `plotly`, `pydantic`, `openai`, and `scipy`, and verify imports succeed in the active Python environment.

## 2. Deterministic Market-Making Engine (`engine/scenarios.py` & `engine/market_sim.py`)

- [x] 2.1 Implement `MarketScenario` and the four probabilistic scenarios (`dice_sum_3`, `order_stats_max4`, `correlated_spread`, `cards_red_count`) in `quant-interview-lab/engine/scenarios.py` with exact initial and conditional Bayesian/Kalman expectation $E[V \mid F_t]$ and standard deviation $\sigma_t$ updates at their scheduled reveal rounds; verify via unit tests in `tests/test_scenarios.py` covering prior moments, reveal timing, and exact posterior updates for all 4 scenarios.
- [x] 2.2 Implement `MarketSessionState`, quote validation (`user_bid < user_ask`, `1 <= max_lot_size <= 10`, pre-settlement guard), 10-round counterparty order flow (2–4 orders/round; 65% Noise Trader with spread-dependent fill probability, 35% Informed Trader trading up to `max_lot_size` when $|V - \text{quote}| > 0.15\sigma_t$), per-round PnL attribution (`net_inventory`, `cash_balance`, `mid_price_t`, `mtm_pnl`, `realized_spread_capture`, `adverse_selection_loss`, `inventory_penalty_score`), Round-10 exact settlement (`final_pnl == cash_balance + net_inventory * V`, `efficiency_sharpe`), and deterministic session summary JSON export in `quant-interview-lab/engine/market_sim.py`; verify via `tests/test_market_sim.py`.

## 3. Vectorized Monte Carlo Probability Lab (`engine/monte_carlo.py`)

- [x] 3.1 Implement vectorized NumPy solvers, exact closed-form analytical benchmarks, log-spaced convergence trajectories, and LaTeX derivations for all 6 problems (`gamblers_ruin`, `consecutive_coin_flips`, `broken_stick_triangle`, `secretary_problem`, `penneys_game`, `dice_max_reroll`) returning the standardized 10-key `MonteCarloResult` dict in `quant-interview-lab/engine/monte_carlo.py`; verify schema compliance and exact analytical edge cases in `tests/test_monte_carlo.py`.
- [x] 3.2 Run benchmark assertions in `tests/test_monte_carlo.py` executing `n_trials = 50_000` on all 6 problems with default parameters and verify each completes in under 0.5 seconds and converges within ±1.0% relative error (`rel_error_pct <= 1.0`).

## 4. Local Ollama AI Interviewer Coach (`coach/interviewer.py`)

- [x] 4.1 Implement `MarketMakerCritique` Pydantic schema (`spread_discipline_score` 1–10, `inventory_control_score` 1–10, `adverse_selection_diagnosis` ≤ 450 chars, `desk_improvement_tip` ≤ 350 chars), OpenAI-compatible Ollama client (`http://localhost:11434/v1`, `api_key="ollama"`, `timeout=120.0`, default model `qwen3.8:27b-mlx`, selectable fallbacks `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, `gpt-oss:20b`, `extra_body={"options": {"num_ctx": 4096, "temperature": 0.15}}`), strict JSON grounding prompt, `<think>`/JSON response extraction, and `deterministic_rule_debrief(session_summary)` zero-crash fallback in `quant-interview-lab/coach/interviewer.py`; verify mocked Ollama success, malformed output fallback, connection-error fallback, and disabled-coach path in `tests/test_interviewer.py`.

## 5. Streamlit Interactive Application (`app.py`)

- [x] 5.1 Implement sidebar controls in `quant-interview-lab/app.py`: mode radio (`Market-Making Arena` | `Monte Carlo Probability Lab`), mode-aware scenario/problem selector, `Reset / New Session` button, and collapsible `Local AI Coach (Ollama)` expander (`Enable Local AI Coach (Ollama)` checkbox defaulting to `True`, Base URL input, Model dropdown defaulting to `qwen3.8:27b-mlx`); verify `app.py` compiles cleanly and initializes state without errors.
- [x] 5.2 Implement the `Market-Making Arena` view in `quant-interview-lab/app.py`: 4 top KPI cards (`Round (X / 10)`, `Net Inventory`, `Realized Spread Capture`, `Current MTM / Final PnL`), Bayesian Information Feed banner, compact quote `st.form` (`Bid`, `Ask`, `Max Lot Size`, `Submit Quote`) with inline validation errors, dual-axis Plotly `Cumulative PnL & Inventory Trajectory` chart, Plotly `PnL Attribution Breakdown` waterfall chart, round blotter/log, and post-Round-10 `Interviewer Rubric & Critique Card`; verify full 10-round session flow via headless Streamlit/AppTest or programmatic smoke check.
- [x] 5.3 Implement the `Monte Carlo Probability Lab` view in `quant-interview-lab/app.py`: per-problem interactive parameter sliders, `Run 50,000 Simulations` button, 3 KPI cards (`Analytical Exact Value`, `Monte Carlo Empirical Mean`, `Relative Error (%)`), side-by-side Plotly `Simulated Outcome Distribution Histogram` (with vertical dashed line at `analytical_value`) and log-scale `Law of Large Numbers Convergence Curve`, and expandable `Analytical Mathematical Derivation` LaTeX block; verify all 6 problems render without runtime exceptions.

## 6. End-to-End Verification

- [x] 6.1 Run the full automated test suite across `tests/test_scenarios.py`, `tests/test_market_sim.py`, `tests/test_monte_carlo.py`, and `tests/test_interviewer.py` and verify 100% pass rate with zero external network dependencies.
- [x] 6.2 Perform a live verification check of `coach/interviewer.py` against local Ollama (`qwen3.8:27b-mlx`) when Ollama is running (or verify clean fallback if offline) and smoke-test launching `streamlit run quant-interview-lab/app.py` to confirm zero startup errors.
