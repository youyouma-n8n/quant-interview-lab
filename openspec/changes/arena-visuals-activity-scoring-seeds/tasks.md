## 1. Deterministic Seeded Club Challenge (`engine/scenarios.py` & `engine/market_sim.py`)

- [x] 1.1 Add `generate_challenge_seed`, `normalize_challenge_seed`, and `seed_string_to_int` (SHA-256 modulo `2**32`) helpers in `quant-interview-lab/engine/scenarios.py`, and extend `create_scenario` to accept an optional `rng: np.random.Generator` instance; verify seed normalization, auto-generation (`MC-XXXX`), and SHA-256 hashing in `tests/test_scenarios.py`.
- [x] 1.2 Extend `MarketSessionState` and `MarketSessionState.new_session` in `quant-interview-lab/engine/market_sim.py` to accept `challenge_seed: Optional[str]`, store the normalized `challenge_seed`, expose the `is_complete` property, and drive both scenario generation and counterparty order flow from a single session-dedicated `np.random.default_rng(rng_seed)`; verify two sessions with identical `(scenario_id, "MAROON-01")` produce identical hidden $V$, Bayesian clues, fills, and `final_pnl` in `tests/test_market_sim.py`.

## 2. Granular Round Execution Records & Activity-Weighted Metrics (`engine/market_sim.py`)

- [x] 2.1 Enrich `RoundRecord` in `quant-interview-lab/engine/market_sim.py` with `noise_bought_lots`, `noise_sold_lots`, `informed_bought_lots`, `informed_sold_lots`, `round_summary_text`, and properties (`conditional_mean`, `end_inventory`, `round_volume`, `has_toxic_flow`); verify lot accounting and toxic/non-toxic summary text formatting in `tests/test_market_sim.py`.
- [x] 2.2 Implement `compute_session_metrics` in `quant-interview-lab/engine/market_sim.py` computing `total_volume_traded`, `active_rounds_count`, `informed_rounds`, `passive_quoting_penalty` (`total_volume_traded < 12` or `active_rounds_count < 4`), `max_allowed_spread_score` (`4` when penalized else `10`), and `max_allowed_inventory_score` (`5` when penalized else `10`), and include them in `to_session_summary()`; verify passive vs. active sessions in `tests/test_market_sim.py`.

## 3. AI Interviewer Coach Liquidity Guardrails (`coach/interviewer.py`)

- [x] 3.1 Update `SYSTEM_PROMPT`, `deterministic_rule_debrief`, and `evaluate_session` in `quant-interview-lab/coach/interviewer.py` to enforce the liquidity obligation (`spread_discipline_score <= 4` and `inventory_control_score <= 5` whenever `passive_quoting_penalty` is `True`, including deterministic post-validation clamping on Ollama outputs) and require `adverse_selection_diagnosis` to cite `total_volume_traded` and informed-flow round numbers (or wide-spread passivity); verify passive-cap enforcement for both rule-based fallback and mocked Ollama responses in `tests/test_interviewer.py`.

## 4. Streamlit Arena UI, Quote Corridor Chart & Trade Tape (`app.py`)

- [x] 4.1 Add the `Challenge Seed (Optional)` sidebar input (`placeholder="MAROON-01"`) and `Active Seed: <SEED>` badge under `Market-Making Arena` in `quant-interview-lab/app.py`, wiring `Reset / New Session` to initialize with the entered seed and `Start New Session / Next Challenge` to launch a fresh challenge; verify via `tests/test_app_ui.py`.
- [x] 4.2 Update `Market-Making Arena` top 4 KPI cards, instant round feedback banner, and post-settlement form lock in `quant-interview-lab/app.py`: sync top KPIs on `session.is_complete` (`Status: Settled (10/10)` | `Final Net Inventory` | `Total Volume Traded` | green/red `Final Settled PnL`), show `st.warning` / `st.info` round execution banner directly above the quote form, and hide `Submit Quote` on settlement in favor of `Start New Session / Next Challenge`; verify via `tests/test_app_ui.py`.
- [x] 4.3 Replace the primary arena trajectory visual with the 2-row shared-X Plotly `Quote Corridor & Inventory Trajectory` (`70%`/`30%` height: Bid/Ask shaded ribbon + dashed gold `E[V|F_t]` + post-settlement solid `True Value V` line in Row 1, blue/orange `Cumulative Net Inventory` bars in Row 2) and add the visible Round-by-Round Trade Tape `st.dataframe` (`Round`, `Bid`, `Ask`, `E[V|F_t]`, `Noise Fills`, `Informed Fills`, `Net Inv`, `MTM PnL`) immediately above settlement; verify mid-game and post-settlement rendering in `tests/test_app_ui.py`.

## 5. End-to-End Verification

- [x] 5.1 Run the full automated `pytest` suite across all unit and Streamlit `AppTest` UI tests and verify 100% pass rate with zero regressions.
- [x] 5.2 Run a live verification check of passive-quoting score caps (`< 12` lots traded) against both `deterministic_rule_debrief` and local Ollama `qwen3.8:27b-mlx`, confirming `spread_discipline_score <= 4` and `inventory_control_score <= 5`.
