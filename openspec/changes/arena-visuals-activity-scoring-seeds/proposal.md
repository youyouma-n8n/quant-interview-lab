## Why

In the Phase 1 prototype of the Quant Market-Making Trainer, candidates can still game high `Spread Discipline` and `Inventory Control` scores by quoting artificially wide spreads with minimal volume, lack an immediate visual quote-corridor view against conditional fair value and true settlement value, and cannot replay identical scenarios head-to-head with club peers. Adding deterministic club challenge seeds, liquidity-obligation scoring caps, instant per-round execution feedback, and a dual-panel Quote Corridor + Trade Tape experience turns the arena into a competitive, realistic desk simulation for university quant club sessions.

## What Changes

- **Deterministic Seeded Club Challenge (`engine/scenarios.py`, `engine/market_sim.py`, `app.py`):** Accept an optional string `challenge_seed` (stripped and upper-cased, auto-generating a shareable code such as `MC-8421` when blank), derive a deterministic 32-bit integer RNG seed via SHA-256, and drive a session-dedicated `np.random.default_rng(rng_seed)` for hidden true value $V$, mid-game Bayesian clues, and counterparty order flow so identical `(scenario_id, challenge_seed)` pairs reproduce identical markets across devices. Expose a sidebar `Challenge Seed (Optional)` input and active seed badge.
- **Per-Round Execution Breakdown & Trade Tape (`engine/market_sim.py`, `app.py`):** Enrich `RoundRecord` with granular lot counts (`noise_bought_lots`, `noise_sold_lots`, `informed_bought_lots`, `informed_sold_lots`), `conditional_mean`, `end_inventory`, and human-readable `round_summary_text`. Display an instant round feedback banner (`st.info` for normal flow, `st.warning` when toxic informed flow hits) above the quote form and render a visible 10-round Trade Tape `st.dataframe`.
- **Activity-Weighted Liquidity Obligation & Scoring Guardrails (`engine/market_sim.py`, `coach/interviewer.py`):** Add `compute_session_metrics` computing `total_volume_traded`, `active_rounds_count`, `passive_quoting_penalty` (when `total_volume_traded < 12` or `active_rounds_count < 4`), `max_allowed_spread_score = 4`, and `max_allowed_inventory_score = 5`. Enforce these liquidity caps deterministically in both `deterministic_rule_debrief` and the Ollama `qwen3.8:27b-mlx` coach prompt + post-validation guardrails, and require multi-round volume/informed-round grounding.
- **Post-Settlement State Lock, Top KPI Sync & Dual-Panel Quote Corridor Chart (`app.py`):** Expose `session.is_complete` (aligned with `is_settled`), switch top 4 KPI cards upon settlement to `Status: Settled (10/10)` | `Final Net Inventory` | `Total Volume Traded` | color-coded `Final Settled PnL`, lock/hide the `Submit Quote` form on settlement in favor of a prominent `Start New Session / Next Challenge` button, and render a 2-row shared-X Plotly Quote Corridor (`User Bid`/`User Ask` shaded ribbon, dashed gold $E[V \mid \mathcal{F}_t]$, solid `True Value V` line once settled) + `Cumulative Net Inventory` bar chart (blue positive, orange negative).

## Capabilities

### New Capabilities
- `seeded-club-challenge`: Deterministic SHA-256 string-seeded session generation (`challenge_seed`) reproducing identical true value, Bayesian clues, and counterparty order flow across devices, with auto-generated shareable seed codes and sidebar seed controls.
- `activity-weighted-scoring`: Minimum liquidity obligation metrics (`total_volume_traded`, `active_rounds_count`, `passive_quoting_penalty`) and hard score caps (`spread_discipline_score <= 4`, `inventory_control_score <= 5`) enforced across both deterministic rule-based debriefing and the local Ollama AI coach.
- `arena-visuals-and-tape`: Granular per-round execution summaries, instant round feedback banners (`st.info` / `st.warning`), post-settlement form lock and KPI sync, dual-panel Plotly Quote Corridor + Inventory chart, and visible Round-by-Round Trade Tape table.

### Modified Capabilities
<!-- No archived base specs exist in openspec/specs/ yet; all deltas are declared as focused additive capabilities above so they compose cleanly with quant-market-making-trainer regardless of archive order. -->

## Impact

- **Modified Code**: `quant-interview-lab/engine/scenarios.py`, `quant-interview-lab/engine/market_sim.py`, `quant-interview-lab/coach/interviewer.py`, `quant-interview-lab/app.py`.
- **Tests**: Extend `tests/test_scenarios.py`, `tests/test_market_sim.py`, `tests/test_interviewer.py`, and `tests/test_app_ui.py` to cover SHA-256 seed reproducibility, passive-quoting score caps (fallback + mocked/live Ollama), granular `RoundRecord` tape fields, settlement KPI sync/form lock, and Quote Corridor rendering.
- **Dependencies**: Zero new third-party dependencies (uses Python stdlib `hashlib` and `secrets`/`random` alongside existing NumPy, Plotly, Pydantic, OpenAI, and Streamlit).
