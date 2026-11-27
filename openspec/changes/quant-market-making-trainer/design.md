## Context

This is a greenfield Phase 1 local prototype located in `quant-interview-lab/` inside the workspace root (see `proposal.md` for motivation and scope). The local environment currently has system Python 3.9.6 (`/usr/bin/python3`), so code MUST remain compatible with Python 3.9+ (using `from __future__ import annotations`, avoiding 3.10+ runtime-only syntax where not guarded) while working seamlessly on Python 3.10–3.12+ (including Streamlit Community Cloud in Phase 2).

All quantitative calculations, probabilistic sampling, Bayesian updates, order-book matching, PnL attribution, and Monte Carlo simulations reside strictly in `engine/` with zero LLM dependencies. Optional qualitative desk coaching resides in `coach/` behind an explicit toggle and deterministic fallback.

## Goals / Non-Goals

**Goals:**
- Deliver a deterministic, unit-tested quantitative engine (`engine/`) with exact closed-form conditional expectations/variances and exact settlement accounting (`final_pnl == cash_balance + net_inventory * true_value`).
- Guarantee sub-0.3s (strictly < 0.5s) vectorized execution for 50,000 trials across all 6 Monte Carlo interview problems with convergence within ±1.0% of exact analytical solutions.
- Integrate local Ollama (`http://localhost:11434/v1`, default `qwen3.8:27b-mlx`) with Pydantic `MarketMakerCritique` structured output and zero-crash `deterministic_rule_debrief` fallback.
- Provide a clean, responsive Streamlit + Plotly UI (`app.py`) ready for Phase 2 Streamlit Community Cloud deployment simply by defaulting or toggling off the local Ollama coach.

**Non-Goals:**
- Multi-user authentication, persistent databases, or leaderboards (deferred to Phase 2+).
- Live market data feeds, broker APIs, or external cloud LLM APIs.
- Continuous-time limit order book microstructure (LOB queues/cancels); the trainer uses discrete 10-round quote-driven market making.

## Decisions

### 1. Project Layout & Module Boundaries
Place the application in `quant-interview-lab/` exactly as specified:
```text
quant-interview-lab/
├── app.py
├── requirements.txt
├── engine/
│   ├── __init__.py
│   ├── scenarios.py
│   ├── market_sim.py
│   └── monte_carlo.py
├── coach/
│   ├── __init__.py
│   └── interviewer.py
└── tests/
    ├── test_scenarios.py
    ├── test_market_sim.py
    ├── test_monte_carlo.py
    └── test_interviewer.py
```
**Rationale:** Separating `engine/` (pure NumPy/SciPy/stdlib) from `coach/` (OpenAI SDK + Pydantic) and `app.py` (Streamlit + Plotly) enables headless unit testing and Phase 2 cloud deployment with zero core refactoring.
**Alternative considered:** Putting files directly at repository root. Rejected because the proposal explicitly defines `quant-interview-lab/` as the package root and keeps `openspec/` cleanly separated from application code.

### 2. Exact Conditional Bayesian Math in `engine/scenarios.py`
Represent scenarios via a `MarketScenario` dataclass plus scenario-specific state holding the sampled hidden realizations and a reveal schedule:
- **`dice_sum_3`**: Sample $D_1, D_2, D_3 \sim \text{Uniform}\{1..6\}$. Initial $E[V] = 10.5$, $\sigma_0 = \sqrt{3 \cdot 35/12} = \sqrt{8.75} \approx 2.9580$.
  - After Round 3 (visible before Round 4): reveal $D_1 \implies E[V \mid F_t] = D_1 + 7.0$, $\sigma_t = \sqrt{2 \cdot 35/12} \approx 2.4152$.
  - After Round 6 (visible before Round 7): reveal $D_2 \implies E[V \mid F_t] = D_1 + D_2 + 3.5$, $\sigma_t = \sqrt{35/12} \approx 1.7078$.
- **`order_stats_max4`**: Sample $U_1, U_2, U_3, U_4 \sim \text{Uniform}(0, 100)$. Let $c$ be the maximum of revealed draws ($c = 0$ before any reveal) and $k \in \{4, 3, 2\}$ be the count of unrevealed draws; let $a = c / 100$.
  - Exact CDF of $Z = V/100$ on $[a, 1]$ is $F_Z(z) = z^k$ with point mass $a^k$ at $z = a$.
  - Exact conditional expectation: $E[V \mid F_t] = 100 \cdot \frac{k + a^{k+1}}{k + 1}$.
  - Exact second moment: $E[V^2 \mid F_t] = 100^2 \cdot \frac{k + 2a^{k+2}}{k + 2}$, giving exact $\sigma_t = \sqrt{E[V^2 \mid F_t] - E[V \mid F_t]^2}$.
  - *Math precision note:* At $t = 0$ ($k = 4, a = 0$), $E[V] = 80.0$ and the exact standard deviation of $\text{Beta}(4, 1) \times 100$ is $100\sqrt{2/75} \approx 16.33$ (whereas $14.14$ in the brief corresponds to $\sqrt{200}$). The engine uses the exact analytical Beta/order-statistic variance so theoretical spreads and tests remain mathematically exact.
  - Reveals: $U_1$ after Round 3 (before Round 4), $U_2$ after Round 6 (before Round 7).
- **`correlated_spread`**: Sample $(X, Y)$ from bivariate normal with $\mu_X = 50, \sigma_X = 10, \mu_Y = 30, \sigma_Y = 8, \rho = 0.6$, and $V = X - Y$. Initial $\mu_0 = 20.0$, $\sigma_0^2 = 100 + 64 - 2(0.6)(10)(8) = 68$, $\sigma_0 \approx 8.2462$.
  - At Rounds 4 and 7 (visible before quoting Rounds 4 and 7): reveal noisy signal $S_t = V + \epsilon_t$ with $\epsilon_t \sim N(0, 4^2)$.
  - Exact Kalman / conjugate Normal-Normal posterior update with $\sigma_\epsilon^2 = 16$:
    $$\tau_{\text{post}} = \tau_{\text{prior}} + \frac{1}{16}, \quad \mu_{\text{post}} = \frac{\tau_{\text{prior}} \mu_{\text{prior}} + S_t / 16}{\tau_{\text{post}}}, \quad \sigma_{\text{post}} = \frac{1}{\sqrt{\tau_{\text{post}}}}$$
- **`cards_red_count`**: Draw 10 cards without replacement from 26 red / 26 black cards; $V = 10 \times R_{10}$. Initial $E[V] = 50.0$, $\sigma_0 = 10\sqrt{10 \cdot 0.5 \cdot 0.5 \cdot \frac{42}{51}} \approx 14.3486$.
  - Reveals: 3 drawn cards at Round 3 (before quoting Round 3) and 3 more at Round 6 (before quoting Round 6).
  - Given $n_{\text{obs}}$ revealed cards containing $r_{\text{obs}}$ red cards, remaining $m = 10 - n_{\text{obs}}$ cards are Hypergeometric from $N_{\text{rem}} = 52 - n_{\text{obs}}$ cards with $K_{\text{rem}} = 26 - r_{\text{obs}}$ red cards:
    $$E[V \mid F_t] = 10\left(r_{\text{obs}} + m \frac{K_{\text{rem}}}{N_{\text{rem}}}\right), \quad \text{Var}(V \mid F_t) = 100 \cdot m \frac{K_{\text{rem}}}{N_{\text{rem}}} \left(1 - \frac{K_{\text{rem}}}{N_{\text{rem}}}\right) \frac{N_{\text{rem}} - m}{N_{\text{rem}} - 1}$$

**Rationale:** Exact closed-form posteriors eliminate Monte Carlo noise inside the market-making engine and guarantee deterministic testability with fixed `seed`.

### 3. Order-Book Matching & PnL Attribution in `engine/market_sim.py`
Use `MarketSessionState` (dataclass) with a dedicated `np.random.Generator` seeded optionally for deterministic replay and testing.
- **Order arrival per round $t \in \{1..10\}$**: Draw $n_{\text{orders}} \in \{2, 3, 4\}$ uniformly. For each order:
  - Classify as Noise Trader with probability $0.65$, Informed Trader with probability $0.35$.
  - **Noise Trader**: Compute spread $s = \text{ask} - \text{bid}$. If $s \le 2.5 \sigma_t$, fill probability $p_{\text{fill}} = 1.0$; otherwise smooth exponential decay $p_{\text{fill}} = \exp(-(s / \sigma_t - 2.5))$ (always $< 1.0$, shrinking smoothly for wide quotes). If filled, pick buy/sell 50/50 and quantity uniformly in $\{1, \dots, \text{max\_lot\_size}\}$.
    - If trader buys (lifts ask): market maker sells `qty` at `user_ask` (`delta_inv = -qty`, `delta_cash = +qty * user_ask`).
    - If trader sells (hits bid): market maker buys `qty` at `user_bid` (`delta_inv = +qty`, `delta_cash = -qty * user_bid`).
  - **Informed Trader**: Knows true $V$.
    - If $V > \text{user\_ask} + 0.15\sigma_t$: aggressively lifts `user_ask` for full `max_lot_size` (`delta_inv = -max_lot_size`, `delta_cash = +max_lot_size * user_ask`).
    - Else if $V < \text{user\_bid} - 0.15\sigma_t$: aggressively hits `user_bid` for full `max_lot_size` (`delta_inv = +max_lot_size`, `delta_cash = -max_lot_size * user_bid`).
    - Otherwise: no trade.
- **PnL Attribution Definitions**:
  - `realized_spread_capture` (cumulative across noise fills): for each noise fill of size $q$ at execution price $p_{\text{exec}}$ against current theoretical fair value $\mu_t = E[V \mid F_t]$:
    - Market maker sells at ask: $+q \cdot (\text{user\_ask} - \mu_t)$
    - Market maker buys at bid: $+q \cdot (\mu_t - \text{user\_bid})$
  - `adverse_selection_loss` (cumulative across informed fills, stored as a non-negative loss magnitude, displayed negatively in waterfall attribution): for each informed fill against true value $V$:
    - Market maker sells at ask when $V > \text{user\_ask}$: $+q \cdot (V - \text{user\_ask})$
    - Market maker buys at bid when $V < \text{user\_bid}$: $+q \cdot (\text{user\_bid} - V)$
  - `inventory_penalty_score`: RMS or mean squared/normalized unhedged inventory concentration across rounds, e.g., $\frac{1}{t} \sum_{k=1}^{t} |\text{inv}_k| \cdot \sigma_k$ (risk-weighted average inventory exposure), normalized cleanly for coach evaluation.
  - `mtm_pnl`: `cash_balance + net_inventory * mid_price_t`, where `mid_price_t = (user_bid + user_ask) / 2`.
  - **Settlement (Round 10)**: `final_pnl = cash_balance + net_inventory * V`. Round PnL changes are `[mtm_1 - 0, mtm_2 - mtm_1, ..., final_pnl - mtm_9]`, and `efficiency_sharpe = final_pnl / (np.std(round_pnl_changes) + 1e-6)`.
  - **Residual / Timing & Speculation PnL** (for clean waterfall reconciliation in the UI): `settlement_residual = final_pnl - (realized_spread_capture - adverse_selection_loss)`, ensuring the attribution chart reconciles identically to `final_pnl`.

### 4. Vectorized Monte Carlo Algorithms in `engine/monte_carlo.py`
Every solver accepts `n_trials: int = 50_000` and optional `seed: int | None = None`, uses `np.random.default_rng(seed)`, and computes convergence checkpoints at ~20 log-spaced steps `[100, ..., n_trials]` using `np.cumsum(samples)[steps - 1] / steps`.
- **`gamblers_ruin(p, start, target, n_trials)`**:
  - Analytical ruin probability: $P(\text{ruin}) = 1 - \frac{i}{N}$ if $p = 0.5$, else $\frac{(q/p)^i - (q/p)^N}{1 - (q/p)^N}$ where $q = 1 - p$. Also compute exact expected duration $E[D]$ (for UI metadata/derivation): $i(N-i)$ if $p=0.5$, else $\frac{i}{q-p} - \frac{N}{q-p} \cdot \frac{1-(q/p)^i}{1-(q/p)^N}$.
  - Vectorized simulation: Maintain an active-index array of non-absorbed paths; advance active paths in vectorized batches of 64 steps (tracking first absorption step via `np.argmax` on boundary hits) until all paths absorb (or cap at high step limit for extreme parameters). Avoids Python per-trial loops and finishes 50k trials in <0.15s for default parameters ($p=0.48, i=10, N=20$).
- **`consecutive_coin_flips(k, p, n_trials)`**:
  - Analytical: $E[T] = \frac{p^{-k} - 1}{1 - p}$ (for $p=0.5$: $2^{k+1} - 2$).
  - Vectorized simulation: Exact renewal / active-streak vectorized state machine advancing active trials in chunks of `chunk = max(32, 2 * int(E[T]))` or geometric jump steps until each trial reaches streak $k$; completes 50k trials in ~0.05s for $k \in [2..8]$.
- **`broken_stick_triangle(n_trials)`**:
  - Analytical: $0.25$.
  - Vectorized simulation: Draw `u = rng.random((n_trials, 2))`, sort along axis 1 (`a = np.minimum`, `b = np.maximum`), pieces are `a`, `b - a`, `1 - b`; valid iff `max(piece) < 0.5`. Runs in ~0.005s.
- **`secretary_problem(n_candidates, threshold_r, n_trials)`**:
  - Analytical: $P(r, N) = \frac{1}{N}$ if $r = 0$, else $\frac{r}{N} \sum_{j=r+1}^{N} \frac{1}{j - 1}$. Optimal default $r = \max(1, \text{round}(N / e))$.
  - Vectorized simulation: Draw continuous ranks `x = rng.random((n_trials, N))` (continuous uniform breaks ties a.s. with zero sorting overhead!). `best_in_obs = x[:, :r].max(axis=1, keepdims=True)`, find first index `j >= r` where `x[:, r:] > best_in_obs` via `np.argmax`, check whether the chosen candidate equals `x.argmax(axis=1)`. Runs 50k × 50 in ~0.06s.
- **`penneys_game(seq_a, seq_b, n_trials)`**:
  - Analytical: Conway's algorithm computing autocorrelation/cross-correlation leading numbers $AA, AB, BA, BB$ in base 2: odds for B over A are $\frac{AA - AB}{BB - BA}$, so $P(\text{B wins}) = \frac{AA - AB}{(AA - AB) + (BB - BA)}$ (default `seq_a="HHT"`, `seq_b="THH"` $\implies P(\text{B wins}) = 0.75$).
  - Vectorized simulation: Encode 3-flip rolling window as 3-bit integer `state = ((state << 1) & 0b111) | flip` on active trials until `state == target_a` or `state == target_b`. Runs 50k trials in ~0.03s.
- **`dice_max_reroll(n_rolls, sides, n_trials)`**:
  - Analytical backward DP: $V_1 = \frac{S+1}{2}$, $V_m = \frac{1}{S} \sum_{d=1}^{S} \max(d, V_{m-1})$ for $m = 2 \dots K$.
  - Vectorized simulation: Draw `rolls = rng.integers(1, sides + 1, size=(n_trials, n_rolls))`. Apply optimal stopping thresholds `rolls[:, j] >= V[n_rolls - 1 - j]` across columns using pure vectorized masking. Runs 50k trials in ~0.005s.

### 5. Local Ollama AI Coach & Structured Output in `coach/interviewer.py`
- **Client**: `OpenAI(base_url=base_url, api_key="ollama", timeout=120.0)` with `extra_body={"options": {"num_ctx": 4096, "temperature": 0.15}}`.
- **Structured output strategy**: Use OpenAI's `client.beta.chat.completions.parse(..., response_format=MarketMakerCritique, extra_body=...)` as primary path, and if the local Ollama version/model does not support `beta.chat.completions.parse` cleanly, fall back within the Ollama call to `client.chat.completions.create(..., response_format={"type": "json_schema", ...})` or `{"type": "json_object"}` and validate with `MarketMakerCritique.model_validate_json(...)` (stripping any markdown fences or `<think>...</think>` blocks that Qwen reasoning models may emit before JSON).
- **Zero-crash fallback**: Any connection error, timeout, HTTP error, JSON decode error, or Pydantic validation error catches cleanly and invokes `deterministic_rule_debrief(session_summary)` returning a `(MarketMakerCritique, metadata)` tuple (where `metadata` indicates `source="ollama" | "fallback"`, `model`, and optional `fallback_reason` for clean UI transparency).
- **Deterministic Rule-Based Debrief**: Scores `spread_discipline_score` (1–10) from average normalized spread relative to $\sigma_t$ and spread capture ratio; scores `inventory_control_score` (1–10) from peak/RMS inventory and directional skew effectiveness; formats `adverse_selection_diagnosis` citing exact `final_pnl`, `adverse_selection_loss`, `realized_spread_capture`, and worst round number from `session_summary`; provides a targeted Jane Street / SIG desk rule for `desk_improvement_tip` tailored to the user's dominant weakness (wide spreads, stale quotes post-reveal, or unskewed inventory).

### 6. Streamlit UI State & Layout (`app.py`)
- Store the active `MarketSessionState`, scenario selection, and cached critique in `st.session_state` so Streamlit reruns never re-roll true value $V$ or re-query Ollama unnecessarily.
- Use `st.form("quote_form", clear_on_submit=False)` for fast keyboard-friendly quote submission, pre-populating sensible default bid/ask around initial $E[V]$ on Round 1 and preserving/centering quotes cleanly.
- Render Plotly figures with `st.plotly_chart(..., use_container_width=True)`:
  - Dual-axis trajectory (`make_subplots(specs=[[{"secondary_y": True}]])`): Cumulative MTM/Final PnL line on primary axis, Net Inventory bar on secondary axis.
  - PnL Attribution Breakdown (`go.Waterfall`): Realized Spread Capture (+), Adverse Selection Loss (−), Inventory/Timing Settlement Residual, totaling to Final Settlement PnL.
  - Monte Carlo Lab: side-by-side `st.columns(2)` with `go.Histogram` + `add_vline(x=analytical_value, line_dash="dash")` and `go.Scatter` LLN convergence curve with `xaxis_type="log"` + horizontal dashed line at `analytical_value`.

## Risks / Trade-offs

- **[Qwen3.8 / MLX `<think>` tokens breaking JSON parsing]** → Strip `<think>...</think>` tags and extract the outermost JSON object before `MarketMakerCritique.model_validate_json`, and fall back automatically to `deterministic_rule_debrief` if validation still fails.
- **[Gambler's Ruin absorption runtime for large $N$ with $p \approx 0.5$]** → Constrain UI slider for target $N$ to a practical range (e.g., $N \le 30$, default $N=20, i=10, p=0.48$) and advance active paths in vectorized batches so 50,000 trials always finish well under 0.5s.
- **[Python 3.9 environment compatibility]** → Use `from __future__ import annotations` in all modules, avoid PEP 604 runtime union checks (`isinstance(x, A | B)`), and pin compatible minimum versions in `requirements.txt`.
- **[Order-stats initial SD note]** → The prompt cited `SD = 14.14` for `order_stats_max4`, whereas exact $\text{SD}(\max(U_1..U_4))$ is $100\sqrt{2/75} \approx 16.33$. Using the exact closed-form integral formula ensures mathematical consistency across all conditional reveals and prevents arbitrage/test mismatches.
