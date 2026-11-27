## Context

The Phase 1 implementation in `quant-interview-lab/` currently has:
- `engine/scenarios.py`: `create_scenario(scenario_id, seed=None)` creating an internal `np.random.default_rng(seed)`.
- `engine/market_sim.py`: `MarketSessionState` with `is_settled`, `RoundRecord` storing `fills`, `theoretical_mean`, `net_inventory`, and `to_session_summary()`.
- `coach/interviewer.py`: `MarketMakerCritique`, `deterministic_rule_debrief`, and `evaluate_session` targeting local Ollama (`qwen3.8:27b-mlx`).
- `app.py`: Streamlit UI with a single dual-axis PnL+Inventory chart, collapsible blotter expander, and no seed input or passive-quoting penalty.

See `proposal.md` for motivation and scope. All changes must remain backward-compatible with Python 3.9+ and keep existing unit tests green while adding full coverage for the upgraded capabilities.

## Goals / Non-Goals

**Goals:**
- Make `(scenario_id, challenge_seed)` 100% reproducible across machines via SHA-256 hashing and a single dedicated `np.random.Generator` per session.
- Prevent wide-spread passive dodging from receiving inflated `Spread Discipline` or `Inventory Control` scores in both rule-based and Ollama coaching paths.
- Deliver immediate per-round visual feedback (instant banner, live Quote Corridor + Inventory dual-panel chart, visible Round-by-Round Trade Tape) and crystal-clear post-settlement state lock & KPI sync.

**Non-Goals:**
- Backend leaderboard server or multi-player real-time WebSocket sync (club challenges share the seed string out-of-band).
- Modifying the Monte Carlo Probability Lab (`engine/monte_carlo.py`).

## Decisions

### 1. Deterministic Seed Derivation & Shared Session RNG (`engine/scenarios.py` & `engine/market_sim.py`)
Add pure helper functions in `engine/scenarios.py`:
- `generate_challenge_seed() -> str`: generates a shareable 6-alphanumeric code formatted `MC-XXXX` (using `secrets.choice` over digits `0-9` / uppercase letters, e.g., `MC-8421`).
- `normalize_challenge_seed(challenge_seed: Optional[str]) -> str`: if `challenge_seed` is `None` or whitespace-only, returns `generate_challenge_seed()`; otherwise returns `challenge_seed.strip().upper()`.
- `seed_string_to_int(seed: str) -> int`: returns `int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16) % (2**32)`.
- Extend `create_scenario(scenario_id: str, seed: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> MarketScenario` so `MarketSessionState.new_session(scenario_id, seed=None, challenge_seed=None)` can construct a single dedicated `session_rng = np.random.default_rng(rng_seed)`, pass `rng=session_rng` into `create_scenario(...)` to draw true value $V$ and mid-game clues, and reuse that exact `session_rng` instance for round-by-round counterparty order flow.
- Keep backward compatibility for existing callers passing integer `seed=...`: if `challenge_seed` is provided (non-blank), derive `rng_seed = seed_string_to_int(normalized_seed)`; else if integer `seed` is provided (legacy tests), derive deterministic child/session RNG from `seed` and set `challenge_seed = f"SEED-{seed}"`; else generate `MC-XXXX` and derive `rng_seed = seed_string_to_int(challenge_seed)`.

**Rationale:** Using one dedicated `np.random.default_rng(rng_seed)` seeded via SHA-256 guarantees zero global RNG pollution and identical cross-platform streams for `(scenario_id, challenge_seed)`.

### 2. Granular `RoundRecord` & `compute_session_metrics` (`engine/market_sim.py`)
Extend `RoundRecord` while keeping all existing fields intact:
- Add explicit fields:
  - `noise_bought_lots: int = 0` (user bought at `user_bid` from noise sellers, `side == "trader_sell"`)
  - `noise_sold_lots: int = 0` (user sold at `user_ask` to noise buyers, `side == "trader_buy"`)
  - `informed_bought_lots: int = 0` (user bought at `user_bid` from informed sellers when $V < \text{Bid}$)
  - `informed_sold_lots: int = 0` (user sold at `user_ask` to informed buyers when $V > \text{Ask}$)
  - `round_summary_text: str = ""`
- Add convenience properties on `RoundRecord`:
  - `conditional_mean -> float` (returns `self.theoretical_mean`)
  - `end_inventory -> int` (returns `self.net_inventory`)
  - `round_volume -> int` (sum of the 4 lot fields)
  - `has_toxic_flow -> bool` (`self.informed_bought_lots + self.informed_sold_lots > 0`)
- Add `is_complete` property on `MarketSessionState` returning `self.is_settled`, plus `challenge_seed: str` field.
- Format `round_summary_text` deterministically per round, e.g.:
  - `"Round 4: Noise buyers lifted 2 lots at 21.50; Informed sellers hit 3 lots at 19.50 (Toxic Flow)."`
  - Or `"Round 2: No fills executed on 8.00 / 15.00 (spread too wide or quiet flow)."`
- Implement `compute_session_metrics(session: MarketSessionState) -> Dict[str, Any]` (also invoked inside `to_session_summary()`):
  - `total_volume_traded = sum(r.round_volume for r in session.rounds)`
  - `active_rounds_count = sum(1 for r in session.rounds if r.round_volume > 0)`
  - `informed_rounds = [r.round_num for r in session.rounds if r.has_toxic_flow]`
  - `passive_quoting_penalty = (total_volume_traded < 12) or (active_rounds_count < 4)`
  - `max_allowed_spread_score = 4 if passive_quoting_penalty else 10`
  - `max_allowed_inventory_score = 5 if passive_quoting_penalty else 10`

### 3. Liquidity-Obligation Guardrails in `coach/interviewer.py`
- Update `SYSTEM_PROMPT`:
  - Add explicit **Liquidity Obligation** rule: if `passive_quoting_penalty` is `true` (`total_volume_traded < 12` or `active_rounds_count < 4`), `spread_discipline_score` MUST NOT exceed `4` and `inventory_control_score` MUST NOT exceed `5`, even when terminal inventory is 0.
  - Add **Multi-Round Grounding** rule: `adverse_selection_diagnosis` MUST cite `total_volume_traded` and the exact round numbers from `informed_rounds` where informed flow hit quotes (or explicitly state that wide spreads deterred flow).
- Enforce the cap deterministically in **both** code paths:
  - In `deterministic_rule_debrief(session_summary)`: read `total_volume_traded`, `active_rounds_count`, `passive_quoting_penalty`, `max_allowed_spread_score`, `max_allowed_inventory_score`, and `informed_rounds`. Apply `min(spread_score, max_spread_cap)` and `min(inv_score, max_inv_cap)`, and always cite `total_volume_traded` plus either the specific `informed_rounds` or the wide-spread passive shortfall.
  - In `evaluate_session(...)` after Ollama returns a validated `MarketMakerCritique`: apply a post-validation deterministic clamp if `session_summary.get("passive_quoting_penalty")` is `True` (`spread_discipline_score = min(critique.spread_discipline_score, max_spread_cap)` and `inventory_control_score = min(critique.inventory_control_score, max_inv_cap)`). This guarantees the acceptance criterion holds 100% reliably even across varying local model sizes.

### 4. Upgraded Streamlit UI & Dual-Panel Quote Corridor (`app.py`)
- **Sidebar (`Market-Making Arena`)**:
  - `Challenge Seed (Optional)` `st.text_input` with `placeholder="MAROON-01"`.
  - Clicking `Reset / New Session` (or changing scenario/seed and applying) initializes `MarketSessionState.new_session(scenario_id=..., challenge_seed=seed_input)`.
  - Render an `Active Seed: <session.challenge_seed>` badge (using `st.code` or styled badge/caption) directly in the sidebar.
- **Top 4 KPI Cards**:
  - Active (`not session.is_complete`): `Round (t / 10)` | `Net Inventory` | `Realized Spread Capture` | `Current MTM PnL`.
  - Settled (`session.is_complete`): `Status` (`Settled (10/10)`) | `Final Net Inventory` (`±X lots`) | `Total Volume Traded` (`N lots`) | `Final Settled PnL` (rendered with green delta/highlight if `>= 0` and red if `< 0`).
- **Instant Round Feedback Banner**:
  - Directly above the quote form (whenever `session.rounds` is non-empty and `not session.is_complete`, or also visible right after Round 10), inspect `latest = session.rounds[-1]`:
    - If `latest.has_toxic_flow`: render `st.warning(latest.round_summary_text)`.
    - Else: render `st.info(latest.round_summary_text)`.
- **Form Lock on Settlement**:
  - When `session.is_complete` is `True`, skip rendering `st.form("quote_form")` completely and instead render a prominent `st.button("Start New Session / Next Challenge", type="primary", width="stretch")` that starts a fresh session (clearing the seed or respecting sidebar seed).
- **Dual-Panel Quote Corridor & Inventory Chart**:
  - Place directly above the settlement summary / attribution section using `make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3])`:
    - **Row 1 (Quote Corridor):**
      - `User Ask` upper trace (`line=dict(color="rgba(59, 130, 246, 0.85)", width=1.8)`).
      - `User Bid` lower trace with `fill="tonexty"`, `fillcolor="rgba(59, 130, 246, 0.18)"` forming a shaded bid-ask corridor ribbon across completed rounds.
      - `E[V | F_t]` trace: dashed gold line (`line=dict(color="#eab308", width=2.5, dash="dash")`).
      - When `session.is_complete`: add solid horizontal `True Value V` line (`row=1, col=1`, green `#16a34a` if `final_pnl >= 0` else red `#dc2626`).
    - **Row 2 (Cumulative Net Inventory):**
      - Bar chart with blue (`#2563eb`) for `inv >= 0` and orange (`#f97316`) for `inv < 0`.
  - Keep the `PnL Attribution Breakdown` waterfall chart cleanly integrated alongside or below settlement metrics so no existing diagnostic capability is lost.
- **Visible Round-by-Round Trade Tape (`st.dataframe`)**:
  - Render directly below the Quote Corridor chart (not hidden inside a collapsed expander) with columns: `Round`, `Bid`, `Ask`, `E[V|F_t]`, `Noise Fills`, `Informed Fills`, `Net Inv`, `MTM PnL`, where fill columns clearly summarize lot volume (e.g., `B:2 / S:1` or total lots).

## Risks / Trade-offs

- **[Seed input UX when clicking "Start New Session / Next Challenge" after settlement]** → If the user previously typed a fixed `Challenge Seed` (e.g., `MAROON-01`) in the sidebar and clicks `Start New Session / Next Challenge`, repeating the exact same seed would replay the exact same game unintentionally unless they want a rematch. Mitigation: `Reset / New Session` in the sidebar respects the entered `Challenge Seed` (so users can explicitly replay a seed), while `Start New Session / Next Challenge` clears the seed input (or generates a fresh `MC-XXXX` seed) unless the user types a new seed! Record this clearly in the UI tooltip/caption.
- **[Local LLM occasionally ignoring numeric ceiling instructions]** → Post-validation deterministic clamp in `coach/interviewer.py` guarantees `spread_discipline_score <= 4` and `inventory_control_score <= 5` whenever `passive_quoting_penalty` is `True`, even if an LLM outputs a higher number.
- **[Backward compatibility with existing Phase 1 tests]** → Preserving existing attribute names (`is_settled`, `theoretical_mean`, `net_inventory`) alongside new names/properties (`is_complete`, `conditional_mean`, `end_inventory`) ensures zero regressions in existing tests.
