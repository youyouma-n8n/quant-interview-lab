## Purpose

Enforces a minimum liquidity-provision obligation in market-making evaluation so passive wide-spread dodging cannot earn high Spread Discipline or Inventory Control scores from either the deterministic rule-based debrief or the local Ollama AI coach.

## ADDED Requirements

### Requirement: Deterministic activity and volume metrics computation
The market-making engine SHALL compute session activity metrics including `total_volume_traded` (sum of `noise_bought_lots + noise_sold_lots + informed_bought_lots + informed_sold_lots` across all rounds) and `active_rounds_count` (count of rounds with strictly positive traded volume), and include them in the deterministic session summary JSON.

#### Scenario: Session summary reports volume and active rounds
- **WHEN** a 10-round session completes and `compute_session_metrics` / session summary export runs
- **THEN** `total_volume_traded` equals the exact sum of traded lots across all completed rounds
- **AND** `active_rounds_count` equals the exact number of rounds where at least 1 lot traded

### Requirement: Passive quoting penalty and score caps
When `total_volume_traded < 12` or `active_rounds_count < 4`, the session summary SHALL set `passive_quoting_penalty = True`, `max_allowed_spread_score = 4`, and `max_allowed_inventory_score = 5`; otherwise `passive_quoting_penalty = False` with score ceilings of `10`.

#### Scenario: Low-volume passive session triggers score caps
- **WHEN** a completed 10-round session has `total_volume_traded < 12` (or fewer than 4 active rounds)
- **THEN** `passive_quoting_penalty` is `True`, `max_allowed_spread_score` is `4`, and `max_allowed_inventory_score` is `5`

#### Scenario: Active liquidity-providing session has no passive penalty
- **WHEN** a completed 10-round session has `total_volume_traded >= 12` and `active_rounds_count >= 4`
- **THEN** `passive_quoting_penalty` is `False`, `max_allowed_spread_score` is `10`, and `max_allowed_inventory_score` is `10`

### Requirement: Liquidity-obligation enforcement in both rule-based and Ollama coaches
Both `deterministic_rule_debrief` and the Ollama AI interviewer coach (`qwen3.8:27b-mlx` and selectable fallback models) SHALL enforce the passive quoting caps whenever `passive_quoting_penalty` is `True` and SHALL ground `adverse_selection_diagnosis` in `total_volume_traded` and the specific rounds hit by informed flow (or note wide spreads failing to attract flow).

#### Scenario: Deterministic fallback enforces caps on passive sessions
- **WHEN** `deterministic_rule_debrief` evaluates a session with `total_volume_traded < 12` (even if `net_inventory == 0`)
- **THEN** `spread_discipline_score <= 4` and `inventory_control_score <= 5`
- **AND** `adverse_selection_diagnosis` cites `total_volume_traded` and explains the low liquidity / passive quoting shortfall

#### Scenario: Ollama coach prompt and post-validation enforce caps and multi-round grounding
- **WHEN** `evaluate_session` queries local Ollama for a session with `passive_quoting_penalty == True`
- **THEN** the system prompt explicitly instructs the model to cap `spread_discipline_score <= 4` and `inventory_control_score <= 5` and cite `total_volume_traded` and informed-flow round numbers
- **AND** the returned `MarketMakerCritique` is guaranteed to satisfy `spread_discipline_score <= 4` and `inventory_control_score <= 5`
