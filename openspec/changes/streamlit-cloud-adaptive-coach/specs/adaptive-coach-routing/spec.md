## Purpose

Automatically resolves the best available AI interviewer coach backend across BYOK overrides, Streamlit Cloud Secrets, fast-probed local Ollama, and zero-error deterministic fast mode, while guaranteeing rubric-grounded deterministic debriefs.

## ADDED Requirements

### Requirement: Four-tier automatic coach backend resolution
The coach module SHALL implement `resolve_coach_backend` to determine the active coaching backend in strict priority order:
1. User Override (Sidebar BYOK): if a user supplies a custom `api_key` or custom `base_url` in the sidebar expander (or explicitly selects a cloud/local preset with credentials), route to that override.
2. Streamlit Cloud Secret (`st.secrets`): if `LLM_API_KEY` is configured in Streamlit Secrets, route to `LLM_BASE_URL` (default `https://api.groq.com/openai/v1`) and `LLM_MODEL` (default `llama-3.3-70b-versatile`).
3. Local Ollama Auto-Detection: probe `http://localhost:11434/api/tags` with a fast `0.3s` HTTP timeout; if reachable, automatically route to local Ollama with default model `qwen3.8:27b-mlx`.
4. Zero-LLM Deterministic Fallback: if none of the above are active or AI coaching is disabled, route directly to `deterministic_rule_debrief` with zero LLM network calls and zero error banners.

#### Scenario: Sidebar BYOK override takes highest precedence
- **WHEN** a user provides a custom `api_key` or custom `base_url` even while `st.secrets["LLM_API_KEY"]` or local Ollama is available
- **THEN** `resolve_coach_backend` selects the user's BYOK configuration

#### Scenario: Streamlit Cloud Secrets upgrade coach for all club users
- **WHEN** no BYOK override is provided and `st.secrets` contains `LLM_API_KEY`
- **THEN** `resolve_coach_backend` selects the cloud backend using `LLM_BASE_URL` (defaulting to `https://api.groq.com/openai/v1`) and `LLM_MODEL` (defaulting to `llama-3.3-70b-versatile`)

#### Scenario: Local Ollama auto-detected on Mac within 0.3 seconds
- **WHEN** no BYOK override or cloud secret is configured and `http://localhost:11434/api/tags` responds within `0.3s`
- **THEN** `resolve_coach_backend` selects local Ollama with default model `qwen3.8:27b-mlx`

#### Scenario: Unreachable Ollama or secretless cloud routes to deterministic fast mode
- **WHEN** no BYOK override or cloud secret is configured and the `0.3s` local Ollama probe fails or times out
- **THEN** `resolve_coach_backend` selects deterministic fast mode (`Deterministic Quant Engine (Cloud Fast Mode)`), executing `deterministic_rule_debrief` in under `0.5s` with zero LLM API calls and zero error banners

### Requirement: Provider-safe OpenAI-compatible request construction
When sending requests to cloud OpenAI-compatible endpoints (such as Groq or OpenAI), the coach SHALL omit Ollama-specific `extra_body={"options": ...}` parameters and pass standard `temperature=0.15`, while preserving `extra_body={"options": {"num_ctx": 4096, "temperature": 0.15}}` for local Ollama requests.

#### Scenario: Cloud endpoint request omits Ollama-only options
- **WHEN** `evaluate_session` calls a cloud LLM backend (`byok` or `cloud_secret` pointing to Groq/OpenAI)
- **THEN** the request passes standard `temperature=0.15` and does not send Ollama-specific `extra_body={"options": ...}`

### Requirement: Rich failure-mode-grounded deterministic interviewer debrief
`deterministic_rule_debrief(session_summary)` SHALL return a valid `MarketMakerCritique` computing `spread_discipline_score` (1–10) and `inventory_control_score` (1–10) from `total_volume_traded`, `realized_spread_capture`, `adverse_selection_loss`, and `max_abs_inventory` (enforcing the `< 12` lot passive-quoting cap), producing a concise 2-sentence `adverse_selection_diagnosis` citing exact `total_volume_traded`, `spread_capture`, `adverse_selection_loss`, and worst toxic-flow round, and selecting a tailored `desk_improvement_tip` for the dominant failure mode (*Passive Quoting / Wide Spreads*, *Unhedged Directional Inventory*, or *Slow Bayesian Updating After Mid-Game Clues*).

#### Scenario: Slow Bayesian updating failure mode yields tailored tip
- **WHEN** an active session (`total_volume_traded >= 12`) has low inventory risk but poor posterior tracking (`avg_mid_error_in_sigma` elevated after mid-game clues)
- **THEN** `deterministic_rule_debrief` selects a `desk_improvement_tip` specifically addressing faster Bayesian re-centering after mid-game clue reveals
