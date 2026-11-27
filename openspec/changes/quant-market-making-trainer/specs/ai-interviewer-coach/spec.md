## Purpose

Provides an optional local Ollama AI interviewer coach that evaluates completed market-making sessions with Pydantic-validated structured feedback strictly grounded in deterministic session telemetry, while degrading gracefully to a deterministic rule-based debrief when disabled or offline.

## ADDED Requirements

### Requirement: Local Ollama OpenAI-compatible client configuration
The coach module SHALL connect to the local Ollama OpenAI-compatible endpoint (`http://localhost:11434/v1` by default, configurable via base URL) with `api_key="ollama"` and a 120-second timeout, defaulting to model `qwen3.8:27b-mlx` and supporting `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, and `gpt-oss:20b` as selectable fallbacks, passing `options: {"num_ctx": 4096, "temperature": 0.15}`.

#### Scenario: Default model and option parameters
- **WHEN** a coaching evaluation is requested with local AI coach enabled and default settings
- **THEN** the client targets `http://localhost:11434/v1` with model `qwen3.8:27b-mlx`
- **AND** the request specifies `num_ctx: 4096` and `temperature: 0.15`

#### Scenario: Selectable fallback model override
- **WHEN** the user selects `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, or `gpt-oss:20b` (or overrides the base URL)
- **THEN** the client sends the request to the configured base URL using the selected model identifier

### Requirement: Pydantic-validated structured critique schema
The coach module SHALL return a validated `MarketMakerCritique` object containing `spread_discipline_score` (int, 1 to 10), `inventory_control_score` (int, 1 to 10), `adverse_selection_diagnosis` (str, max 450 chars), and `desk_improvement_tip` (str, max 350 chars).

#### Scenario: Structured output validation succeeds
- **WHEN** Ollama returns a valid JSON critique matching the schema
- **THEN** the response is parsed into a `MarketMakerCritique` instance satisfying all integer bounds and character length limits

#### Scenario: Malformed LLM response triggers safe fallback
- **WHEN** Ollama returns non-JSON output or JSON violating `MarketMakerCritique` validation constraints
- **THEN** the coach does not crash and automatically falls back to `deterministic_rule_debrief(session_summary)`

### Requirement: Strict grounding in deterministic session JSON
The coach prompt SHALL supply the deterministic session summary JSON as the sole source of quantitative facts and SHALL explicitly instruct the model not to fabricate any PnL, round number, inventory, or price absent from that JSON.

#### Scenario: Prompt grounding contract
- **WHEN** constructing the LLM prompt for a completed session
- **THEN** the system prompt forbids inventing numbers, rounds, or prices not present in the serialized session summary JSON
- **AND** the user payload includes the exact deterministic session summary JSON

### Requirement: Zero-crash deterministic rule-based debrief fallback
The coach module SHALL expose a `deterministic_rule_debrief(session_summary)` function that returns a valid `MarketMakerCritique` computed purely from deterministic session metrics whenever the local AI coach toggle is disabled or Ollama is unreachable, times out, or errors.

#### Scenario: AI coach disabled for Phase-2 cloud compatibility
- **WHEN** `Enable Local AI Coach (Ollama)` is unchecked
- **THEN** no network request is made to Ollama and `deterministic_rule_debrief(session_summary)` immediately returns a valid `MarketMakerCritique` citing exact metrics from the session summary

#### Scenario: Ollama service offline or timed out
- **WHEN** `Enable Local AI Coach (Ollama)` is checked but Ollama raises a connection, HTTP, or timeout error
- **THEN** the coach catches the exception, signals fallback mode, and returns a valid `MarketMakerCritique` from `deterministic_rule_debrief(session_summary)` without crashing the application
