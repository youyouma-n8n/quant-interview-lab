## Context

The repository is already pushed to GitHub (`youyouma-n8n/quant-interview-lab`) with `quant-interview-lab/app.py` and `quant-interview-lab/coach/interviewer.py`. Currently:
- `coach/interviewer.py` defaults unconditionally to calling `http://localhost:11434/v1` (`timeout=120.0`) when enabled and falls back on exception, which causes a visible fallback note and lacks `st.secrets` / BYOK / fast-probe auto-detection.
- `app.py` has a `Local AI Coach (Ollama)` expander without `Provider Preset` or `API Key` (`type="password"`), uses `Reset / New Session` rather than `Start New Session`, and lacks `.streamlit/config.toml`.
- Root `requirements.txt` delegates to `quant-interview-lab/requirements.txt` which still lists unused `scipy>=1.11.0`.

See `proposal.md` for motivation and scope.

## Goals / Non-Goals

**Goals:**
- Ensure zero-error, `< 0.5s` end-to-end execution on Streamlit Community Cloud with no secrets configured, while seamlessly upgrading to Groq/OpenAI when `LLM_API_KEY` is added to Streamlit Secrets and preserving identical `qwen3.8:27b-mlx` auto-detection locally on Mac when Ollama is running.
- Keep `coach/interviewer.py` pure and unit-testable without requiring a live Streamlit server (pass `secrets` mapping optionally, reading `st.secrets` safely via guarded helper only when omitted).

**Non-Goals:**
- Persisting BYOK API keys to disk, URLs, or logs (keys stay strictly in memory/session widget state).
- Changing any mathematical logic in `engine/scenarios.py`, `engine/market_sim.py`, or `engine/monte_carlo.py`.

## Decisions

### 1. Backend Resolution Architecture (`resolve_coach_backend` in `coach/interviewer.py`)
Define constants and a frozen `CoachBackend` dataclass:
- Constants:
  - `DEFAULT_CLOUD_BASE_URL = "https://api.groq.com/openai/v1"`
  - `DEFAULT_CLOUD_MODEL = "llama-3.3-70b-versatile"`
  - `DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"`
  - `DEFAULT_OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"`
  - `DEFAULT_OLLAMA_MODEL = "qwen3.8:27b-mlx"`
  - `PROVIDER_PRESETS = ["Auto-Detect", "Cloud API (Groq / OpenAI)", "Local Ollama"]`
- `CoachBackend(mode: str, base_url: Optional[str], api_key: Optional[str], model: str, display_label: str, is_ollama: bool)`:
  - `mode` in `{"byok", "cloud_secret", "local_ollama", "deterministic"}`.
- Fast Ollama probe helper `is_local_ollama_available(tags_url: str = DEFAULT_OLLAMA_TAGS_URL, timeout: float = 0.3) -> bool`:
  - Uses stdlib `urllib.request.urlopen(tags_url, timeout=timeout)` returning `True` iff HTTP status is `200`, catching all exceptions (`URLError`, `OSError`, `TimeoutError`) and returning `False` within `<= 0.3s`.
- Safe Streamlit secrets loader `_read_streamlit_secrets() -> Dict[str, str]`:
  - Imports `streamlit` lazily inside `try/except`; safely extracts `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` from `st.secrets` catching any `Exception` (including `StreamlitSecretNotFoundError` or `FileNotFoundError`) and returning `{}`.
- Resolution order inside `resolve_coach_backend(...)`:
  1. If `not enable_ai_coach`: return `CoachBackend(mode="deterministic", ..., display_label="Deterministic Quant Engine (Cloud Fast Mode)")`.
  2. **Tier 1 — User Override (Sidebar BYOK)**:
     - Triggered when `user_api_key` is non-empty OR `user_base_url` is explicitly customized (non-empty and differs from preset default when preset is `"Auto-Detect"`, OR preset is `"Cloud API (Groq / OpenAI)"` with `user_api_key`, OR preset is `"Local Ollama"` with explicit custom URL/model).
     - Wait: handle preset `"Local Ollama"` explicitly: if user selects `"Local Ollama"` and provides no custom API key, route to local Ollama (checking custom `base_url` or default `http://localhost:11434/v1` and selected `model`, or falling back cleanly if unreachable). If user enters a custom `api_key` (any preset) or custom non-localhost `base_url`, route as `"byok"` with `display_label = f"Cloud LLM ({resolved_model})"` (or `f"Custom Endpoint ({resolved_model})"`).
  3. **Tier 2 — Cloud Secret (`st.secrets`)**:
     - If `secrets.get("LLM_API_KEY")` is non-empty (and preset != `"Local Ollama"`): use `base_url = secrets.get("LLM_BASE_URL") or DEFAULT_CLOUD_BASE_URL`, `model = secrets.get("LLM_MODEL") or DEFAULT_CLOUD_MODEL`, `api_key = secrets["LLM_API_KEY"]`, `is_ollama = False`, `display_label = f"Cloud LLM ({model})"`.
  4. **Tier 3 — Local Ollama Auto-Detection**:
     - Call `ollama_probe()` (defaulting to `is_local_ollama_available(timeout=0.3)`). If `True`: route to `base_url = DEFAULT_OLLAMA_BASE_URL`, `api_key = "ollama"`, `model = user_model or DEFAULT_OLLAMA_MODEL`, `is_ollama = True`, `display_label = f"Ollama ({model})"`.
  5. **Tier 4 — Zero-LLM Deterministic Fallback**:
     - Return `CoachBackend(mode="deterministic", base_url=None, api_key=None, model="rule-based", display_label="Deterministic Quant Engine (Cloud Fast Mode)", is_ollama=False)`.

**Backward compatibility:** Preserve existing `evaluate_session(session_summary, *, enable_ai_coach=True, base_url=..., model=..., timeout=120.0, client=None)` signature while adding optional keyword args (`api_key=None`, `provider_preset="Auto-Detect"`, `secrets=None`, `ollama_probe=None`). When an explicit `client` is injected (unit tests) and `enable_ai_coach=True`, execute against `client` directly so all existing unit tests remain 100% green!

### 2. Provider-Safe OpenAI SDK Request Shape
- When `backend.is_ollama` is `True`: pass `extra_body={"options": {"num_ctx": 4096, "temperature": 0.15}}` (identical to Phase 1).
- When `backend.is_ollama` is `False` (Groq / OpenAI / BYOK cloud APIs): pass standard `temperature=0.15` and omit `extra_body`, because Groq/OpenAI reject unknown `options` keys with HTTP 400. Also if `json_schema` is rejected by a cloud provider, catch and retry once with `response_format={"type": "json_object"}` before falling back to deterministic debrief.

### 3. Enhanced Failure-Mode Selection in `deterministic_rule_debrief`
Rank dominant failure modes cleanly:
1. **Passive Quoting / Wide Spreads** (`passive_quoting_penalty == True` or `avg_spread_ratio > 2.4`).
2. **Slow Bayesian Updating After Mid-Game Clues** (`avg_mid_error_in_sigma >= 0.65` or `adverse_loss > max(0.0, spread_capture)` with stale mid tracking): tailor tip explicitly around rapid Bayesian/Kalman re-centering onto $E[V \mid \mathcal{F}_t]$ immediately after clue reveals.
3. **Unhedged Directional Inventory** (`max_abs_inv >= 10` or `abs(net_inv) >= 6`): Avellaneda-Stoikov inventory skewing rule.
4. **Balanced Execution**: tighten execution and scale lot size selectively post-reveal.
Always ensure `adverse_selection_diagnosis` cites `total_volume_traded`, `realized_spread_capture`, `adverse_selection_loss`, and worst toxic-flow round (or empty informed rounds when passive), strictly within `<= 450` chars.

### 4. Clean Sidebar & Coach Badge in `app.py`
- Top-level sidebar (Arena mode): `Mode` radio, `Market-Making Scenario` selectbox, `Challenge Seed (Optional)` text input, `Start New Session` button, and compact `Active Seed` badge.
- Collapsed expander: `with st.sidebar.expander("AI Coach Settings (Optional)", expanded=False):`
  - `Enable AI Coach (LLM)` checkbox (`value=True`)
  - `Provider Preset` selectbox (`Auto-Detect`, `Cloud API (Groq / OpenAI)`, `Local Ollama`)
  - `Base URL` text input (placeholder / preset-aware default; blank in `Auto-Detect` so `resolve_coach_backend` only treats non-blank values as overrides!)
  - `Model` text input or selectbox (preset-aware: in `Local Ollama` show dropdown of `AVAILABLE_OLLAMA_MODELS`, in `Cloud API` / `Auto-Detect` show text input with placeholder `Auto (qwen3.8:27b-mlx or Cloud Secret)` so user can optionally override any cloud or Ollama model!)
  - `API Key` `st.text_input(..., type="password", placeholder="Optional BYOK key")`
- Beneath `### Interviewer Rubric & Critique`:
  - Render `st.caption(f"Evaluated by: {evaluation.display_label}")`.
  - Only show an inline fallback caption if a live LLM call was actually attempted and failed (`evaluation.fallback_reason` is non-empty); when cleanly routed to Tier 4 (`Deterministic Quant Engine (Cloud Fast Mode)`), `fallback_reason` is `None` so zero error/warning banners appear!

### 5. Root Deployment Files (`requirements.txt` & `.streamlit/config.toml`)
- Write exact 6-package `requirements.txt` at repository root AND mirror the same 6 packages in `quant-interview-lab/requirements.txt` so both root and subfolder installs are consistent and fast.
- Write `.streamlit/config.toml` at repository root with the exact dark palette and `headless = true`.

## Risks / Trade-offs

- **[`Auto-Detect` probing `localhost:11434` on every Streamlit rerun]** → Only call `resolve_coach_backend` when evaluating a settled session (and cache the `CoachEvaluation` in `st.session_state["mm_critique"]`), plus `timeout=0.3s` ensures at most a single 300ms probe (typically <5ms connection refused on Linux/Streamlit Cloud!).
- **[`st.secrets` raising `StreamlitSecretNotFoundError` when no `.streamlit/secrets.toml` exists]** → Wrap all `st.secrets` reads in `try/except Exception` returning `{}` so local and cloud secretless runs never crash.
- **[Renaming sidebar button from `Reset / New Session` to `Start New Session`]** → Update `tests/test_app_ui.py` to match `"Start New Session"` and verify all 33+ tests pass cleanly.
