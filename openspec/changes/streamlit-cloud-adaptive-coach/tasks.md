## 1. Adaptive Coach Backend & Deterministic Debrief (`coach/interviewer.py`)

- [x] 1.1 Implement `CoachBackend`, `is_local_ollama_available(timeout=0.3)` (probing `http://localhost:11434/api/tags`), safe `_read_streamlit_secrets()`, and `resolve_coach_backend` in `quant-interview-lab/coach/interviewer.py` enforcing the 4-tier priority order (`Sidebar BYOK` -> `st.secrets["LLM_API_KEY"]` defaulting to `https://api.groq.com/openai/v1` & `llama-3.3-70b-versatile` -> `0.3s` local Ollama probe defaulting to `qwen3.8:27b-mlx` -> zero-LLM deterministic fast mode); verify all 4 routing tiers and precedence order in `quant-interview-lab/tests/test_interviewer.py`.
- [x] 1.2 Update `evaluate_session` and `deterministic_rule_debrief` in `quant-interview-lab/coach/interviewer.py` to support adaptive routing, provider-safe request shapes (omitting Ollama-only `extra_body={"options": ...}` for cloud Groq/OpenAI calls while keeping it for local Ollama), clean `display_label` attribution (`Evaluated by: ...`), zero error banners in deterministic fast mode, and tailored failure-mode tips (*Passive Quoting / Wide Spreads*, *Unhedged Directional Inventory*, and *Slow Bayesian Updating After Mid-Game Clues*); verify via unit tests in `quant-interview-lab/tests/test_interviewer.py`.

## 2. Clean Sidebar UX & Coach Mode Badge (`app.py`)

- [x] 2.1 Refactor sidebar controls in `quant-interview-lab/app.py` to keep `Mode`, `Scenario / Problem`, `Challenge Seed (Optional)`, `Start New Session`, and `Active Seed` at the top level while placing `Enable AI Coach (LLM)`, `Provider Preset` (`Auto-Detect`, `Cloud API (Groq / OpenAI)`, `Local Ollama`), `Base URL`, `Model`, and `API Key` (`type="password"`) inside `with st.sidebar.expander("AI Coach Settings (Optional)", expanded=False):`; verify via headless Streamlit `AppTest` in `quant-interview-lab/tests/test_app_ui.py`.
- [x] 2.2 Update the post-settlement `Interviewer Rubric & Critique` section in `quant-interview-lab/app.py` to pass sidebar BYOK/preset overrides into `evaluate_session` and display the subtle `Evaluated by: <engine>` caption badge directly beneath the heading with zero error banners when running in `Deterministic Quant Engine (Cloud Fast Mode)`; verify `< 0.5s` offline/cloud deterministic evaluation and badge rendering in `quant-interview-lab/tests/test_app_ui.py`.

## 3. Streamlit Community Cloud Deployment Artifacts

- [x] 3.1 Update repository-root `requirements.txt` (and sync `quant-interview-lab/requirements.txt`) to exact pinned lightweight dependencies (`streamlit>=1.38.0`, `numpy>=1.26.0`, `pandas>=2.2.0`, `plotly>=5.24.0`, `pydantic>=2.8.0`, `openai>=1.45.0`) and create `.streamlit/config.toml` with the dark theme palette and `[server] headless = true`; verify TOML syntax parses cleanly and all required packages are listed.

## 4. End-to-End Verification

- [x] 4.1 Run the full `pytest` suite across all unit, benchmark, adaptive coach, and Streamlit `AppTest` UI tests and verify 100% pass rate with zero errors when Ollama is unreachable and no secrets exist.
- [x] 4.2 Verify local Mac auto-detection of live Ollama (`qwen3.8:27b-mlx`) via `resolve_coach_backend` and `evaluate_session`, and verify Streamlit starts cleanly using `.streamlit/config.toml`.
