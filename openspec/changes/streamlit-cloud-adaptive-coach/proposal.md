## Why

To share the Quant Market-Making & Probability Simulation Trainer with university club members via a public Streamlit Community Cloud URL with zero local setup, the app must auto-route smoothly across cloud secrets (`LLM_API_KEY`), sidebar BYOK keys, local Ollama (`qwen3.8:27b-mlx`), and a fast zero-error deterministic debrief when no LLM is configured. Pairing adaptive backend routing with a decluttered sidebar, lightweight root `requirements.txt`, and institutional dark-mode `.streamlit/config.toml` makes the repository cloud-deployable out of the box without sacrificing local Ollama workflows.

## What Changes

- **Adaptive Coach Backend Resolution (`quant-interview-lab/coach/interviewer.py`):** Implement `resolve_coach_backend` following strict 4-tier priority: (1) Sidebar BYOK override (`api_key` or custom `base_url`), (2) Streamlit Cloud Secrets (`LLM_API_KEY`, `LLM_BASE_URL` default `https://api.groq.com/openai/v1`, `LLM_MODEL` default `llama-3.3-70b-versatile`), (3) fast `0.3s` HTTP probe to `http://localhost:11434/api/tags` enabling local Ollama (`qwen3.8:27b-mlx`), and (4) zero-LLM deterministic fast mode with zero network calls and zero error banners.
- **Enhanced Deterministic Interviewer Debrief (`quant-interview-lab/coach/interviewer.py`):** Ensure `deterministic_rule_debrief` reliably diagnoses dominant failure modes (*Passive Quoting / Wide Spreads*, *Unhedged Directional Inventory*, and *Slow Bayesian Updating After Mid-Game Clues*), enforces the `< 12` lot passive cap, and cites exact `total_volume_traded`, `realized_spread_capture`, `adverse_selection_loss`, and worst toxic-flow round.
- **Clean Sidebar UX & Coach Mode Badge (`quant-interview-lab/app.py`):** Keep top-level sidebar controls focused on `Mode`, `Scenario / Problem`, `Challenge Seed`, and `Start New Session`; place `Enable AI Coach (LLM)`, `Provider Preset` (`Auto-Detect`, `Cloud API (Groq / OpenAI)`, `Local Ollama`), `Base URL`, `Model`, and `API Key` (`type="password"`) inside a collapsed `AI Coach Settings (Optional)` expander; display a subtle `Evaluated by: ...` caption directly beneath `Interviewer Rubric & Critique`.
- **Streamlit Community Cloud Deployment Artifacts (`requirements.txt`, `.streamlit/config.toml`):** Replace root `requirements.txt` with pinned lightweight dependencies (`streamlit>=1.38.0`, `numpy>=1.26.0`, `pandas>=2.2.0`, `plotly>=5.24.0`, `pydantic>=2.8.0`, `openai>=1.45.0`) and add `.streamlit/config.toml` configuring the institutional dark theme and `headless = true`.

## Capabilities

### New Capabilities
- `adaptive-coach-routing`: Automatic 4-tier LLM backend resolution (`BYOK -> Streamlit Cloud Secrets -> 0.3s Local Ollama probe -> Deterministic Quant Engine`) with provider-safe request payloads and failure-mode-specific deterministic debriefs.
- `cloud-ready-sidebar-ux`: Decluttered top-level sidebar controls, collapsed `AI Coach Settings (Optional)` expander supporting provider presets and BYOK credentials, and a clean `Evaluated by:` Coach Mode Badge caption without error noise in deterministic cloud mode.
- `streamlit-cloud-deployment-config`: Repository-root lightweight `requirements.txt` and dark-mode `.streamlit/config.toml` ready for zero-config Streamlit Community Cloud deployment.

### Modified Capabilities
<!-- No archived base specs exist in openspec/specs/ yet. -->

## Impact

- **Modified Code**: `quant-interview-lab/coach/interviewer.py`, `quant-interview-lab/app.py`, `requirements.txt`, `quant-interview-lab/requirements.txt` (kept in sync), and new `.streamlit/config.toml`.
- **Tests**: Extend `quant-interview-lab/tests/test_interviewer.py` and `quant-interview-lab/tests/test_app_ui.py` to cover all 4 `resolve_coach_backend` priority tiers, Groq/OpenAI request compatibility (no Ollama-only `extra_body` on cloud endpoints), fast `<0.5s` offline/cloud deterministic execution, and the updated sidebar & Coach Mode Badge.
- **Dependencies**: Removes unused `scipy` from `requirements.txt`, reducing Streamlit Community Cloud install footprint and startup latency.
