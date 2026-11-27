## Purpose

Declutters the Streamlit sidebar for club members while exposing optional LLM provider presets and BYOK credentials inside a collapsed expander and displaying a clean Coach Mode Badge on the rubric card.

## ADDED Requirements

### Requirement: Clean top-level sidebar controls
The sidebar SHALL keep `Mode`, `Scenario / Problem`, `Challenge Seed (Optional)`, and `Start New Session` (plus active seed badge in Market-Making Arena) at the top level, keeping all LLM configuration hidden inside a collapsed expander by default.

#### Scenario: Default sidebar shows core trading controls cleanly
- **WHEN** a user opens the application
- **THEN** the top-level sidebar shows `Mode`, `Scenario / Problem`, `Challenge Seed (Optional)` (in Arena mode), and `Start New Session`
- **AND** LLM endpoint, model, and API key fields are collapsed inside `AI Coach Settings (Optional)`

### Requirement: Collapsible AI Coach Settings expander with presets and BYOK fields
The sidebar SHALL provide `with st.sidebar.expander("AI Coach Settings (Optional)", expanded=False):` containing `Enable AI Coach (LLM)`, `Provider Preset` (`Auto-Detect`, `Cloud API (Groq / OpenAI)`, `Local Ollama`), `Base URL`, `Model`, and `API Key` (`type="password"`).

#### Scenario: User enters BYOK cloud credentials in collapsed expander
- **WHEN** a user expands `AI Coach Settings (Optional)`, selects `Cloud API (Groq / OpenAI)` (or leaves `Auto-Detect`), and enters an `API Key`
- **THEN** the key input masks characters (`type="password"`) and routes post-Round-10 evaluation to the configured endpoint and model

### Requirement: Subtle Coach Mode Badge with zero error banners in cloud fast mode
Directly beneath the `Interviewer Rubric & Critique` heading, the UI SHALL display a subtle caption indicating which engine generated the review (such as `Evaluated by: Deterministic Quant Engine (Cloud Fast Mode)`, `Evaluated by: Ollama (qwen3.8:27b-mlx)`, or `Evaluated by: Cloud LLM (<model>)`), and SHALL NOT display error banners when running in zero-LLM deterministic fast mode.

#### Scenario: Cloud deployment without secrets shows clean fast-mode badge
- **WHEN** Round 10 settles with Ollama offline and no cloud secrets configured
- **THEN** the critique card renders immediately with caption `Evaluated by: Deterministic Quant Engine (Cloud Fast Mode)` and zero error alerts
