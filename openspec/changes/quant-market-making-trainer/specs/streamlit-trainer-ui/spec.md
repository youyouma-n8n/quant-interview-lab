## Purpose

Provides an interactive two-mode Streamlit web application presenting the Market-Making Arena and the Monte Carlo Probability Lab with Plotly diagnostics, rapid quote entry, and a decoupled local AI Coach configuration sidebar.

## ADDED Requirements

### Requirement: Sidebar navigation, session management, and AI coach controls
The Streamlit sidebar SHALL provide a mode radio selector (`Market-Making Arena` | `Monte Carlo Probability Lab`), a scenario or problem selector matching the active mode, a `Reset / New Session` button, and a collapsible `Local AI Coach (Ollama)` expander containing an `Enable Local AI Coach (Ollama)` checkbox (default `True`), a Base URL input (default `http://localhost:11434/v1`), and a Model dropdown (`qwen3.8:27b-mlx` default, plus `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, and `gpt-oss:20b`).

#### Scenario: Resetting or switching scenarios starts a fresh session
- **WHEN** the user clicks `Reset / New Session` or selects a different market-making scenario
- **THEN** the active session resets to Round 1 with a freshly sampled scenario, zero inventory, zero PnL, and cleared critique state

#### Scenario: Toggling Local AI Coach decouples Ollama cleanly
- **WHEN** the user unchecks `Enable Local AI Coach (Ollama)`
- **THEN** completed Market-Making Arena sessions evaluate via the deterministic rule-based debrief with zero Ollama network calls

### Requirement: Market-Making Arena interactive workflow and diagnostics
The `Market-Making Arena` mode SHALL display four top KPI cards (`Round (X / 10)`, `Net Inventory`, `Realized Spread Capture`, `Current MTM / Final PnL`), an Information Feed banner showing initial distribution statistics and newly revealed Bayesian clues, a compact quote submission form (`Bid`, `Ask`, `Max Lot Size`, `Submit Quote`), two interactive Plotly charts (`Cumulative PnL & Inventory Trajectory` dual-axis line + bar chart and `PnL Attribution Breakdown` waterfall/bar chart), and an end-of-game Interviewer Rubric & Critique Card after Round 10.

#### Scenario: Submitting valid quotes advances through 10 rounds
- **WHEN** the user submits a valid `Bid < Ask` and `Max Lot Size` in `1..10`
- **THEN** the round executes, KPI cards and Plotly charts update immediately, round fill details are visible, and any newly triggered Bayesian clue appears in the Information Feed banner

#### Scenario: Submitting an invalid quote shows feedback without losing state
- **WHEN** the user submits `Bid >= Ask`
- **THEN** the UI displays an inline error message and preserves the current round and session history

#### Scenario: End-of-game settlement and Interviewer Critique Card
- **WHEN** Round 10 finishes
- **THEN** the UI reveals the true value $V$, displays `Final PnL` settled at $V$ and `Efficiency Sharpe`, and renders the Interviewer Rubric & Critique Card showing `Spread Discipline (X/10)`, `Inventory Control (X/10)`, `Adverse Selection Diagnosis`, `Desk Improvement Tip`, and whether the critique came from Ollama or the deterministic fallback

### Requirement: Monte Carlo Probability Lab interactive workflow and visualizations
The `Monte Carlo Probability Lab` mode SHALL display interactive parameter sliders for the selected problem, a `Run 50,000 Simulations` button, three KPI cards (`Analytical Exact Value`, `Monte Carlo Empirical Mean`, `Relative Error (%)`), side-by-side Plotly charts (Simulated Outcome Distribution Histogram with vertical dashed line at the Analytical Exact Value, and Law of Large Numbers Convergence Curve with log-scale trial count), and an expandable `Analytical Mathematical Derivation` block rendering `latex_derivation`.

#### Scenario: Running a 50,000-trial simulation renders KPIs, charts, and derivation
- **WHEN** the user adjusts problem parameters and clicks `Run 50,000 Simulations`
- **THEN** the UI displays the exact analytical value, empirical mean, and relative error percentage in the 3 KPI cards
- **AND** renders the distribution histogram with a vertical dashed reference line at `analytical_value` beside the log-scale convergence curve
- **AND** provides an expandable section rendering the problem's closed-form LaTeX derivation

### Requirement: Offline-first local execution
The application SHALL operate end-to-end without requiring any external financial APIs, API keys, or internet connectivity during local execution.

#### Scenario: Running fully offline
- **WHEN** the application is launched locally with no internet connection and Ollama either running locally or turned off
- **THEN** both `Market-Making Arena` and `Monte Carlo Probability Lab` run to completion without network errors
