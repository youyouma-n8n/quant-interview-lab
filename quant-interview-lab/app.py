from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Ensure local imports work whether launched from repo root or quant-interview-lab/
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from coach.interviewer import (
    AVAILABLE_OLLAMA_MODELS,
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    PROVIDER_PRESETS,
    CoachEvaluation,
    evaluate_session,
)
from engine.market_sim import MarketSessionState
from engine.monte_carlo import PROBLEM_CATALOG, run_monte_carlo
from engine.scenarios import SCENARIO_CATALOG

ALL_3FLIP_PATTERNS: List[str] = [
    "HHH",
    "HHT",
    "HTH",
    "HTT",
    "THH",
    "THT",
    "TTH",
    "TTT",
]


def _init_market_session(
    scenario_id: str,
    challenge_seed: Optional[str] = None,
) -> None:
    """Create a fresh MarketSessionState and clear cached end-of-game critique."""
    session = MarketSessionState.new_session(
        scenario_id=scenario_id,
        challenge_seed=challenge_seed,
    )
    st.session_state["mm_session"] = session
    st.session_state["mm_scenario_id"] = scenario_id
    st.session_state["mm_critique"] = None
    st.session_state["mm_quote_error"] = None
    mu0, sigma0 = session.current_belief()
    half_spread = round(max(session.scenario.tick_size, 0.5 * sigma0), 2)
    st.session_state["quote_bid"] = round(mu0 - half_spread, 2)
    st.session_state["quote_ask"] = round(mu0 + half_spread, 2)
    st.session_state["quote_lot"] = 3


def _build_quote_corridor_chart(session: MarketSessionState) -> go.Figure:
    """Dual-panel Plotly chart: Row 1 Bid/Ask Corridor vs E[V|Ft] & V; Row 2 Net Inventory."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.7, 0.3],
        subplot_titles=(
            "Quote Corridor vs. Conditional Expectation E[V | F_t]",
            "Cumulative Net Inventory (lots)",
        ),
    )

    if not session.rounds:
        fig.update_layout(
            height=480,
            margin=dict(l=20, r=20, t=50, b=20),
            annotations=[
                dict(
                    text="Submit your Round 1 quote to plot your Bid/Ask corridor and inventory trajectory",
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    font=dict(size=13, color="#6c757d"),
                )
            ],
        )
        return fig

    x_rounds = [f"R{r.round_num}" for r in session.rounds]
    asks = [r.user_ask for r in session.rounds]
    bids = [r.user_bid for r in session.rounds]
    fair_vals = [r.conditional_mean for r in session.rounds]
    inv_vals = [r.end_inventory for r in session.rounds]

    # Row 1: Shaded Bid-Ask Corridor Ribbon
    fig.add_trace(
        go.Scatter(
            x=x_rounds,
            y=asks,
            name="User Ask",
            mode="lines+markers",
            line=dict(color="rgba(37, 99, 235, 0.85)", width=1.8),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_rounds,
            y=bids,
            name="User Bid",
            mode="lines+markers",
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.18)",
            line=dict(color="rgba(37, 99, 235, 0.85)", width=1.8),
            marker=dict(size=5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_rounds,
            y=fair_vals,
            name="E[V | F_t]",
            mode="lines+markers",
            line=dict(color="#eab308", width=2.5, dash="dash"),
            marker=dict(size=6, symbol="diamond"),
        ),
        row=1,
        col=1,
    )

    if session.is_complete:
        true_v = session.scenario.true_value
        final_pnl = session.final_pnl if session.final_pnl is not None else 0.0
        v_color = "#16a34a" if final_pnl >= 0 else "#dc2626"
        fig.add_trace(
            go.Scatter(
                x=x_rounds,
                y=[true_v] * len(x_rounds),
                name=f"True Value V ({true_v:.2f})",
                mode="lines",
                line=dict(color=v_color, width=2.8),
            ),
            row=1,
            col=1,
        )

    # Row 2: Cumulative Net Inventory Bars (blue positive, orange negative)
    bar_colors = ["#2563eb" if v >= 0 else "#f97316" for v in inv_vals]
    fig.add_trace(
        go.Bar(
            x=x_rounds,
            y=inv_vals,
            name="Net Inventory",
            marker_color=bar_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#9ca3af", row=2, col=1)

    fig.update_layout(
        height=490,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Lots", row=2, col=1)
    return fig


def _build_attribution_chart(session: MarketSessionState) -> go.Figure:
    """Plotly Waterfall chart decomposing PnL attribution."""
    summary = session.to_session_summary()
    sc = float(summary["realized_spread_capture"])
    asl = -abs(float(summary["adverse_selection_loss"]))
    residual = float(summary["settlement_residual"])
    total_label = "Final Settlement PnL" if session.is_complete else "Current MTM PnL"
    total_val = (
        float(summary["final_pnl"])
        if session.is_complete and summary["final_pnl"] is not None
        else float(summary["mtm_pnl"])
    )

    fig = go.Figure(
        go.Waterfall(
            name="PnL Attribution",
            orientation="v",
            measure=["relative", "relative", "relative", "total"],
            x=[
                "Spread Capture",
                "Adverse Selection",
                "Inventory & Timing",
                total_label,
            ],
            textposition="outside",
            text=[
                f"{sc:+.2f}",
                f"{asl:+.2f}",
                f"{residual:+.2f}",
                f"{total_val:+.2f}",
            ],
            y=[sc, asl, residual, total_val],
            connector={"line": {"color": "rgb(120, 120, 120)"}},
            increasing={"marker": {"color": "#198754"}},
            decreasing={"marker": {"color": "#dc3545"}},
            totals={"marker": {"color": "#0d6efd"}},
        )
    )
    fig.update_layout(
        title="PnL Attribution Breakdown",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
        yaxis_title="PnL",
        showlegend=False,
    )
    return fig


def _format_fill_cell(bought_lots: int, sold_lots: int) -> str:
    total = bought_lots + sold_lots
    if total == 0:
        return "0"
    return f"{total} (B:{bought_lots} / S:{sold_lots})"


def _render_market_making_arena(
    scenario_id: str,
    challenge_seed_input: str,
    enable_ai_coach: bool,
    provider_preset: str,
    coach_base_url: str,
    coach_model: str,
    coach_api_key: str,
) -> None:
    if (
        "mm_session" not in st.session_state
        or st.session_state.get("mm_scenario_id") != scenario_id
    ):
        _init_market_session(
            scenario_id=scenario_id,
            challenge_seed=challenge_seed_input or None,
        )

    session: MarketSessionState = st.session_state["mm_session"]
    mu_t, sigma_t = session.current_belief()
    clues = session.visible_clues()

    st.subheader(f"Market-Making Arena — {session.scenario.title}")
    st.caption(f"Club Challenge Seed: `{session.challenge_seed}`")

    # Top 4 KPI Cards (synced immediately on settlement)
    k1, k2, k3, k4 = st.columns(4)
    if not session.is_complete:
        k1.metric("Round", f"{session.current_round} / {session.total_rounds}")
        k2.metric("Net Inventory", f"{session.net_inventory:+d} lots")
        k3.metric("Realized Spread Capture", f"{session.realized_spread_capture:+.2f}")
        k4.metric("Current MTM PnL", f"{session.mtm_pnl:+.2f}")
    else:
        final_pnl = session.final_pnl if session.final_pnl is not None else 0.0
        k1.metric("Status", f"Settled ({session.total_rounds}/{session.total_rounds})")
        k2.metric("Final Net Inventory", f"{session.net_inventory:+d} lots")
        k3.metric("Total Volume Traded", f"{session.total_volume_traded} lots")
        pnl_delta = (
            f"+{final_pnl:.2f} (Profit)"
            if final_pnl >= 0
            else f"{final_pnl:.2f} (Loss)"
        )
        k4.metric("Final Settled PnL", f"{final_pnl:+.2f}", delta=pnl_delta)

    # Information Feed Banner
    with st.container(border=True):
        st.markdown("**Information Feed & Bayesian Posterior**")
        st.write(session.scenario.description)
        st.caption(
            f"Current Theoretical Fair Value E[V | F_t] = {mu_t:.2f} | "
            f"Conditional SD sigma_t = {sigma_t:.2f} | "
            f"Noise Full-Fill Spread Cutoff (2.5 * sigma_t) = {2.5 * sigma_t:.2f}"
        )
        if clues:
            for clue in clues:
                st.info(f"**Round {clue.round_num} Clue — {clue.headline}**\n\n{clue.detail}")
        else:
            st.caption("No mid-game clues revealed yet. Watch for upcoming Bayesian updates.")

    # Instant Round Feedback Banner (immediately above quote form / settlement controls)
    if session.rounds:
        latest = session.rounds[-1]
        if latest.has_toxic_flow:
            st.warning(latest.round_summary_text)
        else:
            st.info(latest.round_summary_text)

    # Quote Form (active rounds) OR Form Lock + Start New Session button (post-settlement)
    if not session.is_complete:
        error_placeholder = st.empty()
        if st.session_state.get("mm_quote_error"):
            error_placeholder.error(st.session_state["mm_quote_error"])

        with st.form("quote_form", clear_on_submit=False):
            use_spacer_fallback = False
            try:
                c_bid, c_ask, c_lot, c_btn = st.columns(
                    [1.2, 1.2, 1.0, 1.0],
                    vertical_alignment="bottom",
                )
            except TypeError:
                c_bid, c_ask, c_lot, c_btn = st.columns([1.2, 1.2, 1.0, 1.0])
                use_spacer_fallback = True
            step = float(session.scenario.tick_size)
            user_bid = c_bid.number_input(
                "Bid",
                step=step,
                format="%.2f",
                key="quote_bid",
            )
            user_ask = c_ask.number_input(
                "Ask",
                step=step,
                format="%.2f",
                key="quote_ask",
            )
            max_lot = c_lot.number_input(
                "Max Lot Size",
                min_value=1,
                max_value=10,
                step=1,
                key="quote_lot",
            )
            if use_spacer_fallback:
                c_btn.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            submitted = c_btn.form_submit_button("Submit Quote", use_container_width=True)

            if submitted:
                try:
                    session.submit_quote(
                        user_bid=float(user_bid),
                        user_ask=float(user_ask),
                        max_lot_size=int(max_lot),
                    )
                    st.session_state["mm_quote_error"] = None
                    st.rerun()
                except ValueError as err:
                    st.session_state["mm_quote_error"] = str(err)
                    st.rerun()
    else:
        if st.button(
            "Start New Session / Next Challenge",
            type="primary",
            width="stretch",
        ):
            st.session_state["clear_seed_on_next_run"] = True
            _init_market_session(scenario_id=scenario_id, challenge_seed=None)
            st.rerun()

    # Interactive Dual-Panel Quote Corridor & Inventory Chart (rendered above Final Settlement)
    st.plotly_chart(_build_quote_corridor_chart(session), use_container_width=True)

    # Visible Round-by-Round Trade Tape
    if session.rounds:
        st.markdown("**Round-by-Round Trade Tape**")
        tape_rows = [
            {
                "Round": r.round_num,
                "Bid": round(r.user_bid, 2),
                "Ask": round(r.user_ask, 2),
                "E[V|F_t]": round(r.conditional_mean, 2),
                "Noise Fills": _format_fill_cell(r.noise_bought_lots, r.noise_sold_lots),
                "Informed Fills": _format_fill_cell(
                    r.informed_bought_lots, r.informed_sold_lots
                ),
                "Net Inv": r.end_inventory,
                "MTM PnL": round(r.mtm_pnl, 2),
            }
            for r in session.rounds
        ]
        st.dataframe(tape_rows, width="stretch", hide_index=True)

    # Final Settlement & Interviewer Rubric Card
    if session.is_complete:
        st.markdown("### Final Settlement & PnL Attribution")
        final_pnl = session.final_pnl if session.final_pnl is not None else 0.0
        sharpe = session.efficiency_sharpe if session.efficiency_sharpe is not None else 0.0
        settlement_msg = (
            f"**Session Settled (Seed `{session.challenge_seed}`)** — True Value **V = {session.scenario.true_value:.2f}** | "
            f"Final Settled PnL = **{final_pnl:+.2f}** "
            f"(Cash {session.cash_balance:+.2f} + Inventory {session.net_inventory:+d} × {session.scenario.true_value:.2f}) | "
            f"Total Volume = **{session.total_volume_traded} lots** | "
            f"Efficiency Sharpe = **{sharpe:.2f}**"
        )
        if final_pnl >= 0:
            st.success(settlement_msg)
        else:
            st.error(settlement_msg)

        st.plotly_chart(_build_attribution_chart(session), use_container_width=True)

        st.markdown("### Interviewer Rubric & Critique")
        summary = session.to_session_summary()

        if st.session_state.get("mm_critique") is None:
            with st.spinner("Evaluating market-making session..."):
                st.session_state["mm_critique"] = evaluate_session(
                    summary,
                    enable_ai_coach=enable_ai_coach,
                    provider_preset=provider_preset,
                    base_url=coach_base_url or None,
                    model=coach_model or None,
                    api_key=coach_api_key or None,
                )

        evaluation: CoachEvaluation = st.session_state["mm_critique"]
        critique = evaluation.critique
        st.caption(f"Evaluated by: {evaluation.display_label}")

        if summary.get("passive_quoting_penalty"):
            st.warning(
                f"Liquidity Obligation Warning: Only **{summary['total_volume_traded']} lots** traded across "
                f"**{summary['active_rounds_count']}/10 active rounds** (minimum 12 lots & 4 active rounds). "
                f"Scores are capped at Spread ≤ {summary['max_allowed_spread_score']}/10 and "
                f"Inventory ≤ {summary['max_allowed_inventory_score']}/10."
            )

        with st.container(border=True):
            s1, s2 = st.columns(2)
            s1.metric("Spread Discipline", f"{critique.spread_discipline_score} / 10")
            s2.metric("Inventory Control", f"{critique.inventory_control_score} / 10")

            st.markdown(f"**Adverse Selection Diagnosis:** {critique.adverse_selection_diagnosis}")
            st.markdown(f"**Desk Improvement Tip:** {critique.desk_improvement_tip}")

            if evaluation.fallback_reason:
                st.caption(f"Live LLM fallback note: {evaluation.fallback_reason}")

            if st.button("Re-evaluate with Current Coach Settings"):
                st.session_state["mm_critique"] = None
                st.rerun()


def _build_mc_histogram(result: Dict[str, Any]) -> go.Figure:
    """Histogram of simulated outcomes with vertical dashed line at Analytical Exact Value."""
    analytical = result["analytical_value"]
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=result["sample_distribution"],
            nbinsx=35,
            name="Simulated Distribution",
            marker_color="rgba(13, 110, 253, 0.72)",
            marker_line_color="white",
            marker_line_width=0.6,
        )
    )
    fig.add_vline(
        x=analytical,
        line_dash="dash",
        line_color="#dc3545",
        line_width=2.5,
        annotation_text=f"Analytical: {analytical:.4f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Simulated Outcome Distribution",
        xaxis_title=result.get("distribution_label", "Simulated Outcome"),
        yaxis_title="Count",
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
        showlegend=False,
    )
    return fig


def _build_mc_convergence(result: Dict[str, Any]) -> go.Figure:
    """Law of Large Numbers convergence curve vs log-scale trial count."""
    analytical = result["analytical_value"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result["convergence_steps"],
            y=result["convergence_means"],
            mode="lines+markers",
            name="Running Empirical Mean",
            line=dict(color="#0b6e4f", width=2.5),
            marker=dict(size=6),
        )
    )
    fig.add_hline(
        y=analytical,
        line_dash="dash",
        line_color="#dc3545",
        line_width=2,
        annotation_text=f"Exact = {analytical:.4f}",
        annotation_position="bottom right",
    )
    fig.update_layout(
        title="Law of Large Numbers Convergence",
        xaxis_title="Number of Trials (log scale)",
        yaxis_title="Running Mean",
        xaxis_type="log",
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
        hovermode="x unified",
    )
    return fig


def _render_monte_carlo_lab(problem_id: str) -> None:
    meta = PROBLEM_CATALOG[problem_id]
    st.subheader(f"Monte Carlo Probability Lab — {meta['title']}")
    st.caption(meta["short_desc"])

    params: Dict[str, Any] = {}
    with st.container(border=True):
        st.markdown("**Simulation Parameters**")
        if problem_id == "gamblers_ruin":
            c1, c2, c3 = st.columns(3)
            p_val = c1.slider("Up-step probability (p)", 0.25, 0.75, 0.48, 0.01)
            target_n = c2.slider("Target bankroll (N)", 6, 30, 20, 1)
            start_i = c3.slider(
                "Starting bankroll (i)", 1, target_n - 1, min(10, target_n - 1), 1
            )
            params = {"p": float(p_val), "start": int(start_i), "target": int(target_n)}
        elif problem_id == "consecutive_coin_flips":
            c1, c2 = st.columns(2)
            k_val = c1.slider("Target consecutive Heads (k)", 2, 7, 4, 1)
            p_val = c2.slider("Heads probability (p)", 0.30, 0.75, 0.50, 0.05)
            params = {"k": int(k_val), "p": float(p_val)}
        elif problem_id == "broken_stick_triangle":
            stick_len = st.slider("Stick length (L — scale invariant)", 1.0, 10.0, 1.0, 0.5)
            params = {"stick_length": float(stick_len)}
        elif problem_id == "secretary_problem":
            c1, c2 = st.columns(2)
            n_cand = c1.slider("Number of candidates (N)", 10, 100, 50, 5)
            default_r = max(1, int(round(n_cand / math.e)))
            threshold_r = c2.slider(
                "Observe-and-reject threshold (r)", 0, n_cand - 1, default_r, 1
            )
            params = {"n_candidates": int(n_cand), "threshold_r": int(threshold_r)}
        elif problem_id == "penneys_game":
            c1, c2 = st.columns(2)
            seq_a = c1.selectbox(
                "Player A 3-flip pattern", ALL_3FLIP_PATTERNS, index=ALL_3FLIP_PATTERNS.index("HHT")
            )
            b_options = [p for p in ALL_3FLIP_PATTERNS if p != seq_a]
            default_b = "THH" if "THH" in b_options else b_options[0]
            seq_b = c2.selectbox(
                "Player B 3-flip pattern (measured win rate)",
                b_options,
                index=b_options.index(default_b),
            )
            params = {"seq_a": seq_a, "seq_b": seq_b}
        elif problem_id == "dice_max_reroll":
            c1, c2 = st.columns(2)
            n_rolls = c1.slider("Total rolls allowed (K)", 2, 5, 3, 1)
            sides = c2.slider("Die sides (S)", 4, 12, 6, 1)
            params = {"n_rolls": int(n_rolls), "sides": int(sides)}

        run_clicked = st.button("Run 50,000 Simulations", type="primary")

    cache_key = f"mc_result_{problem_id}"
    if run_clicked or cache_key not in st.session_state:
        t0 = time.perf_counter()
        result = run_monte_carlo(problem_id, n_trials=50_000, **params)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st.session_state[cache_key] = (result, elapsed_ms)

    result, elapsed_ms = st.session_state[cache_key]

    # 3 KPI Cards
    m1, m2, m3 = st.columns(3)
    m1.metric("Analytical Exact Value", f"{result['analytical_value']:.6f}")
    m2.metric("Monte Carlo Empirical Mean", f"{result['empirical_mean']:.6f}")
    m3.metric(
        "Relative Error (%)",
        f"{result['rel_error_pct']:.3f}%",
        delta=f"{elapsed_ms:.0f} ms (50k trials)",
        delta_color="off",
    )

    extra = result.get("extra_metrics") or {}
    if problem_id == "gamblers_ruin" and "expected_duration_analytical" in extra:
        st.caption(
            f"Expected Duration — Analytical: {extra['expected_duration_analytical']:.2f} steps | "
            f"Empirical: {extra['expected_duration_empirical']:.2f} steps"
        )
    elif problem_id == "dice_max_reroll" and "dp_thresholds" in extra:
        thresholds = ", ".join(
            f"V_{i + 1} = {val:.4f}" for i, val in enumerate(extra["dp_thresholds"])
        )
        st.caption(f"Optimal Stopping Thresholds (Backward DP): {thresholds}")

    # Side-by-Side Plotly Charts
    p1, p2 = st.columns(2)
    p1.plotly_chart(_build_mc_histogram(result), use_container_width=True)
    p2.plotly_chart(_build_mc_convergence(result), use_container_width=True)

    # Expandable Analytical Mathematical Derivation
    with st.expander("Analytical Mathematical Derivation", expanded=True):
        st.latex(result["latex_derivation"])


def main() -> None:
    st.set_page_config(
        page_title="Quant Interview Lab — Market-Making & Monte Carlo Trainer",
        page_icon="📊",
        layout="wide",
    )
    st.title("Quant Trading & Markets Interview Trainer")
    st.caption("Created by **Josh Zhou @ UChicago**")
    st.caption(
        "Deterministic-first quantitative engine with adaptive AI interviewer coaching (Cloud, BYOK, Local Ollama, or Fast Deterministic Mode)."
    )

    if st.session_state.pop("clear_seed_on_next_run", False):
        st.session_state["challenge_seed_input"] = ""

    # Sidebar Controls
    with st.sidebar:
        st.header("Trainer Controls")
        mode = st.radio(
            "Mode",
            options=["Market-Making Arena", "Monte Carlo Probability Lab"],
            index=0,
        )

        challenge_seed_input = ""
        if mode == "Market-Making Arena":
            scenario_ids = list(SCENARIO_CATALOG.keys())
            selected_scenario = st.selectbox(
                "Market-Making Scenario",
                options=scenario_ids,
                format_func=lambda sid: SCENARIO_CATALOG[sid]["title"],
            )
            challenge_seed_input = st.text_input(
                "Challenge Seed (Optional)",
                placeholder="MAROON-01",
                key="challenge_seed_input",
                help="Share a seed (e.g. MAROON-01) so peers face the exact same hidden value V, clues, and order flow.",
            )
            if st.button("Start New Session", width="stretch"):
                _init_market_session(
                    scenario_id=selected_scenario,
                    challenge_seed=challenge_seed_input or None,
                )
                st.rerun()

            if (
                "mm_session" not in st.session_state
                or st.session_state.get("mm_scenario_id") != selected_scenario
            ):
                _init_market_session(
                    scenario_id=selected_scenario,
                    challenge_seed=challenge_seed_input or None,
                )
            active_seed = st.session_state["mm_session"].challenge_seed
            st.info(f"**Active Seed:** `{active_seed}`")
        else:
            problem_ids = list(PROBLEM_CATALOG.keys())
            selected_problem = st.selectbox(
                "Probability Problem",
                options=problem_ids,
                format_func=lambda pid: PROBLEM_CATALOG[pid]["title"],
            )
            if st.button("Start New Session", width="stretch"):
                st.session_state.pop(f"mc_result_{selected_problem}", None)
                st.rerun()

        st.divider()

    with st.sidebar.expander("AI Coach Settings (Optional)", expanded=False):
        enable_ai_coach = st.checkbox(
            "Enable AI Coach (LLM)",
            value=True,
            help="Auto-detects BYOK key, Streamlit Cloud Secrets, or local Ollama; otherwise uses instant deterministic debrief.",
        )
        provider_preset = st.selectbox(
            "Provider Preset",
            options=PROVIDER_PRESETS,
            index=0,
        )
        if provider_preset == "Local Ollama":
            coach_base_url = st.text_input(
                "Base URL",
                value=DEFAULT_OLLAMA_BASE_URL,
                placeholder=DEFAULT_OLLAMA_BASE_URL,
            )
            coach_model = st.selectbox(
                "Model",
                options=AVAILABLE_OLLAMA_MODELS,
                index=AVAILABLE_OLLAMA_MODELS.index(DEFAULT_OLLAMA_MODEL),
            )
            coach_api_key = st.text_input(
                "API Key",
                value="",
                type="password",
                placeholder="Not required for Local Ollama",
            )
        elif provider_preset == "Cloud API (Groq / OpenAI)":
            coach_base_url = st.text_input(
                "Base URL",
                value=DEFAULT_CLOUD_BASE_URL,
                placeholder=DEFAULT_CLOUD_BASE_URL,
            )
            coach_model = st.text_input(
                "Model",
                value=DEFAULT_CLOUD_MODEL,
                placeholder=DEFAULT_CLOUD_MODEL,
            )
            coach_api_key = st.text_input(
                "API Key",
                value="",
                type="password",
                placeholder="Paste Groq / OpenAI API key",
            )
        else:
            coach_base_url = st.text_input(
                "Base URL",
                value="",
                placeholder="Auto (Secrets or localhost:11434)",
            )
            coach_model = st.text_input(
                "Model",
                value="",
                placeholder="Auto (qwen3.8:27b-mlx or Cloud Secret)",
            )
            coach_api_key = st.text_input(
                "API Key",
                value="",
                type="password",
                placeholder="Optional BYOK API key",
            )

    st.sidebar.divider()
    st.sidebar.caption("Built by Josh Zhou @ UChicago")

    if mode == "Market-Making Arena":
        _render_market_making_arena(
            scenario_id=selected_scenario,
            challenge_seed_input=challenge_seed_input,
            enable_ai_coach=enable_ai_coach,
            provider_preset=provider_preset,
            coach_base_url=coach_base_url,
            coach_model=coach_model,
            coach_api_key=coach_api_key,
        )
    else:
        _render_monte_carlo_lab(problem_id=selected_problem)


if __name__ == "__main__":
    main()
