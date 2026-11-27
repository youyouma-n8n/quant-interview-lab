from __future__ import annotations

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from coach.interviewer import DETERMINISTIC_FAST_LABEL
from engine.monte_carlo import PROBLEM_CATALOG

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_market_making_arena_end_to_end_ui() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert any("Created by **Josh Zhou @ UChicago**" in c.value for c in at.caption)
    assert any("Built by Josh Zhou @ UChicago" in c.value for c in at.sidebar.caption)

    # Disable LLM toggle inside collapsed AI Coach Settings (Optional) expander for deterministic check
    at.sidebar.checkbox[0].set_value(False).run()
    assert not at.exception

    # Enter a reproducible Club Challenge Seed and click Start New Session
    at.sidebar.text_input[0].set_value("maroon-01")
    reset_btn = [b for b in at.sidebar.button if b.label == "Start New Session"][0]
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["mm_session"].challenge_seed == "MAROON-01"
    assert any("MAROON-01" in info.value for info in at.sidebar.info)

    # Verify invalid crossed quote shows inline error without advancing round
    at.number_input[0].set_value(20.0)
    at.number_input[1].set_value(10.0)
    submit_btn = [b for b in at.button if b.label == "Submit Quote"][0]
    submit_btn.click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert at.session_state["mm_session"].current_round == 1

    # Complete all 10 rounds
    t_settle_start = 0.0
    for expected_round in range(1, 11):
        sess = at.session_state["mm_session"]
        assert sess.current_round == expected_round
        mu, sd = sess.current_belief()
        at.number_input[0].set_value(round(mu - 0.5 * sd, 2))
        at.number_input[1].set_value(round(mu + 0.5 * sd, 2))
        at.number_input[2].set_value(3)
        submit_btn = [b for b in at.button if b.label == "Submit Quote"][0]
        if expected_round == 10:
            t_settle_start = time.perf_counter()
        submit_btn.click().run()
        assert not at.exception

    settle_elapsed = time.perf_counter() - t_settle_start
    assert settle_elapsed < 0.5, f"Deterministic Round 10 settlement took {settle_elapsed:.3f}s"

    sess = at.session_state["mm_session"]
    assert sess.is_complete is True
    assert sess.final_pnl is not None
    assert at.session_state["mm_critique"] is not None
    assert at.session_state["mm_critique"].source == "deterministic_fallback"
    assert at.session_state["mm_critique"].fallback_reason is None
    assert any(
        f"Evaluated by: {DETERMINISTIC_FAST_LABEL}" in c.value for c in at.caption
    )

    # Post-settlement KPI sync: Status: Settled, Total Volume Traded, Final Settled PnL
    metric_labels = [m.label for m in at.metric]
    assert "Status" in metric_labels
    assert "Final Net Inventory" in metric_labels
    assert "Total Volume Traded" in metric_labels
    assert "Final Settled PnL" in metric_labels

    # Form lock: Submit Quote button must be absent; Start New Session / Next Challenge must appear
    assert not [b for b in at.button if b.label == "Submit Quote"]
    next_btns = [
        b for b in at.button if b.label == "Start New Session / Next Challenge"
    ]
    assert len(next_btns) == 1

    # Visible Round-by-Round Trade Tape dataframe must have 10 rows
    assert len(at.dataframe) >= 1
    tape_df = at.dataframe[0].value
    assert len(tape_df) == 10
    assert list(tape_df.columns) == [
        "Round",
        "Bid",
        "Ask",
        "E[V|F_t]",
        "Noise Fills",
        "Informed Fills",
        "Net Inv",
        "MTM PnL",
    ]

    # Clicking Start New Session / Next Challenge unlocks form with a fresh MC-XXXX seed
    next_btns[0].click().run()
    assert not at.exception
    assert at.session_state["mm_session"].is_complete is False
    assert at.session_state["mm_session"].current_round == 1
    assert [b for b in at.button if b.label == "Submit Quote"]


def test_monte_carlo_lab_all_six_problems_ui() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Monte Carlo Probability Lab").run()
    assert not at.exception
    assert any("Created by **Josh Zhou @ UChicago**" in c.value for c in at.caption)
    assert any("Built by Josh Zhou @ UChicago" in c.value for c in at.sidebar.caption)

    for problem_id in PROBLEM_CATALOG:
        at.sidebar.selectbox[0].set_value(problem_id).run()
        assert not at.exception, f"Render failed for {problem_id}: {at.exception}"
        run_btn = [b for b in at.button if b.label == "Run 50,000 Simulations"][0]
        run_btn.click().run()
        assert not at.exception, f"Run failed for {problem_id}: {at.exception}"
        res, _elapsed_ms = at.session_state[f"mc_result_{problem_id}"]
        assert res["problem_id"] == problem_id
        assert res["rel_error_pct"] <= 1.5
