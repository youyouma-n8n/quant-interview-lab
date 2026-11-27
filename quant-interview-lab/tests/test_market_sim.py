from __future__ import annotations

import math

import pytest

from engine.market_sim import MarketSessionState, compute_session_metrics
from engine.scenarios import SCENARIO_CATALOG


@pytest.mark.parametrize("scenario_id", list(SCENARIO_CATALOG.keys()))
def test_full_10_round_session_and_exact_settlement(scenario_id: str) -> None:
    session = MarketSessionState.new_session(scenario_id=scenario_id, seed=2025)
    assert not session.is_settled

    for r in range(1, 11):
        mu_t, sigma_t = session.current_belief()
        half = max(0.5, 0.5 * sigma_t)
        rec = session.submit_quote(mu_t - half, mu_t + half, max_lot_size=4)
        assert rec.round_num == r
        assert rec.mid_price == pytest.approx(mu_t)
        assert rec.mtm_pnl == pytest.approx(
            rec.cash_balance + rec.net_inventory * rec.mid_price, abs=1e-9
        )

    assert session.is_settled
    assert session.final_pnl is not None
    assert session.efficiency_sharpe is not None
    expected_final = session.cash_balance + session.net_inventory * session.scenario.true_value
    assert session.final_pnl == pytest.approx(expected_final, abs=1e-9)

    summary = session.to_session_summary()
    assert summary["is_settled"] is True
    assert summary["rounds_completed"] == 10
    assert summary["final_pnl"] == pytest.approx(expected_final, abs=1e-3)
    # Waterfall reconciliation invariant
    reconciled = (
        summary["realized_spread_capture"]
        - summary["adverse_selection_loss"]
        + summary["settlement_residual"]
    )
    assert reconciled == pytest.approx(summary["final_pnl"], abs=1e-2)


def test_quote_validation_rejects_invalid_inputs() -> None:
    session = MarketSessionState.new_session("dice_sum_3", seed=1)

    with pytest.raises(ValueError):
        session.submit_quote(11.0, 10.0, 2)  # crossed
    with pytest.raises(ValueError):
        session.submit_quote(10.5, 10.5, 2)  # locked
    with pytest.raises(ValueError):
        session.submit_quote(9.5, 11.5, 0)  # lot < 1
    with pytest.raises(ValueError):
        session.submit_quote(9.5, 11.5, 11)  # lot > 10
    with pytest.raises(ValueError):
        session.submit_quote(float("nan"), 11.5, 2)

    assert session.current_round == 1
    assert len(session.rounds) == 0


def test_post_settlement_submission_rejected() -> None:
    session = MarketSessionState.new_session("dice_sum_3", seed=5)
    for _ in range(10):
        mu, sd = session.current_belief()
        session.submit_quote(mu - 1.0, mu + 1.0, 2)
    with pytest.raises(ValueError):
        session.submit_quote(9.0, 11.0, 2)


def test_informed_trader_exploits_stale_quote_and_wide_spread_deters_noise() -> None:
    # Wide quote far below true value should trigger aggressive informed ask lifts
    session = MarketSessionState.new_session("order_stats_max4", seed=11)
    true_v = session.scenario.true_value
    # Quote well below V so informed traders always lift ask for full max_lot_size
    bad_bid = true_v - 40.0
    bad_ask = true_v - 30.0
    informed_fills = 0
    for _ in range(10):
        rec = session.submit_quote(bad_bid, bad_ask, max_lot_size=5)
        for fill in rec.fills:
            if fill.trader_type == "informed":
                informed_fills += 1
                assert fill.side == "trader_buy"
                assert fill.quantity == 5
                assert fill.adverse_selection_loss == pytest.approx(5 * (true_v - bad_ask))
    assert informed_fills > 0
    assert session.adverse_selection_loss > 0.0

    # Extremely wide quote should reduce noise fill count vs tight quote
    tight = MarketSessionState.new_session("correlated_spread", seed=42)
    wide = MarketSessionState.new_session("correlated_spread", seed=42)
    tight_noise = 0
    wide_noise = 0
    for _ in range(10):
        mu, sd = tight.current_belief()
        rt = tight.submit_quote(mu - 0.5 * sd, mu + 0.5 * sd, 3)
        rw = wide.submit_quote(mu - 10.0 * sd, mu + 10.0 * sd, 3)
        tight_noise += sum(1 for f in rt.fills if f.trader_type == "noise")
        wide_noise += sum(1 for f in rw.fills if f.trader_type == "noise")
    assert tight_noise > wide_noise
    assert math.isfinite(tight.inventory_penalty_score)


@pytest.mark.parametrize("scenario_id", list(SCENARIO_CATALOG.keys()))
def test_challenge_seed_reproducibility_end_to_end(scenario_id: str) -> None:
    s1 = MarketSessionState.new_session(scenario_id, challenge_seed=" maroon-01 ")
    s2 = MarketSessionState.new_session(scenario_id, challenge_seed="MAROON-01")
    assert s1.challenge_seed == "MAROON-01"
    assert s2.challenge_seed == "MAROON-01"
    assert s1.scenario.true_value == s2.scenario.true_value
    assert s1.scenario.reveals == s2.scenario.reveals

    for _ in range(10):
        mu1, sd1 = s1.current_belief()
        mu2, sd2 = s2.current_belief()
        assert mu1 == pytest.approx(mu2)
        assert sd1 == pytest.approx(sd2)
        r1 = s1.submit_quote(mu1 - 0.5 * sd1, mu1 + 0.5 * sd1, max_lot_size=4)
        r2 = s2.submit_quote(mu2 - 0.5 * sd2, mu2 + 0.5 * sd2, max_lot_size=4)
        assert r1.fills == r2.fills
        assert r1.round_summary_text == r2.round_summary_text
        assert r1.end_inventory == r2.end_inventory
        assert r1.conditional_mean == pytest.approx(r2.conditional_mean)

    assert s1.is_complete is True
    assert s1.final_pnl == pytest.approx(s2.final_pnl)


def test_round_record_lot_breakdown_and_passive_quoting_metrics() -> None:
    # Ultra-wide passive spreads should yield < 12 lots traded and trigger passive_quoting_penalty
    passive = MarketSessionState.new_session("dice_sum_3", challenge_seed="PASSIVE-TEST")
    for _ in range(10):
        rec = passive.submit_quote(-100.0, 200.0, max_lot_size=1)
        assert rec.round_volume == (
            rec.noise_bought_lots
            + rec.noise_sold_lots
            + rec.informed_bought_lots
            + rec.informed_sold_lots
        )
        assert rec.round_summary_text.startswith(f"Round {rec.round_num}:")

    metrics = compute_session_metrics(passive)
    assert metrics["total_volume_traded"] < 12
    assert metrics["passive_quoting_penalty"] is True
    assert metrics["max_allowed_spread_score"] == 4
    assert metrics["max_allowed_inventory_score"] == 5

    # Active quoting should exceed 12 lots and >= 4 active rounds
    active = MarketSessionState.new_session("dice_sum_3", challenge_seed="MAROON-01")
    for _ in range(10):
        mu, sd = active.current_belief()
        rec = active.submit_quote(mu - 0.4 * sd, mu + 0.4 * sd, max_lot_size=5)
        if rec.has_toxic_flow:
            assert "Toxic Flow" in rec.round_summary_text

    active_metrics = compute_session_metrics(active)
    assert active_metrics["total_volume_traded"] >= 12
    assert active_metrics["active_rounds_count"] >= 4
    assert active_metrics["passive_quoting_penalty"] is False
    assert active_metrics["max_allowed_spread_score"] == 10
    assert active_metrics["max_allowed_inventory_score"] == 10
