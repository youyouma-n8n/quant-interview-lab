from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import pytest

from engine.scenarios import (
    SCENARIO_CATALOG,
    _hypergeom_red_card_moments,
    _kalman_update,
    _max_uniform_moments,
    create_scenario,
    generate_challenge_seed,
    normalize_challenge_seed,
    seed_string_to_int,
)


def test_dice_sum_3_prior_and_reveals() -> None:
    sc = create_scenario("dice_sum_3", seed=42)
    d1, d2, d3 = sc.hidden_state["dice"]
    assert sc.true_value == pytest.approx(d1 + d2 + d3)

    mu1, sd1 = sc.get_belief(1)
    assert mu1 == pytest.approx(10.5)
    assert sd1 == pytest.approx(math.sqrt(3 * 35 / 12), rel=1e-6)
    assert len(sc.get_revealed_clues(3)) == 0

    mu4, sd4 = sc.get_belief(4)
    assert mu4 == pytest.approx(d1 + 7.0)
    assert sd4 == pytest.approx(math.sqrt(2 * 35 / 12), rel=1e-6)
    assert len(sc.get_revealed_clues(4)) == 1

    mu7, sd7 = sc.get_belief(7)
    assert mu7 == pytest.approx(d1 + d2 + 3.5)
    assert sd7 == pytest.approx(math.sqrt(35 / 12), rel=1e-6)
    assert len(sc.get_revealed_clues(7)) == 2


def test_order_stats_max4_exact_conditional_moments() -> None:
    sc = create_scenario("order_stats_max4", seed=123)
    u1, u2, u3, u4 = sc.hidden_state["draws"]
    assert sc.true_value == pytest.approx(max(u1, u2, u3, u4))

    mu1, sd1 = sc.get_belief(1)
    assert mu1 == pytest.approx(80.0, abs=1e-9)
    assert sd1 == pytest.approx(100.0 * math.sqrt(2.0 / 75.0), rel=1e-6)

    # Exact closed-form check after U1 reveal (Round 4) and U2 reveal (Round 7)
    exp_mu4, exp_sd4 = _max_uniform_moments([u1])
    mu4, sd4 = sc.get_belief(4)
    assert mu4 == pytest.approx(exp_mu4, rel=1e-9)
    assert sd4 == pytest.approx(exp_sd4, rel=1e-9)

    exp_mu7, exp_sd7 = _max_uniform_moments([u1, u2])
    mu7, sd7 = sc.get_belief(7)
    assert mu7 == pytest.approx(exp_mu7, rel=1e-9)
    assert sd7 == pytest.approx(exp_sd7, rel=1e-9)
    assert sd7 <= sd4 <= sd1 + 1e-9


def test_correlated_spread_kalman_updates() -> None:
    sc = create_scenario("correlated_spread", seed=7)
    mu1, sd1 = sc.get_belief(1)
    assert mu1 == pytest.approx(20.0)
    assert sd1 == pytest.approx(math.sqrt(68.0), rel=1e-6)

    s4 = sc.hidden_state["signals"][4]
    s7 = sc.hidden_state["signals"][7]
    exp_m4, exp_v4 = _kalman_update(20.0, 68.0, s4, 16.0)
    exp_m7, exp_v7 = _kalman_update(exp_m4, exp_v4, s7, 16.0)

    mu4, sd4 = sc.get_belief(4)
    assert mu4 == pytest.approx(exp_m4, rel=1e-9)
    assert sd4 == pytest.approx(math.sqrt(exp_v4), rel=1e-9)

    mu7, sd7 = sc.get_belief(7)
    assert mu7 == pytest.approx(exp_m7, rel=1e-9)
    assert sd7 == pytest.approx(math.sqrt(exp_v7), rel=1e-9)
    assert sd7 < sd4 < sd1


def test_cards_red_count_hypergeometric_updates() -> None:
    sc = create_scenario("cards_red_count", seed=99)
    drawn = sc.hidden_state["drawn_is_red"]
    assert len(drawn) == 10
    assert sc.true_value == pytest.approx(10.0 * sum(drawn))

    mu1, sd1 = sc.get_belief(1)
    assert mu1 == pytest.approx(50.0)
    assert len(sc.get_revealed_clues(2)) == 0

    red_3 = sum(drawn[:3])
    exp_m3, exp_s3 = _hypergeom_red_card_moments(3, red_3)
    mu3, sd3 = sc.get_belief(3)
    assert mu3 == pytest.approx(exp_m3, rel=1e-9)
    assert sd3 == pytest.approx(exp_s3, rel=1e-9)

    red_6 = sum(drawn[:6])
    exp_m6, exp_s6 = _hypergeom_red_card_moments(6, red_6)
    mu6, sd6 = sc.get_belief(6)
    assert mu6 == pytest.approx(exp_m6, rel=1e-9)
    assert sd6 == pytest.approx(exp_s6, rel=1e-9)
    assert sd6 < sd3 < sd1


def test_invalid_scenario_id_raises() -> None:
    assert len(SCENARIO_CATALOG) == 4
    with pytest.raises(ValueError):
        create_scenario("nonexistent_scenario")


def test_challenge_seed_helpers_and_rng_injection() -> None:
    assert normalize_challenge_seed(" maroon-01 ") == "MAROON-01"
    generated = generate_challenge_seed()
    assert re.fullmatch(r"MC-\d{4}", generated)
    blank_gen = normalize_challenge_seed("   ")
    assert re.fullmatch(r"MC-\d{4}", blank_gen)

    expected_hash = int(hashlib.sha256(b"MAROON-01").hexdigest(), 16) % (2**32)
    assert seed_string_to_int("MAROON-01") == expected_hash

    rng_a = np.random.default_rng(expected_hash)
    rng_b = np.random.default_rng(expected_hash)
    sc_a = create_scenario("correlated_spread", rng=rng_a)
    sc_b = create_scenario("correlated_spread", rng=rng_b)
    assert sc_a.true_value == sc_b.true_value
    assert sc_a.reveals == sc_b.reveals
