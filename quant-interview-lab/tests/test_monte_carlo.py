from __future__ import annotations

import math
import time

import pytest

from engine.monte_carlo import (
    PROBLEM_CATALOG,
    run_monte_carlo,
    solve_consecutive_coin_flips,
    solve_dice_max_reroll,
    solve_gamblers_ruin,
    solve_penneys_game,
    solve_secretary_problem,
)

REQUIRED_KEYS = {
    "problem_id",
    "analytical_value",
    "empirical_mean",
    "empirical_std",
    "abs_error",
    "rel_error_pct",
    "sample_distribution",
    "convergence_steps",
    "convergence_means",
    "latex_derivation",
}


def test_analytical_closed_form_identities() -> None:
    # Gambler's Ruin fair case p=0.5 -> P(ruin) = 1 - i/N
    gr_fair = solve_gamblers_ruin(p=0.5, start=6, target=20, n_trials=2_000, seed=1)
    assert gr_fair["analytical_value"] == pytest.approx(0.7, abs=1e-9)
    assert gr_fair["extra_metrics"]["expected_duration_analytical"] == pytest.approx(84.0)

    # Consecutive Coin Flips fair coin k=4 -> 2^5 - 2 = 30
    ccf = solve_consecutive_coin_flips(k=4, p=0.5, n_trials=2_000, seed=1)
    assert ccf["analytical_value"] == pytest.approx(30.0, abs=1e-9)

    # Penney's Game: THH beats HHT 75% of the time; THH beats HHH 87.5%
    pg1 = solve_penneys_game("HHT", "THH", n_trials=2_000, seed=1)
    assert pg1["analytical_value"] == pytest.approx(0.75, abs=1e-9)
    pg2 = solve_penneys_game("HHH", "THH", n_trials=2_000, seed=1)
    assert pg2["analytical_value"] == pytest.approx(0.875, abs=1e-9)

    # Dice Max Reroll: 2 rolls -> 4.25; 3 rolls -> 14/3
    d2 = solve_dice_max_reroll(n_rolls=2, sides=6, n_trials=2_000, seed=1)
    assert d2["analytical_value"] == pytest.approx(4.25, abs=1e-9)
    d3 = solve_dice_max_reroll(n_rolls=3, sides=6, n_trials=2_000, seed=1)
    assert d3["analytical_value"] == pytest.approx(14.0 / 3.0, abs=1e-9)

    # Secretary problem approaches 1/e for large N
    sec = solve_secretary_problem(n_candidates=100, n_trials=2_000, seed=1)
    assert abs(sec["analytical_value"] - (1.0 / math.e)) < 0.01


@pytest.mark.parametrize("problem_id", list(PROBLEM_CATALOG.keys()))
def test_50k_benchmark_speed_schema_and_convergence(problem_id: str) -> None:
    t0 = time.perf_counter()
    result = run_monte_carlo(problem_id, n_trials=50_000, seed=2026)
    elapsed = time.perf_counter() - t0

    # Schema contract
    assert REQUIRED_KEYS.issubset(result.keys())
    assert result["problem_id"] == problem_id
    assert len(result["convergence_steps"]) == len(result["convergence_means"])
    assert result["convergence_steps"][-1] == 50_000
    assert all(
        a < b
        for a, b in zip(result["convergence_steps"], result["convergence_steps"][1:])
    )
    assert isinstance(result["latex_derivation"], str) and len(result["latex_derivation"]) > 10
    assert result["abs_error"] == pytest.approx(
        abs(result["empirical_mean"] - result["analytical_value"]), abs=1e-12
    )

    # Acceptance criteria: < 0.5s runtime and <= 1.0% relative error at 50,000 trials
    assert elapsed < 0.5, f"{problem_id} took {elapsed:.3f}s (>= 0.5s limit)"
    assert (
        result["rel_error_pct"] <= 1.0
    ), f"{problem_id} rel_error_pct={result['rel_error_pct']:.3f}% (> 1.0%)"
