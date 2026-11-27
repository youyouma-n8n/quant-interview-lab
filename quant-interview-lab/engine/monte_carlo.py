from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np


PROBLEM_CATALOG: Dict[str, Dict[str, str]] = {
    "gamblers_ruin": {
        "title": "Gambler's Ruin (Asymmetric Random Walk)",
        "short_desc": "Probability of hitting 0 before target N starting at bankroll i with up-step p.",
    },
    "consecutive_coin_flips": {
        "title": "Consecutive Coin Flips (Expected Waiting Time)",
        "short_desc": "Expected number of flips until observing k consecutive Heads.",
    },
    "broken_stick_triangle": {
        "title": "Broken Stick Triangle Probability",
        "short_desc": "Probability that breaking a unit stick at 2 uniform points forms a triangle.",
    },
    "secretary_problem": {
        "title": "Secretary Problem (Optimal Stopping)",
        "short_desc": "Probability of selecting the single best candidate using threshold r ~ N/e.",
    },
    "penneys_game": {
        "title": "Penney's Game (Non-Transitive Showdown)",
        "short_desc": "Win probability of Player B's 3-flip pattern over Player A's 3-flip pattern.",
    },
    "dice_max_reroll": {
        "title": "Dice Max Reroll (Optimal Stopping Value)",
        "short_desc": "Expected payoff of a K-roll die game where you may keep or reroll.",
    },
}


def _build_convergence(samples: np.ndarray) -> tuple[List[int], List[float]]:
    """Compute log-spaced Law of Large Numbers convergence checkpoints."""
    n = int(samples.shape[0])
    if n <= 100:
        steps = sorted(set([1, max(1, n // 2), n]))
    else:
        raw_steps = np.geomspace(100, n, num=24)
        steps = sorted(set(int(round(s)) for s in raw_steps))
        if steps[-1] != n:
            steps.append(n)
    step_arr = np.array(steps, dtype=np.int64)
    cumsum = np.cumsum(samples, dtype=np.float64)
    means = cumsum[step_arr - 1] / step_arr
    return [int(s) for s in steps], [float(m) for m in means]


def _make_distribution_for_histogram(
    samples: np.ndarray,
    is_binary: bool,
    max_raw_points: int = 10_000,
) -> tuple[List[float], str]:
    """Return histogram-friendly distribution samples preserving the empirical mean."""
    n = int(samples.shape[0])
    if is_binary and n >= 200:
        batch_size = 100
        usable = (n // batch_size) * batch_size
        batches = samples[:usable].reshape(-1, batch_size).mean(axis=1)
        return [float(x) for x in batches], "Batch Empirical Probability (100 trials/batch)"
    if n > max_raw_points:
        # Evenly strided deterministic slice so UI plotting stays instantaneous
        idx = np.linspace(0, n - 1, num=max_raw_points, dtype=np.int64)
        return [float(x) for x in samples[idx]], "Simulated Trial Outcome"
    return [float(x) for x in samples], "Simulated Trial Outcome"


def _package_result(
    problem_id: str,
    analytical_value: float,
    samples: np.ndarray,
    latex_derivation: str,
    *,
    is_binary: bool = False,
    distribution_label: Optional[str] = None,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble standardized 10-key MonteCarloResult dictionary."""
    empirical_mean = float(np.mean(samples, dtype=np.float64))
    empirical_std = float(np.std(samples, dtype=np.float64))
    abs_error = abs(empirical_mean - analytical_value)
    rel_error_pct = (
        100.0 * abs_error / abs(analytical_value)
        if abs(analytical_value) > 1e-12
        else 0.0
    )
    conv_steps, conv_means = _build_convergence(samples)
    dist_values, default_label = _make_distribution_for_histogram(
        samples, is_binary=is_binary
    )

    result: Dict[str, Any] = {
        "problem_id": problem_id,
        "analytical_value": float(analytical_value),
        "empirical_mean": empirical_mean,
        "empirical_std": empirical_std,
        "abs_error": float(abs_error),
        "rel_error_pct": float(rel_error_pct),
        "sample_distribution": dist_values,
        "convergence_steps": conv_steps,
        "convergence_means": conv_means,
        "latex_derivation": latex_derivation,
        "distribution_label": distribution_label or default_label,
    }
    if extra_metrics:
        result["extra_metrics"] = extra_metrics
    return result


def solve_gamblers_ruin(
    p: float = 0.48,
    start: int = 10,
    target: int = 20,
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Asymmetric random walk Gambler's Ruin probability & expected duration."""
    if not (0.0 < p < 1.0):
        raise ValueError("Step-up probability p must be strictly between 0 and 1.")
    if not (0 < start < target):
        raise ValueError("Require 0 < start < target.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    q = 1.0 - p
    if abs(p - 0.5) < 1e-12:
        analytical_ruin = 1.0 - (start / target)
        expected_duration = float(start * (target - start))
    else:
        ratio = q / p
        if ratio > 1.0:
            # Numerically stable form dividing numerator & denominator by ratio**target
            inv_r = p / q
            analytical_ruin = (inv_r ** (target - start) - 1.0) / (
                inv_r ** target - 1.0
            )
        else:
            analytical_ruin = (ratio ** start - ratio ** target) / (
                1.0 - ratio ** target
            )
        p_win = 1.0 - analytical_ruin
        expected_duration = (start - target * p_win) / (q - p)

    rng = np.random.default_rng(seed)
    ruined = np.zeros(n_trials, dtype=np.float64)
    durations = np.zeros(n_trials, dtype=np.float64)

    active = np.arange(n_trials, dtype=np.int32)
    pos = np.full(n_trials, start, dtype=np.int16)
    batch_steps = 64
    max_batches = 4_000

    for _ in range(max_batches):
        m = active.shape[0]
        if m == 0:
            break
        steps = np.where(rng.random((m, batch_steps)) < p, 1, -1).astype(np.int8)
        traj = pos[:, None] + np.cumsum(steps, axis=1, dtype=np.int16)
        hit = (traj <= 0) | (traj >= target)
        any_hit = hit.any(axis=1)

        if np.any(any_hit):
            done_mask = any_hit
            done_ids = active[done_mask]
            first_idx = np.argmax(hit[done_mask], axis=1)
            hit_vals = traj[done_mask, first_idx]
            ruined[done_ids] = (hit_vals <= 0).astype(np.float64)
            durations[done_ids] += first_idx + 1

        keep_mask = ~any_hit
        active = active[keep_mask]
        pos = traj[keep_mask, -1]
        durations[active] += batch_steps

    latex = (
        r"P(\text{ruin} \mid X_0 = i) = "
        r"\begin{cases} "
        r"1 - \dfrac{i}{N} & \text{if } p = \tfrac{1}{2} \\[8pt] "
        r"\dfrac{(q/p)^i - (q/p)^N}{1 - (q/p)^N} & \text{if } p \ne \tfrac{1}{2} "
        r"\end{cases}, \quad q = 1 - p"
        + "\n\n"
        + rf"\text{{With }} p = {p:.2f},\; i = {start},\; N = {target}: "
        + rf"P(\text{{ruin}}) = {analytical_ruin:.6f}, \quad E[D] = {expected_duration:.2f}"
    )

    return _package_result(
        problem_id="gamblers_ruin",
        analytical_value=analytical_ruin,
        samples=ruined,
        latex_derivation=latex,
        is_binary=True,
        extra_metrics={
            "expected_duration_analytical": float(expected_duration),
            "expected_duration_empirical": float(np.mean(durations)),
        },
    )


def solve_consecutive_coin_flips(
    k: int = 4,
    p: float = 0.5,
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Expected flips to observe k consecutive Heads using exact renewal vectorization."""
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not (0.0 < p < 1.0):
        raise ValueError("Probability p must be strictly between 0 and 1.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    analytical_mean = (p ** (-k) - 1.0) / (1.0 - p)
    rng = np.random.default_rng(seed)

    # Exact renewal equivalence: each cycle counts flips until the first Tail.
    # If first_tail > k, we observed k consecutive Heads (add k flips and stop).
    # Otherwise we observed (first_tail - 1) Heads then a Tail (add first_tail flips and restart).
    q = 1.0 - p
    total_flips = np.zeros(n_trials, dtype=np.float64)
    active = np.arange(n_trials, dtype=np.int32)

    while active.shape[0] > 0:
        first_tail = rng.geometric(q, size=active.shape[0])
        succeeded = first_tail > k
        if np.any(succeeded):
            total_flips[active[succeeded]] += k
        failed = ~succeeded
        if np.any(failed):
            failed_ids = active[failed]
            total_flips[failed_ids] += first_tail[failed]
            active = failed_ids
        else:
            break

    latex = (
        r"\text{Let } E_k \text{ be the expected flips to obtain } k \text{ consecutive Heads:}"
        "\n\n"
        r"E_k = p(E_{k-1} + 1) + (1 - p)(E_k + 1) \implies E_k = \frac{p^{-k} - 1}{1 - p}"
        "\n\n"
        + (
            rf"\text{{For fair coin }} (p = 0.5,\; k = {k}): \; E[T] = 2^{{{k + 1}}} - 2 = {analytical_mean:.2f}"
            if abs(p - 0.5) < 1e-12
            else rf"\text{{For }} p = {p:.2f},\; k = {k}: \; E[T] = \frac{{{p:.2f}^{{-{k}}} - 1}}{{1 - {p:.2f}}} = {analytical_mean:.4f}"
        )
    )

    return _package_result(
        problem_id="consecutive_coin_flips",
        analytical_value=analytical_mean,
        samples=total_flips,
        latex_derivation=latex,
        is_binary=False,
        distribution_label=f"Flips to {k} Consecutive Heads",
    )


def solve_broken_stick_triangle(
    stick_length: float = 1.0,
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Probability that breaking a stick at 2 independent uniform points forms a triangle."""
    if stick_length <= 0:
        raise ValueError("stick_length must be positive.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    analytical_prob = 0.25
    rng = np.random.default_rng(seed)

    cuts = rng.uniform(0.0, stick_length, size=(n_trials, 2))
    a = np.minimum(cuts[:, 0], cuts[:, 1])
    b = np.maximum(cuts[:, 0], cuts[:, 1])
    half = 0.5 * stick_length
    valid = ((a < half) & ((b - a) < half) & ((stick_length - b) < half)).astype(
        np.float64
    )

    latex = (
        r"\text{Let } U_1, U_2 \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, L) \text{ with } a = \min(U_1, U_2),\; b = \max(U_1, U_2)."
        "\n\n"
        r"\text{Triangle inequality holds} \iff a < \frac{L}{2},\; b - a < \frac{L}{2},\; L - b < \frac{L}{2}."
        "\n\n"
        r"P(\text{valid triangle}) = 2 \cdot \frac{1}{2}\left(\frac{1}{2}\right)\left(\frac{1}{2}\right) = \frac{1}{4} = 0.25"
    )

    return _package_result(
        problem_id="broken_stick_triangle",
        analytical_value=analytical_prob,
        samples=valid,
        latex_derivation=latex,
        is_binary=True,
    )


def solve_secretary_problem(
    n_candidates: int = 50,
    threshold_r: Optional[int] = None,
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Secretary problem optimal stopping probability for N candidates and threshold r."""
    if n_candidates < 3:
        raise ValueError("n_candidates must be at least 3.")
    if threshold_r is None:
        threshold_r = max(1, int(round(n_candidates / math.e)))
    if not (0 <= threshold_r < n_candidates):
        raise ValueError("threshold_r must satisfy 0 <= threshold_r < n_candidates.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    if threshold_r == 0:
        analytical_prob = 1.0 / n_candidates
    else:
        harmonic_tail = sum(1.0 / (j - 1) for j in range(threshold_r + 1, n_candidates + 1))
        analytical_prob = (threshold_r / n_candidates) * harmonic_tail

    rng = np.random.default_rng(seed)
    # Continuous Uniform(0, 1) draws induce an exact uniform random permutation a.s.
    scores = rng.random((n_trials, n_candidates))
    best_overall_idx = np.argmax(scores, axis=1)

    if threshold_r == 0:
        chosen_idx = np.zeros(n_trials, dtype=np.int64)
    else:
        benchmark = scores[:, :threshold_r].max(axis=1, keepdims=True)
        beats = scores[:, threshold_r:] > benchmark
        has_beat = beats.any(axis=1)
        first_beat = np.argmax(beats, axis=1) + threshold_r
        chosen_idx = np.where(has_beat, first_beat, n_candidates - 1)

    success = (chosen_idx == best_overall_idx).astype(np.float64)

    latex = (
        r"\text{Reject the first } r \text{ candidates, then pick the first candidate beating all prior ones:}"
        "\n\n"
        r"P(r, N) = \frac{r}{N} \sum_{j=r+1}^{N} \frac{1}{j - 1} \xrightarrow{N \to \infty,\; r \approx N/e} \frac{1}{e} \approx 36.79\%"
        "\n\n"
        + rf"\text{{Exact finite-}}N \text{{ value for }} N = {n_candidates},\; r = {threshold_r}: \; P(r, N) = {analytical_prob:.6f}"
    )

    return _package_result(
        problem_id="secretary_problem",
        analytical_value=analytical_prob,
        samples=success,
        latex_derivation=latex,
        is_binary=True,
        extra_metrics={
            "optimal_r_approx": max(1, int(round(n_candidates / math.e))),
            "asymptotic_1_over_e": 1.0 / math.e,
        },
    )


def _conway_leading_number(x: str, y: str) -> int:
    """Compute Conway's base-2 overlap leading number (X : Y)."""
    n = len(x)
    total = 0
    for k in range(1, n + 1):
        if x[n - k :] == y[:k]:
            total += 1 << (k - 1)
    return total


def _pattern_to_bits(pattern: str) -> int:
    val = 0
    for ch in pattern:
        val = (val << 1) | (1 if ch == "H" else 0)
    return val


def solve_penneys_game(
    seq_a: str = "HHT",
    seq_b: str = "THH",
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Penney's Game non-transitive 3-flip showdown (returns Player B win probability)."""
    seq_a = seq_a.strip().upper()
    seq_b = seq_b.strip().upper()
    if len(seq_a) != 3 or len(seq_b) != 3:
        raise ValueError("Both patterns must be 3-flip sequences over {'H', 'T'}.")
    if set(seq_a) - {"H", "T"} or set(seq_b) - {"H", "T"}:
        raise ValueError("Patterns may only contain 'H' and 'T'.")
    if seq_a == seq_b:
        raise ValueError("Player A and Player B must choose distinct 3-flip patterns.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    aa = _conway_leading_number(seq_a, seq_a)
    ab = _conway_leading_number(seq_a, seq_b)
    ba = _conway_leading_number(seq_b, seq_a)
    bb = _conway_leading_number(seq_b, seq_b)

    odds_b_num = aa - ab
    odds_a_num = bb - ba
    analytical_b_win = odds_b_num / (odds_b_num + odds_a_num)

    code_a = _pattern_to_bits(seq_a)
    code_b = _pattern_to_bits(seq_b)

    rng = np.random.default_rng(seed)
    init_flips = rng.integers(0, 2, size=(n_trials, 3), dtype=np.int8)
    state = (init_flips[:, 0] << 2) | (init_flips[:, 1] << 1) | init_flips[:, 2]

    b_wins = np.zeros(n_trials, dtype=np.float64)
    hit_b = state == code_b
    hit_a = state == code_a
    b_wins[hit_b] = 1.0

    active = np.flatnonzero(~(hit_a | hit_b))
    active_state = state[active]

    while active.shape[0] > 0:
        flips = rng.integers(0, 2, size=active.shape[0], dtype=np.int8)
        active_state = ((active_state << 1) & 0b111) | flips
        hb = active_state == code_b
        ha = active_state == code_a
        if np.any(hb):
            b_wins[active[hb]] = 1.0
        keep = ~(ha | hb)
        active = active[keep]
        active_state = active_state[keep]

    latex = (
        r"\text{By Conway's Leading-Number Algorithm for } A = \text{"
        + seq_a
        + r"},\; B = \text{"
        + seq_b
        + r"}:"
        "\n\n"
        r"\frac{P(B \text{ wins})}{P(A \text{ wins})} = \frac{(A:A) - (A:B)}{(B:B) - (B:A)}"
        + rf" = \frac{{{aa} - {ab}}}{{{bb} - {ba}}} = \frac{{{odds_b_num}}}{{{odds_a_num}}}"
        "\n\n"
        + rf"P(B \text{{ wins}}) = \frac{{{odds_b_num}}}{{{odds_b_num + odds_a_num}}} = {analytical_b_win:.6f}"
    )

    return _package_result(
        problem_id="penneys_game",
        analytical_value=analytical_b_win,
        samples=b_wins,
        latex_derivation=latex,
        is_binary=True,
        extra_metrics={"seq_a": seq_a, "seq_b": seq_b},
    )


def solve_dice_max_reroll(
    n_rolls: int = 3,
    sides: int = 6,
    n_trials: int = 50_000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Optimal stopping expected payoff for a K-roll die game (keep or reroll)."""
    if n_rolls < 1:
        raise ValueError("n_rolls must be at least 1.")
    if sides < 2:
        raise ValueError("sides must be at least 2.")
    if n_trials < 1:
        raise ValueError("n_trials must be positive.")

    # Backward dynamic programming: V_1 = (S+1)/2, V_m = E[max(D, V_{m-1})]
    faces = np.arange(1, sides + 1, dtype=np.float64)
    dp_values: List[float] = [float(faces.mean())]
    for _ in range(1, n_rolls):
        prev = dp_values[-1]
        dp_values.append(float(np.maximum(faces, prev).mean()))

    analytical_value = dp_values[-1]
    rng = np.random.default_rng(seed)

    rolls = rng.integers(1, sides + 1, size=(n_trials, n_rolls))
    payoff = rolls[:, -1].astype(np.float64)
    for col in range(n_rolls - 2, -1, -1):
        continuation_val = dp_values[n_rolls - 2 - col]
        payoff = np.where(rolls[:, col] >= continuation_val, rolls[:, col], payoff)

    dp_terms = ", ".join(f"V_{i + 1} = {val:.4f}" for i, val in enumerate(dp_values))
    latex = (
        r"\text{Backward induction for } K \text{ rolls of an } S\text{-sided die:}"
        "\n\n"
        r"V_1 = \frac{S + 1}{2}, \qquad V_m = \frac{1}{S} \sum_{d=1}^{S} \max(d, V_{m-1})"
        "\n\n"
        + rf"\text{{For }} S = {sides},\; K = {n_rolls}: \; {dp_terms}"
    )

    return _package_result(
        problem_id="dice_max_reroll",
        analytical_value=analytical_value,
        samples=payoff,
        latex_derivation=latex,
        is_binary=False,
        distribution_label=f"Optimal Payoff ({n_rolls}-Roll {sides}-Sided Die)",
        extra_metrics={"dp_thresholds": dp_values},
    )


SOLVER_DISPATCH = {
    "gamblers_ruin": solve_gamblers_ruin,
    "consecutive_coin_flips": solve_consecutive_coin_flips,
    "broken_stick_triangle": solve_broken_stick_triangle,
    "secretary_problem": solve_secretary_problem,
    "penneys_game": solve_penneys_game,
    "dice_max_reroll": solve_dice_max_reroll,
}


def run_monte_carlo(problem_id: str, **kwargs: Any) -> Dict[str, Any]:
    """Dispatch to one of the 6 vectorized Monte Carlo interview solvers."""
    if problem_id not in SOLVER_DISPATCH:
        valid = ", ".join(sorted(SOLVER_DISPATCH))
        raise ValueError(f"Unknown problem_id '{problem_id}'. Valid options: {valid}")
    return SOLVER_DISPATCH[problem_id](**kwargs)
