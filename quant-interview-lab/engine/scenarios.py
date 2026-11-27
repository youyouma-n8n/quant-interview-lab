from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def generate_challenge_seed() -> str:
    """Generate a shareable 6-alphanumeric club challenge seed code like MC-8421."""
    digits = "".join(secrets.choice("0123456789") for _ in range(4))
    return f"MC-{digits}"


def normalize_challenge_seed(challenge_seed: Optional[str]) -> str:
    """Strip and upper-case a user seed string, or generate a fresh MC-XXXX seed when blank."""
    if challenge_seed is None or not challenge_seed.strip():
        return generate_challenge_seed()
    return challenge_seed.strip().upper()


def seed_string_to_int(seed: str) -> int:
    """Deterministically hash a normalized seed string into a 32-bit integer RNG seed."""
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest(), 16) % (2**32)


@dataclass(frozen=True)
class RevealEvent:
    """A scheduled mid-game Bayesian/Kalman clue revealed at a specific round."""

    round_num: int
    headline: str
    detail: str
    conditional_mean: float
    conditional_std: float


@dataclass
class MarketScenario:
    """Deterministic probabilistic market-making scenario with progressive reveals."""

    scenario_id: str
    title: str
    description: str
    initial_mean: float
    initial_std: float
    true_value: float
    reveals: List[RevealEvent] = field(default_factory=list)
    hidden_state: Dict[str, Any] = field(default_factory=dict)
    tick_size: float = 0.25

    def get_belief(self, round_num: int) -> Tuple[float, float]:
        """Return exact (E[V | F_t], sigma_t) available when quoting `round_num`."""
        mean = self.initial_mean
        std = self.initial_std
        for event in self.reveals:
            if event.round_num <= round_num:
                mean = event.conditional_mean
                std = event.conditional_std
        return mean, std

    def get_revealed_clues(self, round_num: int) -> List[RevealEvent]:
        """Return all clues visible on or before `round_num`."""
        return [event for event in self.reveals if event.round_num <= round_num]

    def get_new_clue(self, round_num: int) -> Optional[RevealEvent]:
        """Return the clue newly revealed at `round_num`, if any."""
        for event in self.reveals:
            if event.round_num == round_num:
                return event
        return None


SCENARIO_CATALOG: Dict[str, Dict[str, str]] = {
    "dice_sum_3": {
        "title": "Combinatorial Dice Sum (3d6)",
        "short_desc": "V = D1 + D2 + D3 with D1 revealed after R3 and D2 after R6.",
    },
    "order_stats_max4": {
        "title": "Order Statistics: Max of 4 Uniform(0, 100)",
        "short_desc": "V = max(U1, U2, U3, U4) with U1 revealed after R3 and U2 after R6.",
    },
    "correlated_spread": {
        "title": "Correlated Asset Pair Spread (X - Y)",
        "short_desc": "V = X - Y (rho = 0.6) with noisy Gaussian signals at R4 and R7.",
    },
    "cards_red_count": {
        "title": "Hypergeometric Deck Draw (10x Red Cards)",
        "short_desc": "10 cards drawn without replacement; 3 revealed at R3 and 3 more at R6.",
    },
}


def _max_uniform_moments(
    revealed_values: List[float],
    total_draws: int = 4,
    upper_bound: float = 100.0,
) -> Tuple[float, float]:
    """Exact conditional (mean, std) of max(revealed, U_1, ..., U_k) for U_i ~ U(0, upper_bound)."""
    c = max(revealed_values) if revealed_values else 0.0
    k = total_draws - len(revealed_values)
    if k <= 0:
        return float(c), 0.0

    a = c / upper_bound
    e_z = (k + a ** (k + 1)) / (k + 1)
    e_z2 = (k + 2.0 * (a ** (k + 2))) / (k + 2)
    mean = upper_bound * e_z
    variance = max(0.0, (upper_bound ** 2) * (e_z2 - e_z * e_z))
    return float(mean), float(math.sqrt(variance))


def _hypergeom_red_card_moments(
    n_observed: int,
    red_observed: int,
    total_drawn: int = 10,
    deck_size: int = 52,
    total_red: int = 26,
    multiplier: float = 10.0,
) -> Tuple[float, float]:
    """Exact conditional (mean, std) of multiplier * (# red cards in 10-card draw)."""
    remaining_draw = total_drawn - n_observed
    remaining_deck = deck_size - n_observed
    remaining_red = total_red - red_observed

    if remaining_draw <= 0:
        return float(multiplier * red_observed), 0.0

    p_red = remaining_red / remaining_deck
    mean_red = red_observed + remaining_draw * p_red
    var_red = (
        remaining_draw
        * p_red
        * (1.0 - p_red)
        * (remaining_deck - remaining_draw)
        / (remaining_deck - 1)
    )
    return float(multiplier * mean_red), float(multiplier * math.sqrt(max(0.0, var_red)))


def _kalman_update(
    prior_mean: float,
    prior_var: float,
    observation: float,
    obs_var: float,
) -> Tuple[float, float]:
    """Exact conjugate Normal-Normal posterior update returning (post_mean, post_var)."""
    prior_prec = 1.0 / prior_var
    obs_prec = 1.0 / obs_var
    post_prec = prior_prec + obs_prec
    post_mean = (prior_prec * prior_mean + obs_prec * observation) / post_prec
    post_var = 1.0 / post_prec
    return float(post_mean), float(post_var)


def _build_dice_sum_3(rng: np.random.Generator) -> MarketScenario:
    d1, d2, d3 = [int(x) for x in rng.integers(1, 7, size=3)]
    true_value = float(d1 + d2 + d3)
    var_one_die = 35.0 / 12.0

    init_mean = 10.5
    init_std = math.sqrt(3.0 * var_one_die)

    r4_mean = float(d1) + 7.0
    r4_std = math.sqrt(2.0 * var_one_die)

    r7_mean = float(d1 + d2) + 3.5
    r7_std = math.sqrt(var_one_die)

    reveals = [
        RevealEvent(
            round_num=4,
            headline=f"Die 1 Revealed: D1 = {d1}",
            detail=(
                f"After Round 3, the first die is revealed as {d1}. "
                f"Two fair dice remain hidden: E[V | F_4] = {r4_mean:.2f}, SD = {r4_std:.2f}."
            ),
            conditional_mean=r4_mean,
            conditional_std=r4_std,
        ),
        RevealEvent(
            round_num=7,
            headline=f"Die 2 Revealed: D2 = {d2} (D1 + D2 = {d1 + d2})",
            detail=(
                f"After Round 6, the second die is revealed as {d2}. "
                f"One fair die remains hidden: E[V | F_7] = {r7_mean:.2f}, SD = {r7_std:.2f}."
            ),
            conditional_mean=r7_mean,
            conditional_std=r7_std,
        ),
    ]

    return MarketScenario(
        scenario_id="dice_sum_3",
        title=SCENARIO_CATALOG["dice_sum_3"]["title"],
        description=(
            "True value V = D1 + D2 + D3 where each D_i ~ Uniform{1..6}. "
            "Initial E[V] = 10.50, SD = 2.96. D1 is revealed after Round 3; D2 after Round 6."
        ),
        initial_mean=init_mean,
        initial_std=init_std,
        true_value=true_value,
        reveals=reveals,
        hidden_state={"dice": [d1, d2, d3]},
        tick_size=0.1,
    )


def _build_order_stats_max4(rng: np.random.Generator) -> MarketScenario:
    draws = [float(x) for x in rng.uniform(0.0, 100.0, size=4)]
    u1, u2, u3, u4 = draws
    true_value = float(max(draws))

    init_mean, init_std = _max_uniform_moments([], total_draws=4, upper_bound=100.0)
    r4_mean, r4_std = _max_uniform_moments([u1], total_draws=4, upper_bound=100.0)
    r7_mean, r7_std = _max_uniform_moments([u1, u2], total_draws=4, upper_bound=100.0)

    reveals = [
        RevealEvent(
            round_num=4,
            headline=f"Draw 1 Revealed: U1 = {u1:.2f}",
            detail=(
                f"After Round 3, U1 = {u1:.2f} is observed; 3 Uniform(0, 100) draws remain hidden. "
                f"Exact posterior: E[V | F_4] = {r4_mean:.2f}, SD = {r4_std:.2f}."
            ),
            conditional_mean=r4_mean,
            conditional_std=r4_std,
        ),
        RevealEvent(
            round_num=7,
            headline=f"Draw 2 Revealed: U2 = {u2:.2f} (max observed = {max(u1, u2):.2f})",
            detail=(
                f"After Round 6, U2 = {u2:.2f} is observed; 2 Uniform(0, 100) draws remain hidden. "
                f"Exact posterior: E[V | F_7] = {r7_mean:.2f}, SD = {r7_std:.2f}."
            ),
            conditional_mean=r7_mean,
            conditional_std=r7_std,
        ),
    ]

    return MarketScenario(
        scenario_id="order_stats_max4",
        title=SCENARIO_CATALOG["order_stats_max4"]["title"],
        description=(
            "True value V = max(U1, U2, U3, U4) with U_i ~ Uniform(0, 100). "
            f"Initial E[V] = {init_mean:.2f}, exact SD = {init_std:.2f}. "
            "U1 is revealed after Round 3; U2 after Round 6."
        ),
        initial_mean=init_mean,
        initial_std=init_std,
        true_value=true_value,
        reveals=reveals,
        hidden_state={"draws": draws},
        tick_size=0.5,
    )


def _build_correlated_spread(rng: np.random.Generator) -> MarketScenario:
    mu_x, sigma_x = 50.0, 10.0
    mu_y, sigma_y = 30.0, 8.0
    rho = 0.6

    cov = np.array(
        [
            [sigma_x ** 2, rho * sigma_x * sigma_y],
            [rho * sigma_x * sigma_y, sigma_y ** 2],
        ],
        dtype=np.float64,
    )
    x_val, y_val = [float(v) for v in rng.multivariate_normal([mu_x, mu_y], cov)]
    true_value = x_val - y_val

    init_mean = mu_x - mu_y
    init_var = sigma_x ** 2 + sigma_y ** 2 - 2.0 * rho * sigma_x * sigma_y
    init_std = math.sqrt(init_var)

    noise_std = 4.0
    noise_var = noise_std ** 2
    s4 = float(true_value + rng.normal(0.0, noise_std))
    s7 = float(true_value + rng.normal(0.0, noise_std))

    r4_mean, r4_var = _kalman_update(init_mean, init_var, s4, noise_var)
    r4_std = math.sqrt(r4_var)

    r7_mean, r7_var = _kalman_update(r4_mean, r4_var, s7, noise_var)
    r7_std = math.sqrt(r7_var)

    reveals = [
        RevealEvent(
            round_num=4,
            headline=f"Noisy Signal S4 = {s4:.2f} (noise SD = 4.0)",
            detail=(
                f"Round 4 research print: S4 = V + eps_4 = {s4:.2f}. "
                f"Kalman posterior: E[V | F_4] = {r4_mean:.2f}, SD = {r4_std:.2f}."
            ),
            conditional_mean=r4_mean,
            conditional_std=r4_std,
        ),
        RevealEvent(
            round_num=7,
            headline=f"Noisy Signal S7 = {s7:.2f} (noise SD = 4.0)",
            detail=(
                f"Round 7 research print: S7 = V + eps_7 = {s7:.2f}. "
                f"Kalman posterior: E[V | F_7] = {r7_mean:.2f}, SD = {r7_std:.2f}."
            ),
            conditional_mean=r7_mean,
            conditional_std=r7_std,
        ),
    ]

    return MarketScenario(
        scenario_id="correlated_spread",
        title=SCENARIO_CATALOG["correlated_spread"]["title"],
        description=(
            "True value V = X - Y with X ~ N(50, 10^2), Y ~ N(30, 8^2), rho = 0.6. "
            f"Initial E[V] = {init_mean:.2f}, SD = {init_std:.2f}. "
            "Noisy signals S_t = V + N(0, 4^2) arrive at Rounds 4 and 7."
        ),
        initial_mean=init_mean,
        initial_std=init_std,
        true_value=true_value,
        reveals=reveals,
        hidden_state={"X": x_val, "Y": y_val, "signals": {4: s4, 7: s7}},
        tick_size=0.25,
    )


def _build_cards_red_count(rng: np.random.Generator) -> MarketScenario:
    deck = np.array([1] * 26 + [0] * 26, dtype=np.int8)
    drawn = [int(c) for c in rng.choice(deck, size=10, replace=False)]
    total_red = sum(drawn)
    true_value = float(10 * total_red)

    init_mean, init_std = _hypergeom_red_card_moments(0, 0)

    first_3 = drawn[:3]
    red_3 = sum(first_3)
    r3_mean, r3_std = _hypergeom_red_card_moments(3, red_3)

    next_3 = drawn[3:6]
    red_6 = red_3 + sum(next_3)
    r6_mean, r6_std = _hypergeom_red_card_moments(6, red_6)

    fmt_cards = lambda seq: ", ".join("Red" if c == 1 else "Black" for c in seq)

    reveals = [
        RevealEvent(
            round_num=3,
            headline=f"3 Drawn Cards Revealed: [{fmt_cards(first_3)}] ({red_3}/3 Red)",
            detail=(
                f"Round 3 card flip shows {red_3} Red and {3 - red_3} Black among the 10 drawn cards. "
                f"Hypergeometric posterior: E[V | F_3] = {r3_mean:.2f}, SD = {r3_std:.2f}."
            ),
            conditional_mean=r3_mean,
            conditional_std=r3_std,
        ),
        RevealEvent(
            round_num=6,
            headline=f"3 More Cards Revealed: [{fmt_cards(next_3)}] ({red_6}/6 Red total)",
            detail=(
                f"Round 6 card flip adds {sum(next_3)} Red ({red_6} Red out of 6 observed). "
                f"Hypergeometric posterior: E[V | F_6] = {r6_mean:.2f}, SD = {r6_std:.2f}."
            ),
            conditional_mean=r6_mean,
            conditional_std=r6_std,
        ),
    ]

    return MarketScenario(
        scenario_id="cards_red_count",
        title=SCENARIO_CATALOG["cards_red_count"]["title"],
        description=(
            "10 cards are drawn without replacement from a standard 52-card deck; "
            "V = 10 * (# red cards). Initial E[V] = 50.00, SD = 14.35. "
            "3 drawn cards are revealed at Round 3 and 3 more at Round 6."
        ),
        initial_mean=init_mean,
        initial_std=init_std,
        true_value=true_value,
        reveals=reveals,
        hidden_state={"drawn_is_red": drawn, "total_red": total_red},
        tick_size=0.5,
    )


_SCENARIO_BUILDERS = {
    "dice_sum_3": _build_dice_sum_3,
    "order_stats_max4": _build_order_stats_max4,
    "correlated_spread": _build_correlated_spread,
    "cards_red_count": _build_cards_red_count,
}


def create_scenario(
    scenario_id: str,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> MarketScenario:
    """Create a fresh sampled MarketScenario instance for the requested scenario_id."""
    if scenario_id not in _SCENARIO_BUILDERS:
        valid = ", ".join(sorted(_SCENARIO_BUILDERS))
        raise ValueError(f"Unknown scenario_id '{scenario_id}'. Valid options: {valid}")
    active_rng = rng if rng is not None else np.random.default_rng(seed)
    return _SCENARIO_BUILDERS[scenario_id](active_rng)
