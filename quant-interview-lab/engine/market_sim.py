from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from engine.scenarios import (
    MarketScenario,
    RevealEvent,
    create_scenario,
    generate_challenge_seed,
    normalize_challenge_seed,
    seed_string_to_int,
)

MIN_LIQUIDITY_VOLUME_LOTS = 12
MIN_ACTIVE_ROUNDS = 4
PASSIVE_MAX_SPREAD_SCORE = 4
PASSIVE_MAX_INVENTORY_SCORE = 5


@dataclass(frozen=True)
class OrderFill:
    """Single counterparty fill executed against the market maker's quote."""

    trader_type: str  # "noise" | "informed"
    side: str  # "trader_buy" (lifts ask) | "trader_sell" (hits bid)
    quantity: int
    price: float
    mm_delta_inventory: int
    mm_delta_cash: float
    spread_capture: float
    adverse_selection_loss: float


@dataclass(frozen=True)
class RoundRecord:
    """Complete deterministic telemetry for a single market-making round."""

    round_num: int
    user_bid: float
    user_ask: float
    max_lot_size: int
    mid_price: float
    quoted_spread: float
    theoretical_mean: float
    theoretical_std: float
    fills: List[OrderFill]
    net_inventory: int
    cash_balance: float
    mtm_pnl: float
    round_spread_capture: float
    round_adverse_selection_loss: float
    cumulative_spread_capture: float
    cumulative_adverse_selection_loss: float
    inventory_penalty_score: float
    new_clue_headline: Optional[str] = None
    noise_bought_lots: int = 0
    noise_sold_lots: int = 0
    informed_bought_lots: int = 0
    informed_sold_lots: int = 0
    round_summary_text: str = ""

    @property
    def conditional_mean(self) -> float:
        return self.theoretical_mean

    @property
    def end_inventory(self) -> int:
        return self.net_inventory

    @property
    def round_volume(self) -> int:
        return (
            self.noise_bought_lots
            + self.noise_sold_lots
            + self.informed_bought_lots
            + self.informed_sold_lots
        )

    @property
    def has_toxic_flow(self) -> bool:
        return (self.informed_bought_lots + self.informed_sold_lots) > 0


def _plural_lots(n: int) -> str:
    return "1 lot" if n == 1 else f"{n} lots"


def _format_round_summary(
    round_num: int,
    user_bid: float,
    user_ask: float,
    noise_bought_lots: int,
    noise_sold_lots: int,
    informed_bought_lots: int,
    informed_sold_lots: int,
) -> str:
    """Format a human-readable execution tape sentence for instant round feedback."""
    parts: List[str] = []
    if noise_sold_lots > 0:
        parts.append(
            f"Noise buyers lifted {_plural_lots(noise_sold_lots)} at {user_ask:.2f}"
        )
    if noise_bought_lots > 0:
        parts.append(
            f"Noise sellers hit {_plural_lots(noise_bought_lots)} at {user_bid:.2f}"
        )
    if informed_sold_lots > 0:
        parts.append(
            f"Informed buyers lifted {_plural_lots(informed_sold_lots)} at {user_ask:.2f} (Toxic Flow)"
        )
    if informed_bought_lots > 0:
        parts.append(
            f"Informed sellers hit {_plural_lots(informed_bought_lots)} at {user_bid:.2f} (Toxic Flow)"
        )
    if not parts:
        return (
            f"Round {round_num}: No fills executed on {user_bid:.2f} / {user_ask:.2f} "
            "(spread too wide or quiet order flow)."
        )
    return f"Round {round_num}: " + "; ".join(parts) + "."


@dataclass
class MarketSessionState:
    """Deterministic 10-round market-making session state and order-book simulator."""

    scenario: MarketScenario
    total_rounds: int = 10
    current_round: int = 1
    net_inventory: int = 0
    cash_balance: float = 0.0
    realized_spread_capture: float = 0.0
    adverse_selection_loss: float = 0.0
    inventory_penalty_score: float = 0.0
    mtm_pnl: float = 0.0
    is_settled: bool = False
    final_pnl: Optional[float] = None
    efficiency_sharpe: Optional[float] = None
    rounds: List[RoundRecord] = field(default_factory=list)
    seed: Optional[int] = None
    challenge_seed: str = ""
    _injected_rng: Optional[np.random.Generator] = field(default=None, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)
    _risk_exposure_sum: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self._injected_rng is not None:
            self._rng = self._injected_rng
        else:
            self._rng = np.random.default_rng(self.seed)

    @property
    def is_complete(self) -> bool:
        """Alias indicating whether all rounds have completed and settled."""
        return self.is_settled

    @property
    def total_volume_traded(self) -> int:
        """Total cumulative lot volume executed across all completed rounds."""
        return sum(r.round_volume for r in self.rounds)

    @classmethod
    def new_session(
        cls,
        scenario_id: str,
        seed: Optional[int] = None,
        total_rounds: int = 10,
        challenge_seed: Optional[str] = None,
    ) -> "MarketSessionState":
        """Create a fresh market-making session backed by a single dedicated RNG."""
        if challenge_seed is not None and challenge_seed.strip():
            active_seed = normalize_challenge_seed(challenge_seed)
            rng_seed = seed_string_to_int(active_seed)
        elif seed is not None:
            active_seed = f"SEED-{seed}"
            rng_seed = int(seed)
        else:
            active_seed = generate_challenge_seed()
            rng_seed = seed_string_to_int(active_seed)

        session_rng = np.random.default_rng(rng_seed)
        scenario = create_scenario(scenario_id, rng=session_rng)
        return cls(
            scenario=scenario,
            total_rounds=total_rounds,
            seed=rng_seed,
            challenge_seed=active_seed,
            _injected_rng=session_rng,
        )

    def current_belief(self) -> tuple[float, float]:
        """Return exact (E[V | F_t], sigma_t) for the active round (or final round if settled)."""
        effective_round = min(self.current_round, self.total_rounds)
        return self.scenario.get_belief(effective_round)

    def visible_clues(self) -> List[RevealEvent]:
        """Return all clues revealed up through the current round."""
        effective_round = min(self.current_round, self.total_rounds)
        return self.scenario.get_revealed_clues(effective_round)

    def validate_quote(self, user_bid: float, user_ask: float, max_lot_size: int) -> None:
        """Validate quote inputs before executing round order flow."""
        if self.is_settled or self.current_round > self.total_rounds:
            raise ValueError("Session is already settled. Reset to start a new game.")
        if not (math.isfinite(user_bid) and math.isfinite(user_ask)):
            raise ValueError("Bid and Ask must be finite numbers.")
        if user_bid >= user_ask:
            raise ValueError(
                f"Invalid quote: Bid ({user_bid:.2f}) must be strictly less than Ask ({user_ask:.2f})."
            )
        if isinstance(max_lot_size, bool) or not isinstance(max_lot_size, int):
            raise ValueError("Max lot size must be an integer between 1 and 10.")
        if max_lot_size < 1 or max_lot_size > 10:
            raise ValueError(
                f"Invalid max lot size ({max_lot_size}): must be between 1 and 10."
            )

    def submit_quote(
        self,
        user_bid: float,
        user_ask: float,
        max_lot_size: int,
    ) -> RoundRecord:
        """Execute one round of order flow against the user's quote and update session state."""
        user_bid = float(user_bid)
        user_ask = float(user_ask)
        self.validate_quote(user_bid, user_ask, max_lot_size)

        round_num = self.current_round
        mu_t, sigma_t = self.scenario.get_belief(round_num)
        sigma_safe = max(sigma_t, 1e-6)
        spread = user_ask - user_bid
        mid_price_t = 0.5 * (user_bid + user_ask)
        true_val = self.scenario.true_value

        n_orders = int(self._rng.integers(2, 5))  # 2 to 4 incoming orders
        fills: List[OrderFill] = []
        round_sc = 0.0
        round_asl = 0.0
        noise_bought = 0
        noise_sold = 0
        informed_bought = 0
        informed_sold = 0

        for _ in range(n_orders):
            is_noise = bool(self._rng.random() < 0.65)
            if is_noise:
                if spread <= 2.5 * sigma_safe:
                    fill_prob = 1.0
                else:
                    fill_prob = math.exp(-(spread / sigma_safe - 2.5))
                if self._rng.random() >= fill_prob:
                    continue

                qty = int(self._rng.integers(1, max_lot_size + 1))
                trader_buys = bool(self._rng.random() < 0.5)
                if trader_buys:
                    # Trader lifts user_ask -> MM sells
                    delta_inv = -qty
                    delta_cash = qty * user_ask
                    sc = qty * (user_ask - mu_t)
                    noise_sold += qty
                    fill = OrderFill(
                        trader_type="noise",
                        side="trader_buy",
                        quantity=qty,
                        price=user_ask,
                        mm_delta_inventory=delta_inv,
                        mm_delta_cash=delta_cash,
                        spread_capture=sc,
                        adverse_selection_loss=0.0,
                    )
                else:
                    # Trader hits user_bid -> MM buys
                    delta_inv = qty
                    delta_cash = -qty * user_bid
                    sc = qty * (mu_t - user_bid)
                    noise_bought += qty
                    fill = OrderFill(
                        trader_type="noise",
                        side="trader_sell",
                        quantity=qty,
                        price=user_bid,
                        mm_delta_inventory=delta_inv,
                        mm_delta_cash=delta_cash,
                        spread_capture=sc,
                        adverse_selection_loss=0.0,
                    )
                self.net_inventory += fill.mm_delta_inventory
                self.cash_balance += fill.mm_delta_cash
                round_sc += fill.spread_capture
                fills.append(fill)
            else:
                # Informed trader knows true value V
                edge_threshold = 0.15 * sigma_t
                if true_val > user_ask + edge_threshold:
                    # Aggressively lifts user_ask for full max_lot_size -> MM sells
                    qty = max_lot_size
                    delta_inv = -qty
                    delta_cash = qty * user_ask
                    asl = qty * (true_val - user_ask)
                    informed_sold += qty
                    fill = OrderFill(
                        trader_type="informed",
                        side="trader_buy",
                        quantity=qty,
                        price=user_ask,
                        mm_delta_inventory=delta_inv,
                        mm_delta_cash=delta_cash,
                        spread_capture=0.0,
                        adverse_selection_loss=asl,
                    )
                    self.net_inventory += fill.mm_delta_inventory
                    self.cash_balance += fill.mm_delta_cash
                    round_asl += fill.adverse_selection_loss
                    fills.append(fill)
                elif true_val < user_bid - edge_threshold:
                    # Aggressively hits user_bid for full max_lot_size -> MM buys
                    qty = max_lot_size
                    delta_inv = qty
                    delta_cash = -qty * user_bid
                    asl = qty * (user_bid - true_val)
                    informed_bought += qty
                    fill = OrderFill(
                        trader_type="informed",
                        side="trader_sell",
                        quantity=qty,
                        price=user_bid,
                        mm_delta_inventory=delta_inv,
                        mm_delta_cash=delta_cash,
                        spread_capture=0.0,
                        adverse_selection_loss=asl,
                    )
                    self.net_inventory += fill.mm_delta_inventory
                    self.cash_balance += fill.mm_delta_cash
                    round_asl += fill.adverse_selection_loss
                    fills.append(fill)

        self.realized_spread_capture += round_sc
        self.adverse_selection_loss += round_asl
        self.mtm_pnl = self.cash_balance + self.net_inventory * mid_price_t

        self._risk_exposure_sum += abs(self.net_inventory) * sigma_t
        self.inventory_penalty_score = self._risk_exposure_sum / round_num

        new_clue = self.scenario.get_new_clue(round_num)
        summary_text = _format_round_summary(
            round_num=round_num,
            user_bid=user_bid,
            user_ask=user_ask,
            noise_bought_lots=noise_bought,
            noise_sold_lots=noise_sold,
            informed_bought_lots=informed_bought,
            informed_sold_lots=informed_sold,
        )
        record = RoundRecord(
            round_num=round_num,
            user_bid=user_bid,
            user_ask=user_ask,
            max_lot_size=max_lot_size,
            mid_price=mid_price_t,
            quoted_spread=spread,
            theoretical_mean=mu_t,
            theoretical_std=sigma_t,
            fills=fills,
            net_inventory=self.net_inventory,
            cash_balance=self.cash_balance,
            mtm_pnl=self.mtm_pnl,
            round_spread_capture=round_sc,
            round_adverse_selection_loss=round_asl,
            cumulative_spread_capture=self.realized_spread_capture,
            cumulative_adverse_selection_loss=self.adverse_selection_loss,
            inventory_penalty_score=self.inventory_penalty_score,
            new_clue_headline=new_clue.headline if new_clue else None,
            noise_bought_lots=noise_bought,
            noise_sold_lots=noise_sold,
            informed_bought_lots=informed_bought,
            informed_sold_lots=informed_sold,
            round_summary_text=summary_text,
        )
        self.rounds.append(record)
        self.current_round += 1

        if round_num >= self.total_rounds:
            self._settle()

        return record

    def _settle(self) -> None:
        """Settle final inventory at true value V and compute efficiency Sharpe."""
        self.is_settled = True
        self.final_pnl = float(
            self.cash_balance + self.net_inventory * self.scenario.true_value
        )
        pnl_curve = [r.mtm_pnl for r in self.rounds[:-1]] + [self.final_pnl]
        round_changes = np.diff(np.array([0.0] + pnl_curve, dtype=np.float64))
        std_changes = float(np.std(round_changes))
        self.efficiency_sharpe = float(self.final_pnl / (std_changes + 1e-6))

    def to_session_summary(self) -> Dict[str, Any]:
        """Serialize deterministic session telemetry for UI charts and AI Coach grounding."""
        metrics = compute_session_metrics(self)
        if not self.rounds:
            avg_spread_to_sigma = 0.0
            max_abs_inv = 0
            worst_adverse_round: Optional[int] = None
            worst_adverse_loss = 0.0
            total_noise_fills = 0
            total_informed_fills = 0
            avg_mid_error = 0.0
        else:
            ratios = [
                r.quoted_spread / max(r.theoretical_std, 1e-6) for r in self.rounds
            ]
            avg_spread_to_sigma = float(np.mean(ratios))
            max_abs_inv = max(abs(r.net_inventory) for r in self.rounds)
            worst_rec = max(
                self.rounds, key=lambda r: r.round_adverse_selection_loss
            )
            worst_adverse_loss = float(worst_rec.round_adverse_selection_loss)
            worst_adverse_round = (
                worst_rec.round_num if worst_adverse_loss > 0.0 else None
            )
            total_noise_fills = sum(
                1 for r in self.rounds for f in r.fills if f.trader_type == "noise"
            )
            total_informed_fills = sum(
                1 for r in self.rounds for f in r.fills if f.trader_type == "informed"
            )
            avg_mid_error = float(
                np.mean(
                    [
                        abs(r.mid_price - r.theoretical_mean)
                        / max(r.theoretical_std, 1e-6)
                        for r in self.rounds
                    ]
                )
            )

        effective_pnl = (
            self.final_pnl if self.final_pnl is not None else self.mtm_pnl
        )
        settlement_residual = float(
            effective_pnl - (self.realized_spread_capture - self.adverse_selection_loss)
        )

        summary: Dict[str, Any] = {
            "scenario_id": self.scenario.scenario_id,
            "scenario_title": self.scenario.title,
            "challenge_seed": self.challenge_seed,
            "rounds_completed": len(self.rounds),
            "total_rounds": self.total_rounds,
            "is_settled": self.is_settled,
            "is_complete": self.is_complete,
            "true_value": round(self.scenario.true_value, 4)
            if self.is_settled
            else None,
            "cash_balance": round(self.cash_balance, 4),
            "net_inventory": int(self.net_inventory),
            "mtm_pnl": round(self.mtm_pnl, 4),
            "final_pnl": round(self.final_pnl, 4)
            if self.final_pnl is not None
            else None,
            "realized_spread_capture": round(self.realized_spread_capture, 4),
            "adverse_selection_loss": round(self.adverse_selection_loss, 4),
            "settlement_residual": round(settlement_residual, 4),
            "inventory_penalty_score": round(self.inventory_penalty_score, 4),
            "efficiency_sharpe": round(self.efficiency_sharpe, 4)
            if self.efficiency_sharpe is not None
            else None,
            "avg_spread_to_sigma": round(avg_spread_to_sigma, 4),
            "avg_mid_error_in_sigma": round(avg_mid_error, 4),
            "max_abs_inventory": int(max_abs_inv),
            "total_noise_fills": int(total_noise_fills),
            "total_informed_fills": int(total_informed_fills),
            "worst_adverse_round": worst_adverse_round,
            "worst_adverse_loss": round(worst_adverse_loss, 4),
            **metrics,
            "rounds": [
                {
                    "round": r.round_num,
                    "bid": round(r.user_bid, 4),
                    "ask": round(r.user_ask, 4),
                    "mid": round(r.mid_price, 4),
                    "spread": round(r.quoted_spread, 4),
                    "max_lot": r.max_lot_size,
                    "fair_value_est": round(r.theoretical_mean, 4),
                    "cond_std": round(r.theoretical_std, 4),
                    "noise_bought_lots": r.noise_bought_lots,
                    "noise_sold_lots": r.noise_sold_lots,
                    "informed_bought_lots": r.informed_bought_lots,
                    "informed_sold_lots": r.informed_sold_lots,
                    "round_volume": r.round_volume,
                    "noise_fills": sum(
                        1 for f in r.fills if f.trader_type == "noise"
                    ),
                    "informed_fills": sum(
                        1 for f in r.fills if f.trader_type == "informed"
                    ),
                    "net_inventory": r.net_inventory,
                    "mtm_pnl": round(r.mtm_pnl, 4),
                    "round_spread_capture": round(r.round_spread_capture, 4),
                    "round_adverse_selection_loss": round(
                        r.round_adverse_selection_loss, 4
                    ),
                    "clue": r.new_clue_headline,
                    "summary": r.round_summary_text,
                }
                for r in self.rounds
            ],
        }
        return summary


def compute_session_metrics(session: MarketSessionState) -> Dict[str, Any]:
    """Compute deterministic liquidity-obligation metrics and scoring ceilings."""
    total_volume_traded = sum(r.round_volume for r in session.rounds)
    active_rounds_count = sum(1 for r in session.rounds if r.round_volume > 0)
    informed_rounds = [r.round_num for r in session.rounds if r.has_toxic_flow]
    passive_quoting_penalty = (
        total_volume_traded < MIN_LIQUIDITY_VOLUME_LOTS
        or active_rounds_count < MIN_ACTIVE_ROUNDS
    )
    max_allowed_spread_score = (
        PASSIVE_MAX_SPREAD_SCORE if passive_quoting_penalty else 10
    )
    max_allowed_inventory_score = (
        PASSIVE_MAX_INVENTORY_SCORE if passive_quoting_penalty else 10
    )
    return {
        "total_volume_traded": int(total_volume_traded),
        "active_rounds_count": int(active_rounds_count),
        "informed_rounds": informed_rounds,
        "passive_quoting_penalty": bool(passive_quoting_penalty),
        "max_allowed_spread_score": int(max_allowed_spread_score),
        "max_allowed_inventory_score": int(max_allowed_inventory_score),
    }
