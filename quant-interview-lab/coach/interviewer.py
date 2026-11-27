from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3.8:27b-mlx"
AVAILABLE_OLLAMA_MODELS: List[str] = [
    "qwen3.8:27b-mlx",
    "qwen3.6:35b-mlx",
    "gemma4:26b-mlx",
    "gpt-oss:20b",
]
OLLAMA_OPTIONS: Dict[str, Any] = {
    "num_ctx": 4096,
    "temperature": 0.15,
}

SYSTEM_PROMPT = (
    "You are a senior quantitative trading desk interviewer (Jane Street / SIG style) "
    "debriefing a candidate after a 10-round market-making interview simulation.\n"
    "STRICT GROUNDING & LIQUIDITY OBLIGATION RULES:\n"
    "1. Use ONLY numbers, round numbers, PnL values, lot volumes, inventory figures, and prices present in the provided session summary JSON.\n"
    "2. NEVER invent, estimate, or extrapolate any PnL, round number, fill count, or price not explicitly present in the JSON.\n"
    "3. ENFORCE LIQUIDITY OBLIGATION: A market maker is paid to provide liquidity. If `passive_quoting_penalty` is true "
    "(fewer than 12 total lots traded or fewer than 4 active rounds across 10 rounds), `spread_discipline_score` MUST NOT exceed 4 "
    "and `inventory_control_score` MUST NOT exceed 5, even if `net_inventory` ended near zero.\n"
    "4. MULTI-ROUND GROUNDING: `adverse_selection_diagnosis` MUST cite `total_volume_traded` and the specific round numbers "
    "from `informed_rounds` where informed flow hit the user's quotes (or explicitly note that spreads were too wide to attract flow).\n"
    "5. Output ONLY a valid JSON object matching the exact MarketMakerCritique schema with keys: "
    "spread_discipline_score (int 1..10), inventory_control_score (int 1..10), "
    "adverse_selection_diagnosis (string <= 450 chars, 2 concise sentences citing exact round/volume/PnL figures from the JSON), "
    "desk_improvement_tip (string <= 350 chars, actionable desk adjustment rule for next session)."
)


class MarketMakerCritique(BaseModel):
    spread_discipline_score: int = Field(
        ge=1,
        le=10,
        description="1-10 score on bid-ask width calibration relative to uncertainty",
    )
    inventory_control_score: int = Field(
        ge=1,
        le=10,
        description="1-10 score on skewing quotes to manage inventory risk",
    )
    adverse_selection_diagnosis: str = Field(
        max_length=450,
        description="Concise 2-sentence analysis citing exact round/PnL figures from the session JSON",
    )
    desk_improvement_tip: str = Field(
        max_length=350,
        description="Actionable Jane Street / SIG market-making adjustment rule for next session",
    )


@dataclass(frozen=True)
class CoachEvaluation:
    """Structured coaching output together with source attribution metadata."""

    critique: MarketMakerCritique
    source: str  # "ollama" | "deterministic_fallback"
    model: str
    fallback_reason: Optional[str] = None


def _clamp_score(value: float, upper: int = 10) -> int:
    return int(max(1, min(upper, round(value))))


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _resolve_liquidity_caps(session_summary: Dict[str, Any]) -> tuple[bool, int, int, int, int]:
    """Extract or derive liquidity-obligation penalty flags and score ceilings."""
    if "total_volume_traded" in session_summary:
        total_vol = int(session_summary["total_volume_traded"])
    else:
        rounds = session_summary.get("rounds") or []
        total_vol = sum(
            int(r.get("round_volume", 0)) for r in rounds
        )

    if "active_rounds_count" in session_summary:
        active_rounds = int(session_summary["active_rounds_count"])
    else:
        rounds = session_summary.get("rounds") or []
        active_rounds = sum(
            1 for r in rounds if int(r.get("round_volume", 0)) > 0
        )

    if "passive_quoting_penalty" in session_summary:
        penalty = bool(session_summary["passive_quoting_penalty"])
    else:
        penalty = (total_vol < 12) or (active_rounds < 4)

    max_spread = int(
        session_summary.get("max_allowed_spread_score", 4 if penalty else 10)
    )
    max_inv = int(
        session_summary.get("max_allowed_inventory_score", 5 if penalty else 10)
    )
    if penalty:
        max_spread = min(max_spread, 4)
        max_inv = min(max_inv, 5)
    return penalty, max_spread, max_inv, total_vol, active_rounds


def _apply_liquidity_caps(
    critique: MarketMakerCritique,
    session_summary: Dict[str, Any],
) -> MarketMakerCritique:
    """Deterministically enforce passive-quoting caps on any critique output."""
    penalty, max_spread, max_inv, _, _ = _resolve_liquidity_caps(session_summary)
    if not penalty:
        return critique
    capped_spread = min(critique.spread_discipline_score, max_spread)
    capped_inv = min(critique.inventory_control_score, max_inv)
    if (
        capped_spread == critique.spread_discipline_score
        and capped_inv == critique.inventory_control_score
    ):
        return critique
    return MarketMakerCritique(
        spread_discipline_score=capped_spread,
        inventory_control_score=capped_inv,
        adverse_selection_diagnosis=critique.adverse_selection_diagnosis,
        desk_improvement_tip=critique.desk_improvement_tip,
    )


def deterministic_rule_debrief(session_summary: Dict[str, Any]) -> MarketMakerCritique:
    """Zero-crash deterministic rule-based debrief strictly citing session_summary metrics."""
    final_pnl = float(
        session_summary.get("final_pnl")
        if session_summary.get("final_pnl") is not None
        else session_summary.get("mtm_pnl", 0.0)
    )
    spread_capture = float(session_summary.get("realized_spread_capture", 0.0))
    adverse_loss = float(session_summary.get("adverse_selection_loss", 0.0))
    net_inv = int(session_summary.get("net_inventory", 0))
    max_abs_inv = int(session_summary.get("max_abs_inventory", abs(net_inv)))
    avg_spread_ratio = float(session_summary.get("avg_spread_to_sigma", 1.0))
    avg_mid_err = float(session_summary.get("avg_mid_error_in_sigma", 0.0))
    worst_round = session_summary.get("worst_adverse_round")
    worst_loss = float(session_summary.get("worst_adverse_loss", 0.0))
    informed_fills = int(session_summary.get("total_informed_fills", 0))
    informed_rounds = session_summary.get("informed_rounds") or []
    if not informed_rounds and worst_round is not None:
        informed_rounds = [worst_round]

    penalty, max_spread_cap, max_inv_cap, total_vol, active_rounds = _resolve_liquidity_caps(
        session_summary
    )

    # Spread discipline score: sweet spot around 0.6*sigma to 2.0*sigma with positive capture
    if avg_spread_ratio <= 0.0:
        spread_base = 5.0
    elif 0.5 <= avg_spread_ratio <= 2.2:
        spread_base = 8.5 - abs(avg_spread_ratio - 1.2) * 1.2
    elif avg_spread_ratio < 0.5:
        spread_base = 4.5 + avg_spread_ratio * 4.0
    else:
        spread_base = max(2.0, 7.5 - (avg_spread_ratio - 2.2) * 1.5)

    if spread_capture > adverse_loss and spread_capture > 0:
        spread_base += 1.0
    elif adverse_loss > max(1.0, spread_capture * 1.5):
        spread_base -= 1.5
    if avg_mid_err > 0.75:
        spread_base -= 1.0
    spread_score = _clamp_score(spread_base, upper=max_spread_cap)

    # Inventory control score: penalize large peak and terminal unhedged exposure
    inv_base = 9.5 - 0.18 * max_abs_inv - 0.12 * abs(net_inv)
    if max_abs_inv <= 5 and abs(net_inv) <= 3:
        inv_base = max(inv_base, 8.5)
    inv_score = _clamp_score(inv_base, upper=max_inv_cap)

    if penalty:
        if informed_rounds:
            rounds_str = ", ".join(f"R{r}" for r in informed_rounds)
            diagnosis = (
                f"Passive quoting penalty triggered: only {total_vol} total lots traded across {active_rounds}/10 active rounds "
                f"(final PnL {final_pnl:+.2f}), failing minimum liquidity obligations. "
                f"Spreads averaged {avg_spread_ratio:.2f}x SD while informed flow still hit in {rounds_str} (-{adverse_loss:.2f})."
            )
        else:
            diagnosis = (
                f"Passive quoting penalty triggered: only {total_vol} total lots traded across {active_rounds}/10 active rounds "
                f"(final PnL {final_pnl:+.2f}) because spreads averaged {avg_spread_ratio:.2f}x SD and failed to attract flow. "
                f"Near-zero inventory ({net_inv:+d}) reflects dodging risk rather than active market making."
            )
    elif informed_rounds and adverse_loss > 0:
        rounds_str = ", ".join(f"R{r}" for r in informed_rounds)
        diagnosis = (
            f"Traded {total_vol} total lots ({active_rounds}/10 active rounds) for final PnL {final_pnl:+.2f}, "
            f"with {spread_capture:+.2f} spread capture vs {adverse_loss:.2f} adverse selection across {informed_fills} informed fills. "
            f"Toxic flow hit in {rounds_str} (worst R{worst_round}: -{worst_loss:.2f}; terminal inventory {net_inv:+d})."
        )
    else:
        diagnosis = (
            f"Traded {total_vol} total lots ({active_rounds}/10 active rounds) for final PnL {final_pnl:+.2f} "
            f"with {spread_capture:+.2f} spread capture and zero informed adverse selection. "
            f"Average spread was {avg_spread_ratio:.2f}x SD with max inventory {max_abs_inv} lots (terminal {net_inv:+d})."
        )

    if penalty:
        tip = (
            "Quote tighter markets (0.8x-1.8x conditional SD) with 3-5 lot size so noise flow fills every round; "
            "a market maker must turn over >= 12 lots across >= 4 rounds while managing inventory via quote skewing."
        )
    elif adverse_loss > max(0.0, spread_capture):
        tip = (
            "Widen quotes to ~1.2x-1.8x conditional SD before information reveals and immediately "
            "re-center mid onto the Bayesian posterior after clues; fade toxic one-sided sweeps by cutting lot size."
        )
    elif max_abs_inv >= 12 or abs(net_inv) >= 8:
        tip = (
            "Apply Avellaneda-Stoikov inventory skewing: shift both bid and ask down by ~0.10x SD per "
            "excess lot when long (and up when short) so noise flow flattens risk before Round 10 settlement."
        )
    elif avg_spread_ratio > 2.4:
        tip = (
            "Tighten spreads below 2.0x conditional SD to capture consistent 2-way noise flow while "
            "keeping mid anchored to E[V | F_t] after each Bayesian reveal."
        )
    else:
        tip = (
            "Maintain tight posterior tracking around E[V | F_t] and scale lot size up only after "
            "mid-game reveals compress conditional SD, keeping terminal inventory near flat."
        )

    return MarketMakerCritique(
        spread_discipline_score=spread_score,
        inventory_control_score=inv_score,
        adverse_selection_diagnosis=_truncate(diagnosis, 450),
        desk_improvement_tip=_truncate(tip, 350),
    )


def _extract_json_payload(raw_text: str) -> str:
    """Strip reasoning tags (<think>...</think>) and code fences to isolate JSON."""
    cleaned = re.sub(
        r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def build_coach_messages(session_summary: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build strictly grounded system and user messages from the deterministic session summary."""
    summary_json = json.dumps(session_summary, indent=2, sort_keys=True)
    user_prompt = (
        "Evaluate the following completed market-making session using ONLY the exact numbers in this JSON. "
        "Cite total_volume_traded and any informed_rounds explicitly, and strictly honor passive_quoting_penalty score caps.\n\n"
        f"```json\n{summary_json}\n```"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def evaluate_session(
    session_summary: Dict[str, Any],
    *,
    enable_ai_coach: bool = True,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: float = 120.0,
    client: Optional[Any] = None,
) -> CoachEvaluation:
    """Evaluate a market-making session via local Ollama with zero-crash deterministic fallback."""
    if not enable_ai_coach:
        return CoachEvaluation(
            critique=deterministic_rule_debrief(session_summary),
            source="deterministic_fallback",
            model="rule-based",
            fallback_reason="Local AI Coach disabled",
        )

    messages = build_coach_messages(session_summary)
    extra_body = {"options": dict(OLLAMA_OPTIONS)}
    llm_client = client or OpenAI(
        base_url=base_url,
        api_key="ollama",
        timeout=timeout,
    )

    try:
        critique: Optional[MarketMakerCritique] = None

        # Primary path: OpenAI structured outputs parse() (supported by modern Ollama)
        beta = getattr(llm_client, "beta", None)
        if beta is not None and hasattr(beta, "chat") and hasattr(beta.chat, "completions"):
            try:
                parsed_resp = beta.chat.completions.parse(
                    model=model,
                    messages=messages,
                    response_format=MarketMakerCritique,
                    extra_body=extra_body,
                )
                msg = parsed_resp.choices[0].message
                if getattr(msg, "parsed", None) is not None:
                    critique = MarketMakerCritique.model_validate(msg.parsed)
                elif getattr(msg, "content", None):
                    critique = MarketMakerCritique.model_validate_json(
                        _extract_json_payload(str(msg.content))
                    )
            except (AttributeError, NotImplementedError, TypeError, ValueError, ValidationError):
                critique = None

        # Secondary path: standard chat.completions.create with JSON schema / JSON object
        if critique is None:
            response = llm_client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "MarketMakerCritique",
                        "schema": MarketMakerCritique.model_json_schema(),
                    },
                },
                extra_body=extra_body,
            )
            content = response.choices[0].message.content or ""
            critique = MarketMakerCritique.model_validate_json(
                _extract_json_payload(content)
            )

        critique = _apply_liquidity_caps(critique, session_summary)
        return CoachEvaluation(
            critique=critique,
            source="ollama",
            model=model,
            fallback_reason=None,
        )
    except Exception as exc:
        return CoachEvaluation(
            critique=deterministic_rule_debrief(session_summary),
            source="deterministic_fallback",
            model=model,
            fallback_reason=f"{type(exc).__name__}: {exc}",
        )
