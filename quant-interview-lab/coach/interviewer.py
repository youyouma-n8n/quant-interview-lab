from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

DEFAULT_CLOUD_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_CLOUD_MODEL = "llama-3.3-70b-versatile"

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_OLLAMA_MODEL = "qwen3.8:27b-mlx"

AVAILABLE_OLLAMA_MODELS: List[str] = [
    "qwen3.8:27b-mlx",
    "qwen3.6:35b-mlx",
    "gemma4:26b-mlx",
    "gpt-oss:20b",
]
PROVIDER_PRESETS: List[str] = [
    "Auto-Detect",
    "Cloud API (Groq / OpenAI)",
    "Local Ollama",
]
OLLAMA_OPTIONS: Dict[str, Any] = {
    "num_ctx": 4096,
    "temperature": 0.15,
}
DETERMINISTIC_FAST_LABEL = "Deterministic Quant Engine (Cloud Fast Mode)"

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
class CoachBackend:
    """Resolved LLM or deterministic coaching backend."""

    mode: str  # "byok" | "cloud_secret" | "local_ollama" | "deterministic"
    base_url: Optional[str]
    api_key: Optional[str]
    model: str
    display_label: str
    is_ollama: bool


@dataclass(frozen=True)
class CoachEvaluation:
    """Structured coaching output together with source attribution metadata."""

    critique: MarketMakerCritique
    source: str  # "ollama" | "cloud_secret" | "byok" | "deterministic_fallback"
    model: str
    fallback_reason: Optional[str] = None
    display_label: str = DETERMINISTIC_FAST_LABEL


def is_local_ollama_available(
    tags_url: str = DEFAULT_OLLAMA_TAGS_URL,
    timeout: float = 0.3,
) -> bool:
    """Perform a fast HTTP probe against local Ollama's /api/tags endpoint."""
    try:
        req = urllib.request.Request(tags_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return getattr(resp, "status", 200) == 200
    except Exception:
        return False


def _read_streamlit_secrets() -> Dict[str, str]:
    """Safely extract LLM_* keys from st.secrets without crashing outside Streamlit or without secrets.toml."""
    try:
        import streamlit as st

        secrets_obj = st.secrets
        extracted: Dict[str, str] = {}
        for key in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
            try:
                if key in secrets_obj:
                    val = secrets_obj[key]
                    if val is not None and str(val).strip():
                        extracted[key] = str(val).strip()
            except Exception:
                continue
        return extracted
    except Exception:
        return {}


def _is_localhost_ollama_url(url: str) -> bool:
    lower = url.lower()
    return "localhost:11434" in lower or "127.0.0.1:11434" in lower


def resolve_coach_backend(
    *,
    enable_ai_coach: bool = True,
    provider_preset: str = "Auto-Detect",
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    secrets: Optional[Mapping[str, Any]] = None,
    ollama_probe: Optional[Callable[[], bool]] = None,
) -> CoachBackend:
    """Resolve active coach backend in priority order: BYOK -> st.secrets -> Local Ollama (0.3s) -> Deterministic."""
    if not enable_ai_coach:
        return CoachBackend(
            mode="deterministic",
            base_url=None,
            api_key=None,
            model="rule-based",
            display_label=DETERMINISTIC_FAST_LABEL,
            is_ollama=False,
        )

    clean_key = (api_key or "").strip()
    clean_url = (base_url or "").strip()
    clean_model = (model or "").strip()
    probe_fn = ollama_probe if ollama_probe is not None else is_local_ollama_available

    # Tier 1: User Override (Sidebar BYOK)
    if clean_key or (clean_url and provider_preset != "Local Ollama"):
        resolved_url = clean_url or DEFAULT_CLOUD_BASE_URL
        is_ollama = _is_localhost_ollama_url(resolved_url)
        resolved_model = clean_model or (
            DEFAULT_OLLAMA_MODEL if is_ollama else DEFAULT_CLOUD_MODEL
        )
        resolved_key = clean_key or ("ollama" if is_ollama else "sk-byok")
        label = (
            f"Ollama ({resolved_model})"
            if is_ollama
            else f"Cloud LLM ({resolved_model})"
        )
        return CoachBackend(
            mode="byok",
            base_url=resolved_url,
            api_key=resolved_key,
            model=resolved_model,
            display_label=label,
            is_ollama=is_ollama,
        )

    # Explicit Local Ollama preset selected in sidebar
    if provider_preset == "Local Ollama":
        resolved_url = clean_url or DEFAULT_OLLAMA_BASE_URL
        resolved_model = clean_model or DEFAULT_OLLAMA_MODEL
        if clean_url and not _is_localhost_ollama_url(clean_url):
            return CoachBackend(
                mode="byok",
                base_url=resolved_url,
                api_key="ollama",
                model=resolved_model,
                display_label=f"Ollama ({resolved_model})",
                is_ollama=True,
            )
        if probe_fn():
            return CoachBackend(
                mode="local_ollama",
                base_url=resolved_url,
                api_key="ollama",
                model=resolved_model,
                display_label=f"Ollama ({resolved_model})",
                is_ollama=True,
            )
        return CoachBackend(
            mode="deterministic",
            base_url=None,
            api_key=None,
            model="rule-based",
            display_label=DETERMINISTIC_FAST_LABEL,
            is_ollama=False,
        )

    # Tier 2: Cloud Secret (st.secrets)
    secret_map: Mapping[str, Any] = (
        secrets if secrets is not None else _read_streamlit_secrets()
    )
    secret_key = str(secret_map.get("LLM_API_KEY") or "").strip()
    if secret_key:
        resolved_url = (
            str(secret_map.get("LLM_BASE_URL") or "").strip()
            or DEFAULT_CLOUD_BASE_URL
        )
        resolved_model = (
            clean_model
            or str(secret_map.get("LLM_MODEL") or "").strip()
            or DEFAULT_CLOUD_MODEL
        )
        return CoachBackend(
            mode="cloud_secret",
            base_url=resolved_url,
            api_key=secret_key,
            model=resolved_model,
            display_label=f"Cloud LLM ({resolved_model})",
            is_ollama=False,
        )

    # Tier 3: Local Ollama Auto-Detection (0.3s probe)
    if provider_preset == "Auto-Detect" and probe_fn():
        resolved_model = clean_model or DEFAULT_OLLAMA_MODEL
        return CoachBackend(
            mode="local_ollama",
            base_url=DEFAULT_OLLAMA_BASE_URL,
            api_key="ollama",
            model=resolved_model,
            display_label=f"Ollama ({resolved_model})",
            is_ollama=True,
        )

    # Tier 4: Zero-LLM Deterministic Fallback
    return CoachBackend(
        mode="deterministic",
        base_url=None,
        api_key=None,
        model="rule-based",
        display_label=DETERMINISTIC_FAST_LABEL,
        is_ollama=False,
    )


def _clamp_score(value: float, upper: int = 10) -> int:
    return int(max(1, min(upper, round(value))))


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _resolve_liquidity_caps(
    session_summary: Dict[str, Any],
) -> tuple[bool, int, int, int, int]:
    """Extract or derive liquidity-obligation penalty flags and score ceilings."""
    if "total_volume_traded" in session_summary:
        total_vol = int(session_summary["total_volume_traded"])
    else:
        rounds = session_summary.get("rounds") or []
        total_vol = sum(int(r.get("round_volume", 0)) for r in rounds)

    if "active_rounds_count" in session_summary:
        active_rounds = int(session_summary["active_rounds_count"])
    else:
        rounds = session_summary.get("rounds") or []
        active_rounds = sum(1 for r in rounds if int(r.get("round_volume", 0)) > 0)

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

    penalty, max_spread_cap, max_inv_cap, total_vol, active_rounds = (
        _resolve_liquidity_caps(session_summary)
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
    if avg_mid_err > 0.65:
        spread_base -= 1.2
    spread_score = _clamp_score(spread_base, upper=max_spread_cap)

    # Inventory control score: penalize large peak and terminal unhedged exposure
    inv_base = 9.5 - 0.18 * max_abs_inv - 0.12 * abs(net_inv)
    if max_abs_inv <= 5 and abs(net_inv) <= 3:
        inv_base = max(inv_base, 8.5)
    inv_score = _clamp_score(inv_base, upper=max_inv_cap)

    # 2-sentence diagnosis citing exact total_volume_traded, spread_capture, adverse_selection_loss & worst round
    if penalty:
        if informed_rounds:
            rounds_str = ", ".join(f"R{r}" for r in informed_rounds)
            diagnosis = (
                f"Passive quoting penalty triggered: only {total_vol} lots traded across {active_rounds}/10 active rounds "
                f"(spread capture {spread_capture:+.2f}, adverse selection {adverse_loss:.2f}, final PnL {final_pnl:+.2f}). "
                f"Wide {avg_spread_ratio:.2f}x SD spreads deterred flow while informed traders still hit in {rounds_str} (worst R{worst_round}: -{worst_loss:.2f})."
            )
        else:
            diagnosis = (
                f"Passive quoting penalty triggered: only {total_vol} lots traded across {active_rounds}/10 active rounds "
                f"(spread capture {spread_capture:+.2f}, adverse selection {adverse_loss:.2f}, final PnL {final_pnl:+.2f}). "
                f"Wide {avg_spread_ratio:.2f}x SD quotes failed to attract flow, so near-zero inventory ({net_inv:+d}) reflects risk avoidance rather than market making."
            )
    elif informed_rounds and adverse_loss > 0:
        rounds_str = ", ".join(f"R{r}" for r in informed_rounds)
        diagnosis = (
            f"Traded {total_vol} lots across {active_rounds}/10 rounds for {final_pnl:+.2f} final PnL, earning "
            f"{spread_capture:+.2f} spread capture against {adverse_loss:.2f} adverse selection across {informed_fills} informed fills. "
            f"Toxic flow struck in {rounds_str} (worst R{worst_round}: -{worst_loss:.2f}; peak inventory {max_abs_inv} lots, terminal {net_inv:+d})."
        )
    else:
        diagnosis = (
            f"Traded {total_vol} lots across {active_rounds}/10 rounds for {final_pnl:+.2f} final PnL, capturing "
            f"{spread_capture:+.2f} from noise flow with {adverse_loss:.2f} adverse selection. "
            f"Average spread was {avg_spread_ratio:.2f}x SD with peak inventory of {max_abs_inv} lots (terminal {net_inv:+d})."
        )

    # Tailored desk improvement tip by dominant failure mode
    if penalty or avg_spread_ratio > 2.4:
        tip = (
            "Passive Quoting / Wide Spreads: tighten quotes inside 0.8x-1.8x conditional SD with 3-5 lot size so "
            "2-way noise flow fills every round (>= 12 lots across >= 4 active rounds) while managing risk via skew."
        )
    elif avg_mid_err >= 0.65:
        tip = (
            "Slow Bayesian Updating: immediately re-center your mid onto the updated conditional expectation E[V|Ft] "
            "after every mid-game clue reveal before sizing up, so informed traders cannot pick off stale pre-clue quotes."
        )
    elif max_abs_inv >= 10 or abs(net_inv) >= 6:
        tip = (
            "Unhedged Directional Inventory: apply Avellaneda-Stoikov skewing by shifting both bid and ask down ~0.10x SD "
            "per excess lot when long (and up when short) so noise flow flattens risk before Round 10 settlement."
        )
    elif adverse_loss > max(0.0, spread_capture):
        tip = (
            "Adverse Selection Defense: widen to ~1.2x-1.8x conditional SD before information reveals, re-anchor mid "
            "immediately on new clues, and cut lot size after one-sided toxic sweeps."
        )
    else:
        tip = (
            "Maintain disciplined posterior tracking around E[V|Ft] and scale lot size selectively once mid-game "
            "Bayesian clues compress conditional SD, keeping terminal inventory near flat."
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
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    provider_preset: str = "Auto-Detect",
    timeout: float = 120.0,
    client: Optional[Any] = None,
    secrets: Optional[Mapping[str, Any]] = None,
    ollama_probe: Optional[Callable[[], bool]] = None,
) -> CoachEvaluation:
    """Evaluate a market-making session via adaptive LLM routing with zero-crash deterministic fallback."""
    if not enable_ai_coach:
        return CoachEvaluation(
            critique=deterministic_rule_debrief(session_summary),
            source="deterministic_fallback",
            model="rule-based",
            fallback_reason=None,
            display_label=DETERMINISTIC_FAST_LABEL,
        )

    # Resolve backend unless a test client is directly injected without explicit cloud config
    if client is not None:
        clean_url = (base_url or "").strip()
        clean_key = (api_key or "").strip()
        is_cloud = bool(clean_key and clean_key != "ollama") or (
            bool(clean_url) and not _is_localhost_ollama_url(clean_url)
        )
        resolved_model = (model or "").strip() or (
            DEFAULT_CLOUD_MODEL if is_cloud else DEFAULT_OLLAMA_MODEL
        )
        backend = CoachBackend(
            mode="byok" if is_cloud else "local_ollama",
            base_url=clean_url
            or (DEFAULT_CLOUD_BASE_URL if is_cloud else DEFAULT_OLLAMA_BASE_URL),
            api_key=clean_key or "ollama",
            model=resolved_model,
            display_label=(
                f"Cloud LLM ({resolved_model})"
                if is_cloud
                else f"Ollama ({resolved_model})"
            ),
            is_ollama=not is_cloud,
        )
    else:
        backend = resolve_coach_backend(
            enable_ai_coach=enable_ai_coach,
            provider_preset=provider_preset,
            base_url=base_url,
            model=model,
            api_key=api_key,
            secrets=secrets,
            ollama_probe=ollama_probe,
        )

    if backend.mode == "deterministic":
        return CoachEvaluation(
            critique=deterministic_rule_debrief(session_summary),
            source="deterministic_fallback",
            model="rule-based",
            fallback_reason=None,
            display_label=backend.display_label,
        )

    messages = build_coach_messages(session_summary)
    llm_client = client or OpenAI(
        base_url=backend.base_url,
        api_key=backend.api_key or "ollama",
        timeout=timeout,
    )
    provider_kwargs: Dict[str, Any] = (
        {"extra_body": {"options": dict(OLLAMA_OPTIONS)}}
        if backend.is_ollama
        else {"temperature": 0.15}
    )

    try:
        critique: Optional[MarketMakerCritique] = None

        # Primary path: OpenAI structured outputs parse()
        beta = getattr(llm_client, "beta", None)
        if beta is not None and hasattr(beta, "chat") and hasattr(beta.chat, "completions"):
            try:
                parsed_resp = beta.chat.completions.parse(
                    model=backend.model,
                    messages=messages,
                    response_format=MarketMakerCritique,
                    **provider_kwargs,
                )
                msg = parsed_resp.choices[0].message
                if getattr(msg, "parsed", None) is not None:
                    critique = MarketMakerCritique.model_validate(msg.parsed)
                elif getattr(msg, "content", None):
                    critique = MarketMakerCritique.model_validate_json(
                        _extract_json_payload(str(msg.content))
                    )
            except (
                AttributeError,
                NotImplementedError,
                TypeError,
                ValueError,
                ValidationError,
            ):
                critique = None

        # Secondary path: standard chat.completions.create with json_schema (or json_object retry for cloud)
        if critique is None:
            try:
                response = llm_client.chat.completions.create(
                    model=backend.model,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "MarketMakerCritique",
                            "schema": MarketMakerCritique.model_json_schema(),
                        },
                    },
                    **provider_kwargs,
                )
            except Exception:
                if backend.is_ollama:
                    raise
                response = llm_client.chat.completions.create(
                    model=backend.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    **provider_kwargs,
                )
            content = response.choices[0].message.content or ""
            critique = MarketMakerCritique.model_validate_json(
                _extract_json_payload(content)
            )

        critique = _apply_liquidity_caps(critique, session_summary)
        source_name = "ollama" if backend.is_ollama else backend.mode
        return CoachEvaluation(
            critique=critique,
            source=source_name,
            model=backend.model,
            fallback_reason=None,
            display_label=backend.display_label,
        )
    except Exception as exc:
        return CoachEvaluation(
            critique=deterministic_rule_debrief(session_summary),
            source="deterministic_fallback",
            model=backend.model,
            fallback_reason=f"{type(exc).__name__}: {exc}",
            display_label=DETERMINISTIC_FAST_LABEL,
        )
