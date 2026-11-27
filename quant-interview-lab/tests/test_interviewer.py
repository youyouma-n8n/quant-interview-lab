from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from coach.interviewer import (
    AVAILABLE_OLLAMA_MODELS,
    DEFAULT_CLOUD_BASE_URL,
    DEFAULT_CLOUD_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DETERMINISTIC_FAST_LABEL,
    OLLAMA_OPTIONS,
    MarketMakerCritique,
    build_coach_messages,
    deterministic_rule_debrief,
    evaluate_session,
    resolve_coach_backend,
)
from engine.market_sim import MarketSessionState


def _sample_settled_summary() -> Dict[str, Any]:
    session = MarketSessionState.new_session("dice_sum_3", seed=17)
    for _ in range(10):
        mu, sd = session.current_belief()
        session.submit_quote(mu - 0.5 * sd, mu + 0.5 * sd, max_lot_size=3)
    return session.to_session_summary()


def test_default_models_and_grounding_prompt() -> None:
    assert DEFAULT_OLLAMA_MODEL == "qwen3.8:27b-mlx"
    assert AVAILABLE_OLLAMA_MODELS == [
        "qwen3.8:27b-mlx",
        "qwen3.6:35b-mlx",
        "gemma4:26b-mlx",
        "gpt-oss:20b",
    ]
    assert OLLAMA_OPTIONS == {"num_ctx": 4096, "temperature": 0.15}

    summary = _sample_settled_summary()
    messages = build_coach_messages(summary)
    assert messages[0]["role"] == "system"
    assert "NEVER invent" in messages[0]["content"]
    assert str(summary["final_pnl"]) in messages[1]["content"]


def test_disabled_coach_uses_deterministic_fallback_without_network() -> None:
    summary = _sample_settled_summary()

    class ExplodingClient:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError("Network client must not be invoked when disabled")

    res = evaluate_session(summary, enable_ai_coach=False, client=ExplodingClient())
    assert res.source == "deterministic_fallback"
    assert isinstance(res.critique, MarketMakerCritique)
    assert 1 <= res.critique.spread_discipline_score <= 10
    assert 1 <= res.critique.inventory_control_score <= 10
    assert len(res.critique.adverse_selection_diagnosis) <= 450
    assert len(res.critique.desk_improvement_tip) <= 350


def test_mocked_ollama_structured_response_with_think_tags() -> None:
    summary = _sample_settled_summary()
    captured: Dict[str, Any] = {}

    payload = {
        "spread_discipline_score": 8,
        "inventory_control_score": 7,
        "adverse_selection_diagnosis": (
            f"Final PnL was {summary['final_pnl']:.2f} with {summary['adverse_selection_loss']:.2f} "
            f"in adverse selection across {summary['total_informed_fills']} informed fills."
        ),
        "desk_improvement_tip": "Skew your mid by 0.15 SD per 5 lots of excess inventory.",
    }
    raw_content = f"<think>Checking JSON figures...</think>\n```json\n{json.dumps(payload)}\n```"

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=raw_content))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    res = evaluate_session(
        summary,
        enable_ai_coach=True,
        model="qwen3.8:27b-mlx",
        client=fake_client,
    )
    assert res.source == "ollama"
    assert res.model == "qwen3.8:27b-mlx"
    assert res.critique.spread_discipline_score == 8
    assert res.critique.inventory_control_score == 7
    assert captured["model"] == "qwen3.8:27b-mlx"
    assert captured["extra_body"] == {"options": {"num_ctx": 4096, "temperature": 0.15}}


def test_ollama_connection_error_falls_back_cleanly() -> None:
    summary = _sample_settled_summary()

    class OfflineCompletions:
        def create(self, **kwargs: Any) -> Any:
            raise ConnectionError("Connection refused: localhost:11434")

    offline_client = SimpleNamespace(chat=SimpleNamespace(completions=OfflineCompletions()))
    res = evaluate_session(summary, enable_ai_coach=True, client=offline_client)
    assert res.source == "deterministic_fallback"
    assert res.fallback_reason is not None and "ConnectionError" in res.fallback_reason
    assert isinstance(res.critique, MarketMakerCritique)


def test_ollama_malformed_json_falls_back_cleanly() -> None:
    summary = _sample_settled_summary()

    class BadJsonCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"spread_discipline_score": 999, "bad": true}'
                        )
                    )
                ]
            )

    bad_client = SimpleNamespace(chat=SimpleNamespace(completions=BadJsonCompletions()))
    res = evaluate_session(summary, enable_ai_coach=True, client=bad_client)
    assert res.source == "deterministic_fallback"
    assert isinstance(res.critique, MarketMakerCritique)
    direct = deterministic_rule_debrief(summary)
    assert res.critique == direct


def _sample_passive_summary() -> Dict[str, Any]:
    session = MarketSessionState.new_session("dice_sum_3", challenge_seed="PASSIVE-99")
    for _ in range(10):
        session.submit_quote(-100.0, 200.0, max_lot_size=1)
    return session.to_session_summary()


def test_passive_quoting_caps_enforced_in_fallback_and_ollama() -> None:
    passive_summary = _sample_passive_summary()
    assert passive_summary["total_volume_traded"] < 12
    assert passive_summary["passive_quoting_penalty"] is True

    # Prompt includes liquidity obligation instruction
    messages = build_coach_messages(passive_summary)
    assert "passive_quoting_penalty" in messages[0]["content"]
    assert "total_volume_traded" in messages[0]["content"]

    # Deterministic fallback enforces caps and cites total_volume_traded
    fb = deterministic_rule_debrief(passive_summary)
    assert fb.spread_discipline_score <= 4
    assert fb.inventory_control_score <= 5
    assert str(passive_summary["total_volume_traded"]) in fb.adverse_selection_diagnosis

    # Even if a mocked LLM ignores the prompt and returns 9/10, post-validation clamp enforces 4 & 5
    inflated_payload = {
        "spread_discipline_score": 9,
        "inventory_control_score": 10,
        "adverse_selection_diagnosis": (
            f"Only {passive_summary['total_volume_traded']} lots traded because spreads were too wide."
        ),
        "desk_improvement_tip": "Tighten spreads inside 1.5x conditional SD to provide liquidity.",
    }

    class InflatedCompletions:
        def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(inflated_payload))
                    )
                ]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=InflatedCompletions()))
    res = evaluate_session(passive_summary, enable_ai_coach=True, client=fake_client)
    assert res.source == "ollama"
    assert res.critique.spread_discipline_score <= 4
    assert res.critique.inventory_control_score <= 5


def test_resolve_coach_backend_four_tier_priority() -> None:
    # Tier 1: Sidebar BYOK overrides Cloud Secrets and Local Ollama
    b1 = resolve_coach_backend(
        api_key="sk-user-key",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        secrets={"LLM_API_KEY": "gsk_secret"},
        ollama_probe=lambda: True,
    )
    assert b1.mode == "byok"
    assert b1.base_url == "https://api.openai.com/v1"
    assert b1.model == "gpt-4o-mini"
    assert b1.is_ollama is False

    # Tier 2: Cloud Secret (st.secrets) overrides Local Ollama when no BYOK given
    b2 = resolve_coach_backend(
        secrets={"LLM_API_KEY": "gsk_club_secret"},
        ollama_probe=lambda: True,
    )
    assert b2.mode == "cloud_secret"
    assert b2.base_url == DEFAULT_CLOUD_BASE_URL
    assert b2.model == DEFAULT_CLOUD_MODEL
    assert b2.is_ollama is False

    # Tier 3: Local Ollama auto-detected when no BYOK or secrets
    b3 = resolve_coach_backend(secrets={}, ollama_probe=lambda: True)
    assert b3.mode == "local_ollama"
    assert b3.model == DEFAULT_OLLAMA_MODEL
    assert b3.is_ollama is True
    assert "Ollama" in b3.display_label

    # Tier 4: Zero-LLM Deterministic Fallback when nothing is available
    b4 = resolve_coach_backend(secrets={}, ollama_probe=lambda: False)
    assert b4.mode == "deterministic"
    assert b4.display_label == DETERMINISTIC_FAST_LABEL
    assert b4.is_ollama is False


def test_cloud_llm_request_omits_ollama_extra_body() -> None:
    summary = _sample_settled_summary()
    captured: Dict[str, Any] = {}
    payload = {
        "spread_discipline_score": 8,
        "inventory_control_score": 8,
        "adverse_selection_diagnosis": (
            f"Traded {summary['total_volume_traded']} lots with {summary['adverse_selection_loss']:.2f} adverse loss."
        ),
        "desk_improvement_tip": "Maintain tight Bayesian tracking after reveals.",
    }

    class CloudCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

    cloud_client = SimpleNamespace(chat=SimpleNamespace(completions=CloudCompletions()))
    res = evaluate_session(
        summary,
        enable_ai_coach=True,
        base_url=DEFAULT_CLOUD_BASE_URL,
        model=DEFAULT_CLOUD_MODEL,
        api_key="gsk_test",
        client=cloud_client,
    )
    assert res.source == "byok"
    assert "extra_body" not in captured
    assert captured["temperature"] == 0.15


def test_deterministic_fast_mode_zero_error_and_slow_bayesian_tip() -> None:
    summary = _sample_settled_summary()
    summary["total_volume_traded"] = 24
    summary["active_rounds_count"] = 8
    summary["passive_quoting_penalty"] = False
    summary["avg_spread_to_sigma"] = 1.1
    summary["avg_mid_error_in_sigma"] = 1.25
    summary["max_abs_inventory"] = 4
    summary["net_inventory"] = 1

    res = evaluate_session(
        summary,
        enable_ai_coach=True,
        secrets={},
        ollama_probe=lambda: False,
    )
    assert res.source == "deterministic_fallback"
    assert res.fallback_reason is None
    assert res.display_label == DETERMINISTIC_FAST_LABEL
    assert "Bayesian" in res.critique.desk_improvement_tip
