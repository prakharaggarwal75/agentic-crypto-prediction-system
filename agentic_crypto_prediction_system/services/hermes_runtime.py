from __future__ import annotations

from importlib import import_module
import json

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.schemas import Asset, DataResearchOutput, HermesSupervisorOutput


class HermesRuntime:
    """
    Hermes supervisor integration.

    When OpenRouter credentials and Hermes are available, the supervisor uses
    the Hermes agent loop and asks it to spawn dedicated subagents via
    ``delegate_task`` before returning a structured risk/thesis overlay.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _load_ai_agent(self):
        try:
            module = import_module("run_agent")
            return getattr(module, "AIAgent", None)
        except Exception:
            return None

    def run_supervisor(self, asset: Asset, research: DataResearchOutput) -> HermesSupervisorOutput:
        if not self.settings.openrouter_api_key:
            return HermesSupervisorOutput(
                enabled=False,
                summary="Hermes unavailable; using deterministic orchestration fallback.",
                risk_note="No OpenRouter key configured.",
            )

        ai_agent = self._load_ai_agent()
        if ai_agent is None:
            return HermesSupervisorOutput(
                enabled=False,
                summary="Hermes unavailable; using deterministic orchestration fallback.",
                risk_note="Hermes package unavailable.",
            )

        tool_calls: list[str] = []

        def on_tool_start(_tool_id, tool_name, _args) -> None:
            tool_calls.append(str(tool_name))

        context = (
            f"Asset: {asset.value}\n"
            f"5m RSI: {research.indicators['5m'].rsi:.2f}\n"
            f"5m Momentum: {research.indicators['5m'].momentum:.4f}\n"
            f"5m Volatility: {research.indicators['5m'].volatility:.4f}\n"
            f"5m Volume spike: {research.indicators['5m'].volume_spike:.4f}\n"
            f"Sentiment score: {research.sentiment.score:.2f}\n"
            f"Sentiment label: {research.sentiment.label}\n"
            "You are the Hermes supervisor for a crypto trading backend.\n"
            "Before producing the final answer, use delegate_task in batch mode to launch exactly two subagents:\n"
            "1. market_microstructure_analyst\n"
            "2. risk_gatekeeper\n"
            "They must work only from the supplied context.\n"
            "After the delegated results return, answer with strictly valid JSON only.\n"
            'Required keys: "summary", "market_bias", "confidence_adjustment", "risk_note".\n'
            'Allowed market_bias values: "bullish", "bearish", "neutral".\n'
            "confidence_adjustment must be a float between -0.05 and 0.05.\n"
            "Keep summary under 60 words."
        )

        agent = ai_agent(
            model=self.settings.openrouter_model,
            base_url=self.settings.openrouter_base_url,
            api_key=self.settings.openrouter_api_key,
            enabled_toolsets=["delegation"],
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            max_iterations=12,
            tool_start_callback=on_tool_start,
        )

        try:
            response = agent.chat(context).strip()
            parsed = self._parse_response(response)
            return HermesSupervisorOutput(
                enabled=True,
                delegate_used="delegate_task" in tool_calls,
                summary=str(parsed.get("summary", "Hermes supervisor completed.")),
                market_bias=str(parsed.get("market_bias", "neutral")),
                confidence_adjustment=float(parsed.get("confidence_adjustment", 0.0)),
                risk_note=str(parsed.get("risk_note", "")),
            )
        except Exception:
            return HermesSupervisorOutput(
                enabled=False,
                summary="Hermes delegation attempted but failed; local agent outputs used.",
                risk_note="Hermes execution failed; deterministic fallback active.",
            )

    def _parse_response(self, response: str) -> dict[str, object]:
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError:
            start = response.find("{")
            end = response.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    parsed = json.loads(response[start : end + 1])
                except json.JSONDecodeError:
                    parsed = {}
            else:
                parsed = {}

        if not parsed:
            parsed = {
                "summary": response[:180] or "Hermes completed without structured JSON.",
                "market_bias": "neutral",
                "confidence_adjustment": 0.0,
                "risk_note": "Unstructured Hermes response.",
            }

        try:
            parsed["confidence_adjustment"] = max(
                -0.05,
                min(0.05, float(parsed.get("confidence_adjustment", 0.0))),
            )
        except (TypeError, ValueError):
            parsed["confidence_adjustment"] = 0.0

        market_bias = str(parsed.get("market_bias", "neutral")).lower()
        if market_bias not in {"bullish", "bearish", "neutral"}:
            parsed["market_bias"] = "neutral"
        else:
            parsed["market_bias"] = market_bias
        return parsed
