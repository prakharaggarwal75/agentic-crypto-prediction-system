from __future__ import annotations

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.schemas import Asset, PredictionOutput, RiskOutput


class RiskManagementAgent:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def run(
        self,
        asset: Asset,
        prediction: PredictionOutput,
        market_probability: float,
        current_drawdown: float,
    ) -> RiskOutput:
        confidence = prediction.confidence
        if confidence < self.settings.confidence_threshold:
            return RiskOutput(
                asset=asset,
                position_size=0.0,
                risk_level="low",
                take_trade=False,
                kelly_fraction=0.0,
                fractional_kelly=self.settings.fractional_kelly,
                max_drawdown_blocked=False,
                reason="Confidence below threshold.",
            )

        if current_drawdown >= self.settings.max_drawdown_limit:
            return RiskOutput(
                asset=asset,
                position_size=0.0,
                risk_level="blocked",
                take_trade=False,
                kelly_fraction=0.0,
                fractional_kelly=self.settings.fractional_kelly,
                max_drawdown_blocked=True,
                reason="Drawdown guardrail active.",
            )

        p = prediction.confidence
        q = 1 - p
        b = max((1 / max(market_probability, 0.01)) - 1, 0.01)
        raw_kelly = max(((b * p) - q) / b, 0.0)
        fractional = raw_kelly * self.settings.fractional_kelly
        position_size = min(self.settings.default_capital * fractional, self.settings.default_capital * 0.2)
        risk_level = "high" if fractional > 0.12 else "medium" if fractional > 0.05 else "low"
        return RiskOutput(
            asset=asset,
            position_size=round(position_size, 2),
            risk_level=risk_level,
            take_trade=position_size > 0,
            kelly_fraction=round(raw_kelly, 4),
            fractional_kelly=round(self.settings.fractional_kelly, 4),
            max_drawdown_blocked=False,
            reason="Kelly sizing approved." if position_size > 0 else "No positive edge after Kelly.",
        )
