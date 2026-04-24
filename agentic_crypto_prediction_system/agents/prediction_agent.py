from __future__ import annotations

from agentic_crypto_prediction_system.models.kronos_wrapper import KronosWrapper
from agentic_crypto_prediction_system.schemas import Asset, DataResearchOutput, Direction, PredictionOutput


class PredictionAgent:
    def __init__(self, kronos_wrapper: KronosWrapper) -> None:
        self.kronos_wrapper = kronos_wrapper

    def run(self, asset: Asset, research: DataResearchOutput) -> PredictionOutput:
        bars = [bar.model_dump(mode="json") for bar in research.timeframe_bars["5m"]]
        kronos = self.kronos_wrapper.predict_next_move(bars)

        momentum_indicator = research.indicators["5m"]
        sentiment = research.sentiment

        momentum_probability = min(max(0.5 + momentum_indicator.momentum * 6, 0.05), 0.95)
        sentiment_probability = min(max(0.5 + sentiment.score * 0.25, 0.05), 0.95)

        ensemble_score = (
            kronos.probability_up * 0.60
            + momentum_probability * 0.20
            + sentiment_probability * 0.20
        )
        direction = Direction.UP if ensemble_score >= 0.5 else Direction.DOWN
        confidence = ensemble_score if direction == Direction.UP else 1 - ensemble_score

        return PredictionOutput(
            asset=asset,
            direction=direction,
            confidence=round(float(confidence), 4),
            ensemble_score=round(float(ensemble_score), 4),
            model_probability_up=round(float(ensemble_score), 4),
            kronos_probability_up=round(float(kronos.probability_up), 4),
            momentum_probability_up=round(float(momentum_probability), 4),
            sentiment_probability_up=round(float(sentiment_probability), 4),
            explanation=(
                f"Kronos source={kronos.source}; 5m momentum={momentum_indicator.momentum:.4f}; "
                f"sentiment={sentiment.score:.2f}."
            ),
        )

    def apply_confidence_adjustment(
        self,
        prediction: PredictionOutput,
        confidence_adjustment: float,
        note: str,
    ) -> PredictionOutput:
        adjusted_score = min(max(prediction.ensemble_score + confidence_adjustment, 0.01), 0.99)
        direction = Direction.UP if adjusted_score >= 0.5 else Direction.DOWN
        confidence = adjusted_score if direction == Direction.UP else 1 - adjusted_score
        return prediction.model_copy(
            update={
                "direction": direction,
                "ensemble_score": round(float(adjusted_score), 4),
                "model_probability_up": round(float(adjusted_score), 4),
                "confidence": round(float(confidence), 4),
                "explanation": f"{prediction.explanation} {note}".strip(),
            }
        )
