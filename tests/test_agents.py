from __future__ import annotations

from pathlib import Path

from agentic_crypto_prediction_system.agents.feedback_agent import FeedbackLearningAgent
from agentic_crypto_prediction_system.agents.risk_agent import RiskManagementAgent
from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.schemas import Asset, Direction, FeedbackMetrics, PredictionOutput


def test_risk_agent_blocks_low_confidence() -> None:
    settings = Settings(DATA_DIR=Path("./tmp_test_data"))
    agent = RiskManagementAgent(settings)
    prediction = PredictionOutput(
        asset=Asset.BTC,
        direction=Direction.UP,
        confidence=0.51,
        ensemble_score=0.51,
        model_probability_up=0.51,
        kronos_probability_up=0.5,
        momentum_probability_up=0.52,
        sentiment_probability_up=0.51,
        explanation="test",
    )
    result = agent.run(Asset.BTC, prediction, market_probability=0.49, current_drawdown=0.0)
    assert result.take_trade is False
    assert result.position_size == 0.0


def test_feedback_agent_adjusts_threshold() -> None:
    metrics = FeedbackMetrics(confidence_threshold=0.55)
    agent = FeedbackLearningAgent()
    update = agent.update(
        metrics,
        was_correct=False,
        pnl=-10.0,
        predicted_direction=Direction.UP,
        actual_direction=Direction.DOWN,
    )
    assert update.reward == -1.0
    assert update.threshold_after > update.threshold_before
    assert update.predicted_direction == Direction.UP
    assert update.actual_direction == Direction.DOWN
