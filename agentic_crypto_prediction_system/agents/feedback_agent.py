from __future__ import annotations

from agentic_crypto_prediction_system.schemas import Direction, FeedbackMetrics, FeedbackUpdate


class FeedbackLearningAgent:
    """
    Hermes-style self-improvement hook.

    In a full Hermes deployment this is where the persistent agent learning loop
    would refine prompts, skills, and memory from prior outcomes. For the MVP,
    we keep the same closed-loop idea in deterministic code so the service can
    run inside a stateless backend and still adapt thresholds over time.
    """

    def update(
        self,
        metrics: FeedbackMetrics,
        was_correct: bool,
        pnl: float,
        predicted_direction: Direction | None = None,
        actual_direction: Direction | None = None,
    ) -> FeedbackUpdate:
        threshold_before = metrics.confidence_threshold
        metrics.total_predictions += 1
        metrics.correct_predictions += 1 if was_correct else 0
        metrics.cumulative_pnl += pnl
        metrics.accuracy = (
            metrics.correct_predictions / metrics.total_predictions
            if metrics.total_predictions
            else 0.0
        )
        equity = metrics.cumulative_pnl
        metrics.peak_equity = max(metrics.peak_equity, equity)
        if metrics.peak_equity > 0:
            metrics.current_drawdown = max(
                0.0,
                (metrics.peak_equity - equity) / metrics.peak_equity,
            )
        reward = 1.0 if was_correct else -1.0
        if was_correct and metrics.accuracy > 0.56:
            metrics.confidence_threshold = max(0.50, metrics.confidence_threshold - 0.01)
        elif not was_correct:
            metrics.confidence_threshold = min(0.70, metrics.confidence_threshold + 0.01)
        return FeedbackUpdate(
            reward=reward,
            threshold_before=round(threshold_before, 4),
            threshold_after=round(metrics.confidence_threshold, 4),
            predicted_direction=predicted_direction,
            actual_direction=actual_direction,
            metrics=metrics,
        )
