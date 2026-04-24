from __future__ import annotations

from pathlib import Path

import orjson

from agentic_crypto_prediction_system.schemas import FeedbackMetrics, PaperTrade


class StateStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "runtime_state.json"
        if not self.path.exists():
            self.save(FeedbackMetrics(), [], [])

    def load(self) -> tuple[FeedbackMetrics, list[PaperTrade], list[PaperTrade]]:
        payload = orjson.loads(self.path.read_bytes())
        metrics = FeedbackMetrics.model_validate(payload["metrics"])
        open_trades = [PaperTrade.model_validate(item) for item in payload["open_trades"]]
        history = [PaperTrade.model_validate(item) for item in payload["trade_history"]]
        return metrics, open_trades, history

    def save(
        self,
        metrics: FeedbackMetrics,
        open_trades: list[PaperTrade],
        trade_history: list[PaperTrade],
    ) -> None:
        payload = {
            "metrics": metrics.model_dump(mode="json"),
            "open_trades": [trade.model_dump(mode="json") for trade in open_trades],
            "trade_history": [trade.model_dump(mode="json") for trade in trade_history[-100:]],
        }
        self.path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
