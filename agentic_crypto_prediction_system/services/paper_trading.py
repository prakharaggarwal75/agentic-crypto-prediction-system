from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from agentic_crypto_prediction_system.schemas import Asset, Direction, PaperTrade, PaperTradeRequest


class PaperTradingService:
    def open_trade(
        self,
        asset: Asset,
        direction: Direction,
        size_usd: float,
        entry_price: float,
        confidence: float,
    ) -> PaperTrade:
        return PaperTrade(
            trade_id=str(uuid4()),
            asset=asset,
            direction=direction,
            size_usd=round(size_usd, 2),
            entry_price=entry_price,
            notes=f"Auto-opened from signal confidence {confidence:.2f}",
        )

    def settle_trade(
        self,
        trade: PaperTrade,
        exit_price: float,
        actual_direction: Direction | None = None,
    ) -> PaperTrade:
        move = (exit_price - trade.entry_price) / max(trade.entry_price, 1.0)
        directional_return = move if trade.direction == Direction.UP else -move
        trade.exit_price = exit_price
        trade.pnl = round(trade.size_usd * directional_return, 2)
        trade.status = "CLOSED"
        trade.closed_at = datetime.now(tz=UTC)
        trade.notes = (
            f"{trade.notes} | settled_direction={actual_direction or trade.direction.value}"
        )
        return trade

    def from_request(self, request: PaperTradeRequest) -> PaperTrade:
        trade = PaperTrade(
            trade_id=str(uuid4()),
            asset=request.asset,
            direction=request.direction,
            size_usd=request.size_usd,
            entry_price=request.entry_price,
            notes="Manual paper trade request",
        )
        if request.exit_price is not None:
            trade = self.settle_trade(trade, request.exit_price, request.actual_direction)
        return trade
