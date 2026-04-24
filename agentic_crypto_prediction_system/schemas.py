from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Asset(str, Enum):
    BTC = "BTC"
    ETH = "ETH"


class Direction(str, Enum):
    UP = "UP"
    DOWN = "DOWN"


class TradeSignal(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class OHLCVBar(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class IndicatorSet(BaseModel):
    rsi: float
    macd: float
    macd_signal: float
    volatility: float
    momentum: float
    volume_spike: float


class SentimentSnapshot(BaseModel):
    score: float = 0.0
    label: str = "neutral"
    source_count: int = 0
    headlines: list[str] = Field(default_factory=list)


class DataResearchOutput(BaseModel):
    asset: Asset
    timeframe_bars: dict[str, list[OHLCVBar]]
    indicators: dict[str, IndicatorSet]
    sentiment: SentimentSnapshot
    source: str
    generated_at: datetime = Field(default_factory=utc_now)


class MarketContract(BaseModel):
    asset: Asset
    market: str
    contract_id: str
    contract_label: str
    timeframe_minutes: int
    market_prob: float
    model_prob: float = 0.0
    edge: float = 0.0
    trade_signal: TradeSignal = TradeSignal.HOLD
    implied_probability: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)


class MarketDiscoveryOutput(BaseModel):
    asset: Asset
    contracts: list[MarketContract]
    arbitrage_summary: dict[str, float | str]
    ranked_contracts: list[MarketContract]
    generated_at: datetime = Field(default_factory=utc_now)


class PredictionOutput(BaseModel):
    asset: Asset
    direction: Direction
    confidence: float
    ensemble_score: float
    model_probability_up: float
    kronos_probability_up: float
    momentum_probability_up: float
    sentiment_probability_up: float
    explanation: str
    generated_at: datetime = Field(default_factory=utc_now)


class HermesSupervisorOutput(BaseModel):
    enabled: bool
    delegate_used: bool = False
    summary: str
    market_bias: str = "neutral"
    confidence_adjustment: float = 0.0
    risk_note: str = ""
    generated_at: datetime = Field(default_factory=utc_now)


class RiskOutput(BaseModel):
    asset: Asset
    position_size: float
    risk_level: str
    take_trade: bool
    kelly_fraction: float
    fractional_kelly: float
    max_drawdown_blocked: bool
    reason: str
    generated_at: datetime = Field(default_factory=utc_now)


class PaperTrade(BaseModel):
    trade_id: str
    asset: Asset
    direction: Direction
    size_usd: float
    entry_price: float
    exit_price: float | None = None
    pnl: float = 0.0
    status: str = "OPEN"
    opened_at: datetime = Field(default_factory=utc_now)
    closed_at: datetime | None = None
    notes: str = ""


class FeedbackMetrics(BaseModel):
    total_predictions: int = 0
    correct_predictions: int = 0
    accuracy: float = 0.0
    cumulative_pnl: float = 0.0
    peak_equity: float = 0.0
    current_drawdown: float = 0.0
    confidence_threshold: float = 0.55
    last_updated: datetime = Field(default_factory=utc_now)


class FeedbackUpdate(BaseModel):
    reward: float
    threshold_before: float
    threshold_after: float
    actual_direction: Direction | None = None
    predicted_direction: Direction | None = None
    metrics: FeedbackMetrics
    generated_at: datetime = Field(default_factory=utc_now)


class PipelineResult(BaseModel):
    asset: Asset
    market: MarketDiscoveryOutput
    research: DataResearchOutput
    prediction: PredictionOutput
    risk: RiskOutput
    paper_trade: PaperTrade
    feedback: FeedbackUpdate
    generated_at: datetime = Field(default_factory=utc_now)


class MetricsResponse(BaseModel):
    metrics: FeedbackMetrics
    open_trades: list[PaperTrade]
    trade_history: list[PaperTrade]


class PaperTradeRequest(BaseModel):
    asset: Asset
    direction: Direction
    size_usd: float
    entry_price: float
    exit_price: float | None = None
    actual_direction: Direction | None = None


class SignalSnapshot(BaseModel):
    asset: Asset
    prediction: PredictionOutput
    risk: RiskOutput
    best_contract: MarketContract | None = None
    paper_trade: PaperTrade | None = None
