from __future__ import annotations

from agentic_crypto_prediction_system.agents.data_agent import DataResearchAgent
from agentic_crypto_prediction_system.agents.feedback_agent import FeedbackLearningAgent
from agentic_crypto_prediction_system.agents.market_agent import MarketDiscoveryAgent
from agentic_crypto_prediction_system.agents.prediction_agent import PredictionAgent
from agentic_crypto_prediction_system.agents.risk_agent import RiskManagementAgent
from agentic_crypto_prediction_system.config import Settings, get_settings
from agentic_crypto_prediction_system.logging import configure_logging
from agentic_crypto_prediction_system.models.kronos_wrapper import KronosWrapper
from agentic_crypto_prediction_system.schemas import (
    Asset,
    Direction,
    FeedbackMetrics,
    HermesSupervisorOutput,
    MetricsResponse,
    PaperTradeRequest,
    PipelineResult,
    SignalSnapshot,
)
from agentic_crypto_prediction_system.services.hermes_runtime import HermesRuntime
from agentic_crypto_prediction_system.services.paper_trading import PaperTradingService
from agentic_crypto_prediction_system.services.state_store import StateStore
from agentic_crypto_prediction_system.tools.apify_tools import ApifyTools
from agentic_crypto_prediction_system.tools.kalshi_client import KalshiClient
from agentic_crypto_prediction_system.tools.polymarket_client import PolymarketClient


class SupervisorOrchestrator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)
        self.store = StateStore(self.settings.data_dir)
        self.metrics, self.open_trades, self.trade_history = self.store.load()

        self.data_agent = DataResearchAgent(self.settings, ApifyTools(self.settings))
        self.prediction_agent = PredictionAgent(KronosWrapper())
        self.market_agent = MarketDiscoveryAgent(
            PolymarketClient(self.settings),
            KalshiClient(self.settings),
        )
        self.risk_agent = RiskManagementAgent(self.settings)
        self.feedback_agent = FeedbackLearningAgent()
        self.paper_trading_service = PaperTradingService()
        self.hermes_runtime = HermesRuntime(self.settings)
        self.latest_signals: dict[Asset, SignalSnapshot] = {}

    def run_pipeline(self, asset: Asset) -> PipelineResult:
        research = self.data_agent.run(asset)
        hermes = self.hermes_runtime.run_supervisor(asset, research)
        prediction = self.prediction_agent.run(asset, research)
        prediction = self.prediction_agent.apply_confidence_adjustment(
            prediction,
            hermes.confidence_adjustment,
            self._format_hermes_note(hermes),
        )
        market = self.market_agent.run(asset, prediction)
        best_contract = market.ranked_contracts[0] if market.ranked_contracts else None
        market_prob = best_contract.market_prob if best_contract else 0.5
        risk = self.risk_agent.run(
            asset=asset,
            prediction=prediction,
            market_probability=market_prob,
            current_drawdown=self.metrics.current_drawdown,
        )
        evaluation_prediction, actual_direction, entry_price, exit_price = self._evaluate_latest_completed_move(
            asset,
            research,
            hermes,
        )
        paper_trade = self.paper_trading_service.open_trade(
            asset=asset,
            direction=evaluation_prediction.direction,
            size_usd=risk.position_size,
            entry_price=entry_price,
            confidence=evaluation_prediction.confidence,
        )
        paper_trade.notes = "Walk-forward paper trade on the latest completed 5m candle."
        paper_trade = self.paper_trading_service.settle_trade(
            paper_trade,
            exit_price,
            actual_direction=actual_direction,
        )
        was_correct = evaluation_prediction.direction == actual_direction
        feedback = self.feedback_agent.update(
            self.metrics,
            was_correct,
            paper_trade.pnl,
            predicted_direction=evaluation_prediction.direction,
            actual_direction=actual_direction,
        )

        self.trade_history.append(paper_trade)
        self.latest_signals[asset] = SignalSnapshot(
            asset=asset,
            prediction=prediction,
            risk=risk,
            best_contract=best_contract,
            paper_trade=paper_trade,
        )
        self.store.save(self.metrics, self.open_trades, self.trade_history)
        return PipelineResult(
            asset=asset,
            market=market,
            research=research,
            prediction=prediction,
            risk=risk,
            paper_trade=paper_trade,
            feedback=feedback,
        )

    def get_markets(self) -> dict[str, object]:
        return {
            asset.value: self.market_agent.run(asset).model_dump(mode="json")
            for asset in Asset
        }

    def get_signals(self) -> list[SignalSnapshot]:
        if not self.latest_signals:
            for asset in Asset:
                self.run_pipeline(asset)
        return list(self.latest_signals.values())

    def submit_paper_trade(self, request: PaperTradeRequest):
        trade = self.paper_trading_service.from_request(request)
        if trade.status == "CLOSED":
            self.trade_history.append(trade)
            was_correct = trade.pnl >= 0
            self.feedback_agent.update(self.metrics, was_correct, trade.pnl)
        else:
            self.open_trades.append(trade)
        self.store.save(self.metrics, self.open_trades, self.trade_history)
        return trade

    def get_metrics(self) -> MetricsResponse:
        self.store.save(self.metrics, self.open_trades, self.trade_history)
        return MetricsResponse(
            metrics=self.metrics,
            open_trades=self.open_trades,
            trade_history=self.trade_history[-25:],
        )

    def _evaluate_latest_completed_move(
        self,
        asset: Asset,
        research,
        hermes: HermesSupervisorOutput,
    ):
        trimmed_bars = {
            interval: bars[:-1] if len(bars) > 2 else bars
            for interval, bars in research.timeframe_bars.items()
        }
        historical_research = self.data_agent.build_output(
            asset=asset,
            timeframe_bars=trimmed_bars,
            sentiment=research.sentiment,
            source=f"{research.source}+walk_forward",
        )
        evaluation_prediction = self.prediction_agent.run(asset, historical_research)
        evaluation_prediction = self.prediction_agent.apply_confidence_adjustment(
            evaluation_prediction,
            hermes.confidence_adjustment,
            self._format_hermes_note(hermes),
        )
        latest_five_minute_bars = research.timeframe_bars["5m"]
        previous_close = latest_five_minute_bars[-2].close
        latest_close = latest_five_minute_bars[-1].close
        actual_direction = Direction.UP if latest_close >= previous_close else Direction.DOWN
        return evaluation_prediction, actual_direction, previous_close, latest_close

    def _format_hermes_note(self, hermes: HermesSupervisorOutput) -> str:
        return (
            f"Hermes supervisor={hermes.summary} "
            f"delegate_used={hermes.delegate_used} "
            f"market_bias={hermes.market_bias} "
            f"risk_note={hermes.risk_note}"
        )


_orchestrator: SupervisorOrchestrator | None = None


def get_orchestrator() -> SupervisorOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = SupervisorOrchestrator()
    return _orchestrator
