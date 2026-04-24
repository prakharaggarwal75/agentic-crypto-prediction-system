from __future__ import annotations

from agentic_crypto_prediction_system.schemas import (
    Asset,
    MarketContract,
    MarketDiscoveryOutput,
    PredictionOutput,
    TradeSignal,
)
from agentic_crypto_prediction_system.tools.kalshi_client import KalshiClient
from agentic_crypto_prediction_system.tools.polymarket_client import PolymarketClient


class MarketDiscoveryAgent:
    def __init__(
        self,
        polymarket_client: PolymarketClient,
        kalshi_client: KalshiClient,
    ) -> None:
        self.polymarket_client = polymarket_client
        self.kalshi_client = kalshi_client

    def run(self, asset: Asset, prediction: PredictionOutput | None = None) -> MarketDiscoveryOutput:
        raw_contracts = self.polymarket_client.fetch_contracts(asset) + self.kalshi_client.fetch_contracts(asset)
        model_prob = prediction.model_probability_up if prediction else 0.5
        contracts: list[MarketContract] = []
        for contract in raw_contracts:
            edge = model_prob - float(contract["market_prob"])
            trade_signal = TradeSignal.HOLD
            if edge > 0.03:
                trade_signal = TradeSignal.BUY
            elif edge < -0.03:
                trade_signal = TradeSignal.SELL
            contracts.append(
                MarketContract(
                    asset=asset,
                    market=str(contract["market"]),
                    contract_id=str(contract["contract_id"]),
                    contract_label=str(contract["contract_label"]),
                    timeframe_minutes=int(contract["timeframe_minutes"]),
                    market_prob=float(contract["market_prob"]),
                    model_prob=model_prob,
                    edge=edge,
                    trade_signal=trade_signal,
                    implied_probability=float(contract["market_prob"]),
                    extra={
                        "expected_value": edge * 100,
                    },
                )
            )

        ranked = sorted(contracts, key=lambda item: abs(item.edge), reverse=True)
        arbitrage_summary = self._multi_timeframe_arbitrage(ranked)
        return MarketDiscoveryOutput(
            asset=asset,
            contracts=contracts,
            arbitrage_summary=arbitrage_summary,
            ranked_contracts=ranked,
        )

    def _multi_timeframe_arbitrage(self, contracts: list[MarketContract]) -> dict[str, float | str]:
        five_min = [c for c in contracts if c.timeframe_minutes == 5]
        fifteen_min = [c for c in contracts if c.timeframe_minutes == 15]
        if not five_min or not fifteen_min:
            return {"status": "insufficient_data", "spread": 0.0}

        synthetic_prob = sum(contract.market_prob for contract in five_min[:3]) / min(len(five_min[:3]), 3)
        long_prob = fifteen_min[0].market_prob
        spread = synthetic_prob - long_prob
        status = "arb_open" if abs(spread) > 0.04 else "aligned"
        return {
            "status": status,
            "synthetic_5m_prob": round(synthetic_prob, 4),
            "fifteen_min_prob": round(long_prob, 4),
            "spread": round(spread, 4),
        }
