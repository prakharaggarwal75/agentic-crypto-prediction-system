from __future__ import annotations

from pprint import pprint

from agentic_crypto_prediction_system.schemas import Asset
from agentic_crypto_prediction_system.services.orchestrator import get_orchestrator


def main() -> None:
    orchestrator = get_orchestrator()
    for asset in (Asset.BTC, Asset.ETH):
        result = orchestrator.run_pipeline(asset)
        pprint(
            {
                "asset": result.asset.value,
                "direction": result.prediction.direction.value,
                "confidence": result.prediction.confidence,
                "kelly_size": result.risk.position_size,
                "best_market": (
                    result.market.ranked_contracts[0].market
                    if result.market.ranked_contracts
                    else None
                ),
                "edge": (
                    result.market.ranked_contracts[0].edge
                    if result.market.ranked_contracts
                    else None
                ),
                "feedback_threshold": result.feedback.threshold_after,
            }
        )


if __name__ == "__main__":
    main()
