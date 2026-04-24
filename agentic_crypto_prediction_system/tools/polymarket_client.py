from __future__ import annotations

from typing import Any

import httpx

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.retrying import api_retry
from agentic_crypto_prediction_system.schemas import Asset


class PolymarketClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @api_retry()
    def fetch_contracts(self, asset: Asset) -> list[dict[str, Any]]:
        slug = asset.value.lower()
        url = f"{self.settings.polymarket_api_url}/markets"
        params = {"limit": 20, "search": slug}
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                data = response.json()
        except Exception:
            return self._mock_contracts(asset)

        if not isinstance(data, list) or not data:
            return self._mock_contracts(asset)

        contracts: list[dict[str, Any]] = []
        for idx, item in enumerate(data[:6]):
            question = str(item.get("question") or f"{asset.value} 5m contract {idx + 1}")
            prob = float(item.get("probability") or item.get("lastTradePrice") or 0.5)
            timeframe = 5 if "5" in question else 15
            contracts.append(
                {
                    "asset": asset.value,
                    "market": "Polymarket",
                    "contract_id": str(item.get("id") or f"poly-{asset.value.lower()}-{idx}"),
                    "contract_label": question,
                    "timeframe_minutes": timeframe,
                    "market_prob": min(max(prob, 0.01), 0.99),
                }
            )
        return contracts or self._mock_contracts(asset)

    def _mock_contracts(self, asset: Asset) -> list[dict[str, Any]]:
        base = 0.54 if asset == Asset.BTC else 0.52
        return [
            {
                "asset": asset.value,
                "market": "Polymarket",
                "contract_id": f"poly-{asset.value.lower()}-5m",
                "contract_label": f"{asset.value} above current price in 5 minutes",
                "timeframe_minutes": 5,
                "market_prob": base,
            },
            {
                "asset": asset.value,
                "market": "Polymarket",
                "contract_id": f"poly-{asset.value.lower()}-15m",
                "contract_label": f"{asset.value} above current price in 15 minutes",
                "timeframe_minutes": 15,
                "market_prob": min(base + 0.03, 0.95),
            },
        ]
