from __future__ import annotations

from typing import Any

import httpx

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.retrying import api_retry
from agentic_crypto_prediction_system.schemas import Asset


class KalshiClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @api_retry()
    def fetch_contracts(self, asset: Asset) -> list[dict[str, Any]]:
        url = f"{self.settings.kalshi_api_url}/markets"
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params={"limit": 20})
                response.raise_for_status()
                data = response.json()
        except Exception:
            return self._mock_contracts(asset)

        markets = data.get("markets", []) if isinstance(data, dict) else []
        if not markets:
            return self._mock_contracts(asset)

        filtered = [m for m in markets if asset.value in str(m.get("title", "")).upper()]
        contracts: list[dict[str, Any]] = []
        for idx, item in enumerate(filtered[:6]):
            yes_ask = float(item.get("yes_ask") or 50.0) / 100
            title = str(item.get("title") or f"{asset.value} move contract {idx + 1}")
            timeframe = 5 if "5" in title else 15
            contracts.append(
                {
                    "asset": asset.value,
                    "market": "Kalshi",
                    "contract_id": str(item.get("ticker") or f"kalshi-{asset.value.lower()}-{idx}"),
                    "contract_label": title,
                    "timeframe_minutes": timeframe,
                    "market_prob": min(max(yes_ask, 0.01), 0.99),
                }
            )
        return contracts or self._mock_contracts(asset)

    def _mock_contracts(self, asset: Asset) -> list[dict[str, Any]]:
        base = 0.49 if asset == Asset.BTC else 0.51
        return [
            {
                "asset": asset.value,
                "market": "Kalshi",
                "contract_id": f"kalshi-{asset.value.lower()}-5m",
                "contract_label": f"{asset.value} up over next 5 minutes",
                "timeframe_minutes": 5,
                "market_prob": base,
            },
            {
                "asset": asset.value,
                "market": "Kalshi",
                "contract_id": f"kalshi-{asset.value.lower()}-15m",
                "contract_label": f"{asset.value} up over next 15 minutes",
                "timeframe_minutes": 15,
                "market_prob": min(base + 0.04, 0.95),
            },
        ]
