from __future__ import annotations

from typing import Any

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.schemas import Asset, SentimentSnapshot

try:
    from apify_client import ApifyClient
except Exception:  # pragma: no cover - import guard for environments without deps
    ApifyClient = None  # type: ignore[assignment]


class ApifyTools:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def fetch_sentiment(self, asset: Asset) -> SentimentSnapshot:
        if not self.settings.apify_api_token or ApifyClient is None:
            return self._mock_sentiment(asset)

        try:
            client = ApifyClient(token=self.settings.apify_api_token)
            actor = client.actor("apidojo/tweet-scraper")
            run_input: dict[str, Any] = {
                "searchTerms": [f"{asset.value} price"],
                "maxItems": 10,
            }
            run = actor.call(run_input=run_input)
            if not run or not getattr(run, "default_dataset_id", None):
                return self._mock_sentiment(asset)

            dataset = client.dataset(run.default_dataset_id)
            items = dataset.list_items().items
            texts = [str(item.get("full_text") or item.get("text") or "") for item in items]
            return self._score_texts(asset, texts)
        except Exception:
            return self._mock_sentiment(asset)

    def _score_texts(self, asset: Asset, texts: list[str]) -> SentimentSnapshot:
        positive_words = {"breakout", "bull", "surge", "beat", "rally"}
        negative_words = {"dump", "bear", "selloff", "miss", "crash"}
        score = 0.0
        headlines: list[str] = []
        for text in texts:
            lowered = text.lower()
            score += sum(word in lowered for word in positive_words) * 0.15
            score -= sum(word in lowered for word in negative_words) * 0.15
            if text:
                headlines.append(text[:120])
        score = max(min(score, 1.0), -1.0)
        label = "bullish" if score > 0.1 else "bearish" if score < -0.1 else "neutral"
        return SentimentSnapshot(
            score=score,
            label=label,
            source_count=len(texts),
            headlines=headlines[:5],
        )

    def _mock_sentiment(self, asset: Asset) -> SentimentSnapshot:
        score = 0.12 if asset == Asset.BTC else 0.04
        label = "bullish" if score > 0.1 else "neutral"
        return SentimentSnapshot(
            score=score,
            label=label,
            source_count=3,
            headlines=[
                f"{asset.value} derivative traders lean cautiously long",
                f"{asset.value} order book shows short-term bid support",
            ],
        )
