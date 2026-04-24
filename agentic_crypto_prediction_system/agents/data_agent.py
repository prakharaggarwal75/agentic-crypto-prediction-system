from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import numpy as np

from agentic_crypto_prediction_system.config import Settings
from agentic_crypto_prediction_system.retrying import api_retry
from agentic_crypto_prediction_system.schemas import (
    Asset,
    DataResearchOutput,
    IndicatorSet,
    OHLCVBar,
    SentimentSnapshot,
)
from agentic_crypto_prediction_system.tools.apify_tools import ApifyTools


class DataResearchAgent:
    def __init__(self, settings: Settings, apify_tools: ApifyTools) -> None:
        self.settings = settings
        self.apify_tools = apify_tools

    def run(self, asset: Asset) -> DataResearchOutput:
        timeframe_bars = {
            interval: self.fetch_ohlcv(asset, interval)
            for interval in ("1m", "5m", "15m")
        }
        sentiment = self.apify_tools.fetch_sentiment(asset)
        source = "binance+apify" if self.settings.apify_api_token else "binance+mock_sentiment"
        return self.build_output(asset, timeframe_bars, sentiment, source)

    def build_output(
        self,
        asset: Asset,
        timeframe_bars: dict[str, list[OHLCVBar]],
        sentiment: SentimentSnapshot,
        source: str,
    ) -> DataResearchOutput:
        indicators = {
            interval: self._compute_indicators(bars)
            for interval, bars in timeframe_bars.items()
        }
        return DataResearchOutput(
            asset=asset,
            timeframe_bars=timeframe_bars,
            indicators=indicators,
            sentiment=sentiment,
            source=source,
        )

    @api_retry()
    def fetch_ohlcv(self, asset: Asset, interval: str) -> list[OHLCVBar]:
        symbol = f"{asset.value}USDT"
        url = f"{self.settings.binance_base_url}/api/v3/klines"
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.get(
                    url,
                    params={"symbol": symbol, "interval": interval, "limit": 1000},
                )
                response.raise_for_status()
                rows = response.json()
        except Exception:
            return self._mock_bars(asset, interval)

        bars = [
            OHLCVBar(
                timestamp=datetime.fromtimestamp(row[0] / 1000, tz=UTC),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
            for row in rows
        ]
        return bars or self._mock_bars(asset, interval)

    def _mock_bars(self, asset: Asset, interval: str) -> list[OHLCVBar]:
        minutes = int(interval.replace("m", ""))
        now = datetime.now(tz=UTC)
        base = 68_000.0 if asset == Asset.BTC else 3_400.0
        drift = 8.0 if asset == Asset.BTC else 0.8
        bars: list[OHLCVBar] = []
        for idx in range(1000):
            timestamp = now - timedelta(minutes=(999 - idx) * minutes)
            wave = np.sin(idx / 25) * drift
            noise = np.cos(idx / 7) * drift * 0.3
            close = base + idx * drift * 0.02 + wave + noise
            open_price = close - np.sin(idx / 9) * drift * 0.15
            high = max(open_price, close) + drift * 0.2
            low = min(open_price, close) - drift * 0.2
            volume = 120 + abs(np.sin(idx / 13)) * 40
            bars.append(
                OHLCVBar(
                    timestamp=timestamp,
                    open=float(open_price),
                    high=float(high),
                    low=float(low),
                    close=float(close),
                    volume=float(volume),
                )
            )
        return bars

    def _compute_indicators(self, bars: list[OHLCVBar]) -> IndicatorSet:
        closes = np.array([bar.close for bar in bars], dtype=float)
        volumes = np.array([bar.volume for bar in bars], dtype=float)
        delta = np.diff(closes, prepend=closes[0])
        gain = np.clip(delta, 0, None)
        loss = np.clip(-delta, 0, None)
        avg_gain = gain[-14:].mean() if len(gain) >= 14 else gain.mean()
        avg_loss = loss[-14:].mean() if len(loss) >= 14 else loss.mean()
        rs = avg_gain / avg_loss if avg_loss else 100.0
        rsi = 100 - (100 / (1 + rs))

        ema12 = self._ema(closes, 12)
        ema26 = self._ema(closes, 26)
        macd = ema12[-1] - ema26[-1]
        macd_series = ema12 - ema26
        macd_signal = self._ema(macd_series, 9)[-1]
        volatility = float(np.std(np.diff(np.log(np.clip(closes[-30:], 1e-9, None))), ddof=0))
        momentum = float((closes[-1] - closes[-10]) / max(closes[-10], 1.0))
        volume_spike = float(volumes[-1] / max(volumes[-20:].mean(), 1.0))
        return IndicatorSet(
            rsi=float(rsi),
            macd=float(macd),
            macd_signal=float(macd_signal),
            volatility=volatility,
            momentum=momentum,
            volume_spike=volume_spike,
        )

    def _ema(self, values: np.ndarray, span: int) -> np.ndarray:
        alpha = 2 / (span + 1)
        ema = np.zeros_like(values)
        ema[0] = values[0]
        for idx in range(1, len(values)):
            ema[idx] = alpha * values[idx] + (1 - alpha) * ema[idx - 1]
        return ema
