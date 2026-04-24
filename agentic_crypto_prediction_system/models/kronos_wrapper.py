from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class KronosForecast:
    probability_up: float
    direction: str
    source: str


class KronosWrapper:
    """
    Thin wrapper around Kronos inference.

    The production path is:
    1. install Kronos from its source repository,
    2. load a Hugging Face checkpoint,
    3. forecast the next bar from 5m OHLCV history.

    This MVP keeps a deterministic fallback so the project remains runnable
    even when Kronos weights are unavailable during evaluation.
    """

    def __init__(self) -> None:
        self._predictor = None
        self._source = "fallback"
        self._try_init_kronos()

    def _try_init_kronos(self) -> None:
        try:
            from model import Kronos, KronosPredictor, KronosTokenizer  # type: ignore

            tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
            model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
            self._predictor = KronosPredictor(model, tokenizer, max_context=512)
            self._source = "kronos"
        except Exception:
            self._predictor = None
            self._source = "fallback"

    def predict_next_move(self, bars: list[dict[str, float | str]]) -> KronosForecast:
        frame = pd.DataFrame(bars)
        if frame.empty:
            return KronosForecast(probability_up=0.5, direction="UP", source=self._source)

        for column in ("open", "high", "low", "close", "volume"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna().reset_index(drop=True)

        if self._predictor is not None and len(frame) >= 20:
            try:
                input_df = frame[["open", "high", "low", "close", "volume"]].copy()
                input_df["amount"] = input_df["close"] * input_df["volume"]
                timestamps = pd.to_datetime(frame["timestamp"])
                last_ts = timestamps.iloc[-1]
                future_ts = pd.Series([last_ts + pd.Timedelta(minutes=5)])
                pred_df = self._predictor.predict(
                    df=input_df,
                    x_timestamp=timestamps,
                    y_timestamp=future_ts,
                    pred_len=1,
                    sample_count=1,
                    T=0.8,
                    top_p=0.9,
                )
                future_close = float(pred_df.iloc[0]["close"])
                last_close = float(frame.iloc[-1]["close"])
                probability_up = 0.5 + max(min((future_close - last_close) / max(last_close, 1.0) * 20, 0.45), -0.45)
                direction = "UP" if future_close >= last_close else "DOWN"
                return KronosForecast(probability_up=probability_up, direction=direction, source=self._source)
            except Exception:
                pass

        last_close = float(frame.iloc[-1]["close"])
        mean_close = float(frame["close"].tail(20).mean())
        momentum = (last_close - mean_close) / max(mean_close, 1.0)
        volatility = float(frame["close"].pct_change().tail(20).std(ddof=0) or 0.0)
        probability_up = 0.5 + max(min(momentum * 8 - volatility * 1.5, 0.4), -0.4)
        direction = "UP" if probability_up >= 0.5 else "DOWN"
        return KronosForecast(
            probability_up=max(min(probability_up, 0.95), 0.05),
            direction=direction,
            source=self._source,
        )
