from __future__ import annotations

import pandas as pd
import streamlit as st

from agentic_crypto_prediction_system.schemas import Asset
from agentic_crypto_prediction_system.services.orchestrator import get_orchestrator

st.set_page_config(page_title="Agentic Crypto Dashboard", layout="wide")
st.title("Agentic Crypto Prediction and Risk Management System")
st.caption("Hedge-fund style MVP dashboard for BTC and ETH short-horizon signals.")

orchestrator = get_orchestrator()

col1, col2 = st.columns([2, 1])
with col1:
    asset = st.selectbox("Asset", [asset.value for asset in Asset], index=0)
with col2:
    if st.button("Refresh Pipeline", use_container_width=True):
        orchestrator.run_pipeline(Asset(asset))

signal_rows = []
for snapshot in orchestrator.get_signals():
    signal_rows.append(
        {
            "asset": snapshot.asset.value,
            "direction": snapshot.prediction.direction.value,
            "confidence": snapshot.prediction.confidence,
            "ensemble_score": snapshot.prediction.ensemble_score,
            "kelly_size": snapshot.risk.position_size,
            "take_trade": snapshot.risk.take_trade,
            "best_market": snapshot.best_contract.market if snapshot.best_contract else "n/a",
            "edge": round(snapshot.best_contract.edge, 4) if snapshot.best_contract else 0.0,
        }
    )
signals_df = pd.DataFrame(signal_rows)
st.subheader("Live Signals")
st.dataframe(signals_df, use_container_width=True)

metrics = orchestrator.get_metrics()
metric_cols = st.columns(4)
metric_cols[0].metric("Accuracy", f"{metrics.metrics.accuracy:.2%}")
metric_cols[1].metric("Cumulative PnL", f"${metrics.metrics.cumulative_pnl:,.2f}")
metric_cols[2].metric("Drawdown", f"{metrics.metrics.current_drawdown:.2%}")
metric_cols[3].metric("Threshold", f"{metrics.metrics.confidence_threshold:.2f}")

history_df = pd.DataFrame([trade.model_dump(mode="json") for trade in metrics.trade_history])
st.subheader("Trade History")
st.dataframe(history_df, use_container_width=True)
