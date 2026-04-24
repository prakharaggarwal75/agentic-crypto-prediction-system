from __future__ import annotations

from fastapi import FastAPI

from agentic_crypto_prediction_system.schemas import Asset, PaperTradeRequest
from agentic_crypto_prediction_system.services.orchestrator import get_orchestrator

app = FastAPI(title="Agentic Crypto Prediction and Risk Management System")


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/markets")
def markets():
    return get_orchestrator().get_markets()


@app.get("/signals")
def signals():
    return [signal.model_dump(mode="json") for signal in get_orchestrator().get_signals()]


@app.post("/predict/{asset}")
def predict(asset: Asset):
    return get_orchestrator().run_pipeline(asset).model_dump(mode="json")


@app.post("/papertrade")
def papertrade(request: PaperTradeRequest):
    return get_orchestrator().submit_paper_trade(request).model_dump(mode="json")


@app.get("/metrics")
def metrics():
    return get_orchestrator().get_metrics().model_dump(mode="json")
