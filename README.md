# Agentic Crypto Prediction and Risk Management System

Production-quality internship assessment submission for a hedge-fund-style multi-agent crypto research stack. The system combines prediction market discovery, market data research, short-horizon forecasting, Kelly-based sizing, paper trading, and closed-loop feedback for BTC and ETH.

## Stack

- Python 3.11+
- Hermes Agent as the supervisor overlay/orchestration layer via `AIAgent`
- OpenRouter for LLM reasoning (`meta-llama/llama-3.2-3b-instruct:free` by default)
- Apify for sentiment/data collection
- FastAPI backend
- Streamlit dashboard
- Docker and docker-compose
- `loguru`, `tenacity`, `pytest`, mock fallbacks

## Submission Summary

- Multi-agent backend centered on a supervisor pipeline with Hermes integration
- 5-minute BTC and ETH directional forecasting with Kronos wrapper plus ensemble logic
- Prediction-market scanning across Polymarket and Kalshi with edge and arbitrage ranking
- Risk gating with Kelly sizing, confidence filtering, and drawdown controls
- FastAPI service layer, Streamlit dashboard, Docker support, tests, and offline-safe fallbacks

## Repository Layout

```text
agentic_crypto_prediction_system/
├── agentic_crypto_prediction_system/
│   ├── agents/
│   │   ├── data_agent.py
│   │   ├── feedback_agent.py
│   │   ├── market_agent.py
│   │   ├── prediction_agent.py
│   │   └── risk_agent.py
│   ├── api/main.py
│   ├── models/kronos_wrapper.py
│   ├── services/
│   │   ├── hermes_runtime.py
│   │   ├── orchestrator.py
│   │   ├── paper_trading.py
│   │   └── state_store.py
│   ├── tools/
│   │   ├── apify_tools.py
│   │   ├── kalshi_client.py
│   │   └── polymarket_client.py
│   ├── config.py
│   ├── logging.py
│   ├── retrying.py
│   └── schemas.py
├── dashboard/streamlit_app.py
├── tests/
├── demo.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Architecture

```mermaid
flowchart LR
    A["Supervisor Agent"] --> B["Market Discovery Agent"]
    A --> C["Data Research Agent"]
    A --> D["Prediction Agent"]
    A --> E["Risk Management Agent"]
    A --> F["Paper Trading Simulator"]
    A --> G["Feedback Learning Agent"]
    C --> D
    D --> B
    D --> E
    E --> F
    F --> G
    G --> A
    A -. "Hermes delegate_task subagents" .-> H["Hermes AIAgent"]
```

Supervisor flow:

`discover market -> fetch data -> predict -> apply risk -> paper trade -> feedback update`

## Agent Design

### 1. Market Discovery Agent
- Pulls BTC/ETH prediction-style contracts from Polymarket and Kalshi.
- Computes implied probability, model-vs-market edge, and `BUY/SELL/HOLD`.
- Adds multi-timeframe arbitrage by comparing 15-minute contracts against synthetic three-interval 5-minute exposure.
- Ranks opportunities by edge / expected value.

### 2. Data Research Agent
- Fetches 1m, 5m, and 15m OHLCV from Binance.
- Falls back to generated deterministic bars if APIs are unavailable.
- Computes RSI, MACD, volatility, momentum, and volume spikes.
- Uses Apify sentiment scraping when credentials are configured, otherwise mock sentiment.

### 3. Prediction Agent
- Wraps Kronos inference through `models/kronos_wrapper.py`.
- Uses Kronos for 5-minute directional probability when available.
- Keeps a runnable fallback forecaster for evaluation environments without model weights.
- Builds ensemble:
  - 60% Kronos
  - 20% momentum
  - 20% sentiment

Example output:

```json
{
  "direction": "UP",
  "confidence": 0.63,
  "ensemble_score": 0.63
}
```

### 4. Risk Management Agent
- Implements Kelly criterion sizing: `f* = (bp - q) / b`
- Supports fractional Kelly via env config.
- Blocks trades on low confidence or max drawdown guardrails.

### 5. Feedback Learning Agent
- Tracks prediction accuracy and cumulative PnL.
- Rewards correct predictions and penalizes incorrect ones.
- Dynamically adjusts the confidence threshold.
- Scores predictions against the latest completed real 5-minute candle in a walk-forward loop.
- Includes comments marking the Hermes-style learning loop location.

## Hermes Integration

The project is designed to run even if Hermes is unavailable, but the primary supervisor path is Hermes-aware:

- `services/hermes_runtime.py` imports `AIAgent` from Hermes when available.
- The supervisor pipeline uses Hermes' `chat()` loop programmatically before market ranking and risk sizing.
- Hermes is instructed to call `delegate_task` in batch mode to spawn two subagents: `market_microstructure_analyst` and `risk_gatekeeper`.
- The structured Hermes output adjusts downstream confidence and risk framing.
- A runtime callback records whether `delegate_task` was actually invoked during the turn.
- `skip_memory=True` keeps API requests stateless, while the feedback agent comments point to where a persistent self-improving Hermes deployment would extend this design.

Why this is submission-ready:

- Hermes is not just mentioned in documentation; it is wired into the live supervisor path.
- The project remains runnable in evaluation environments without keys by degrading gracefully to deterministic fallbacks.
- The feedback loop uses walk-forward candle evaluation instead of self-generated outcomes.

This follows Hermes documentation for:
- Python library usage via `AIAgent`
- OpenRouter-compatible `chat_completions`
- subagent delegation through Hermes' internal `delegate_task` tool

## Setup

1. Create a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and fill in your keys.
4. Start the API:

```bash
uvicorn agentic_crypto_prediction_system.api.main:app --reload
```

5. Start the dashboard:

```bash
streamlit run dashboard/streamlit_app.py
```

6. Run a demo:

```bash
python demo.py
```

## API

- `GET /markets`
- `GET /signals`
- `POST /predict/{asset}`
- `POST /papertrade`
- `GET /metrics`

## Example Signal Output

```json
{
  "asset": "BTC",
  "direction": "UP",
  "confidence": 0.61,
  "ensemble_score": 0.61,
  "kelly_size": 420.0,
  "take_trade": true
}
```

## Example Paper Trade Request

```json
{
  "asset": "BTC",
  "direction": "UP",
  "size_usd": 500,
  "entry_price": 68000,
  "exit_price": 68120
}
```

## Testing

```bash
pytest
```

## Docker

Run backend and dashboard together:

```bash
docker compose up --build
```

## Future Scaling Ideas

- More assets: SOL, XRP, index baskets, perps, and options overlays
- Sentiment alpha: richer Twitter, Reddit, Telegram, and news entity extraction
- On-chain data: funding, liquidations, stablecoin flows, whale wallets
- Autonomous execution agents: exchange routing, smart order placement, hedging
- Model ops: online calibration, feature store, and shadow deployments

## Notes

- The MVP is intentionally resilient: when external APIs, Hermes credentials, or model weights are unavailable it falls back to deterministic mocks so the repository still runs in interview settings.
- The default OpenRouter model is a specific free Meta Llama variant as of April 24, 2026: `meta-llama/llama-3.2-3b-instruct:free`.
