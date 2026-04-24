from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    dashboard_port: int = Field(default=8501, alias="DASHBOARD_PORT")

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_model: str = Field(
        default="meta-llama/llama-3.2-3b-instruct:free",
        alias="OPENROUTER_MODEL",
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )

    apify_api_token: str | None = Field(default=None, alias="APIFY_API_TOKEN")
    binance_base_url: str = Field(default="https://api.binance.com", alias="BINANCE_BASE_URL")
    polymarket_api_url: str = Field(
        default="https://gamma-api.polymarket.com",
        alias="POLYMARKET_API_URL",
    )
    kalshi_api_url: str = Field(
        default="https://trading-api.kalshi.com/trade-api/v2",
        alias="KALSHI_API_URL",
    )

    default_capital: float = Field(default=10_000.0, alias="DEFAULT_CAPITAL")
    confidence_threshold: float = Field(default=0.55, alias="CONFIDENCE_THRESHOLD")
    fractional_kelly: float = Field(default=0.5, alias="FRACTIONAL_KELLY")
    max_drawdown_limit: float = Field(default=0.15, alias="MAX_DRAWDOWN_LIMIT")
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")


def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
