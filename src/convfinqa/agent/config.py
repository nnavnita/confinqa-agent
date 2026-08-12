"""Typed, validated runtime config (from env / `.env`). Read via `get_settings`.

`DATASET_MODE` and `LOG_LEVEL` stay in `dataset.py` / `logger.py` — tests
monkeypatch them, and a cached settings object would hide those overrides.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the agent."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Optional so non-LLM code needs no key; validated where the client is built.
    openai_api_key: str | None = None
    agent_model: str = "gpt-5.6-sol"

    request_timeout: float = 60.0  # seconds per LLM call
    max_retries: int = 8  # SDK backs off with Retry-After on 429/5xx
    max_tool_rounds: int = 10  # cap on the agentic tool loop
    # Reasoning effort for the gpt-5.6 family (minimal|low|medium|high). "high"
    # spends the most on chain-of-thought before answering — the dominant error
    # class here is evidence selection / multi-step arithmetic, which effort
    # directly buys down. Set to None to omit the param for non-reasoning models.
    reasoning_effort: str | None = "high"
    # Opt-in: many reasoning models reject these on the Responses API.
    temperature: float | None = None
    seed: int | None = None


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (parsed once)."""
    return Settings()
