"""Unit tests for settings and client key validation."""

import pytest

from convfinqa.agent.config import Settings
from convfinqa.agent.core import build_client
from convfinqa.agent.exceptions import ConfigError


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # load_dotenv puts a real .env into os.environ, which would shadow the
    # field defaults, so clear the vars we assert on.
    for var in ("AGENT_MODEL", "TEMPERATURE", "SEED", "REASONING_EFFORT"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert (s.max_retries, s.max_tool_rounds, s.request_timeout) == (8, 10, 60.0)
    assert s.temperature is None and s.seed is None  # determinism opt-in
    assert s.agent_model == "gpt-5.6-sol"
    assert s.reasoning_effort == "high"

def test_determinism_parsed_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEMPERATURE", "0")
    monkeypatch.setenv("SEED", "7")
    s = Settings(_env_file=None)
    assert s.temperature == 0.0 and s.seed == 7

def test_build_client_requires_key() -> None:
    with pytest.raises(ConfigError):
        build_client(Settings(_env_file=None, openai_api_key=None))

def test_build_client_applies_timeout_and_retries() -> None:
    client = build_client(
        Settings(
            _env_file=None, openai_api_key="sk-test", request_timeout=42.0, max_retries=5
        )
    )
    assert (client.timeout, client.max_retries) == (42.0, 5)
