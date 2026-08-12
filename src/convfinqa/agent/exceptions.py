"""Typed exceptions for the ConvFinQA agent."""


class ConfigError(Exception):
    """Raised when required configuration (e.g. a secret) is missing or invalid."""
