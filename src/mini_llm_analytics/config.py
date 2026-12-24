"""Provider settings for the optional natural language mode."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import dotenv_values


@dataclass(frozen=True)
class Settings:
    url: str
    model: str
    api_key: str = field(repr=False)

    @property
    def host(self) -> str:
        return httpx.URL(self.url).host

    @property
    def local(self) -> bool:
        return self.host in {"localhost", "127.0.0.1", "::1"}

    def __post_init__(self) -> None:
        try:
            url = httpx.URL(self.url)
        except httpx.InvalidURL:
            raise ValueError("Check API_URL in your configuration.") from None
        if not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("Set API_URL to a base URL without credentials or query parameters.")
        if url.scheme != "https" and not (self.local and url.scheme == "http"):
            raise ValueError("Use HTTPS for remote providers.")
        if not self.model:
            raise ValueError("Set MODEL to your provider's model ID.")
        if not self.local and not self.api_key:
            raise ValueError("Set API_KEY for the selected provider.")


def load_settings() -> Settings:
    """Read only the project .env and explicit configuration variables."""
    try:
        values = dotenv_values(Path(".env"), interpolate=False, verbose=False)
    except (OSError, UnicodeError):
        raise ValueError("Check that .env is readable UTF-8 text.") from None

    def setting(key: str) -> str:
        return (os.environ.get(key, values.get(key)) or "").strip()

    url = setting("API_URL").rstrip("/").removesuffix("/chat/completions")
    return Settings(url=url, model=setting("MODEL"), api_key=setting("API_KEY"))
