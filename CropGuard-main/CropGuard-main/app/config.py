"""
Application configuration loaded from environment variables.

Uses pydantic-settings to validate and type-check all config values.
All secrets come from .env — never hardcoded.
"""

from functools import lru_cache
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # API Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    @field_validator("debug", mode="before")
    @classmethod
    def parse_debug(cls, v: Any) -> bool:
        """Safely parse debug flag even if system env has non-standard values like 'release'."""
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "on", "dev", "debug")
        return bool(v)

    # Database
    database_url: str = "sqlite:///./cropguard.db"

    # Officer portal PIN (override via .env for anything beyond a local demo)
    officer_pin: str = "karnataka_agri_2026"

    # Telegram Bot
    telegram_bot_token: str = ""

    # Weather API
    owm_api_key: str = ""

    # Translation
    google_translate_api_key: str = ""

    # ML Model
    model_path: str = "ml/weights/best_model.pth"
    # Training run whose artifacts (classes, weights, evaluation) drive inference.
    # Override with the CROPGUARD_RUN environment variable.
    cropguard_run: str = "exp1"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        # Prefer .env over OS environment variables to prevent host collision (e.g. system DEBUG='release')
        return (init_settings, dotenv_settings, env_settings, file_secret_settings)


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance. Call once at startup."""
    return Settings()
