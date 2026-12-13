"""Runtime configuration.

Every knob is environment-driven (see .env.example) so the same code runs in
the CLI, the Streamlit app, tests and CI. Paths are resolved relative to the
current working directory, which makes the repository self-contained.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DataMode = Literal["auto", "live", "fixture"]
LLMProvider = Literal["openai", "anthropic", "google", "heuristic"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM ---------------------------------------------------------------
    talent_scout_llm_provider: LLMProvider = "openai"
    talent_scout_llm_model: str = "gpt-4.1-mini"
    talent_scout_llm_fallback_model: str = ""
    talent_scout_llm_fallback_provider: LLMProvider | None = None
    talent_scout_llm_temperature: float = 0.1
    talent_scout_llm_timeout_seconds: int = 90

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # --- Jobs API ----------------------------------------------------------
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_country: str = "in"
    adzuna_timeout_seconds: int = 20
    adzuna_results_per_page: int = 50
    adzuna_max_retries: int = 3
    adzuna_min_interval_seconds: float = 0.2
    talent_scout_cache_dir: Path = Path(".cache/adzuna")
    talent_scout_cache_ttl_hours: int = 24
    talent_scout_data_mode: DataMode = "auto"

    # --- Agent tuning ------------------------------------------------------
    talent_scout_target_postings: int = 60
    talent_scout_enough_threshold: int = 20
    talent_scout_max_fetch_attempts: int = 3
    talent_scout_max_tool_calls: int = 10
    talent_scout_max_tool_steps: int = 6
    talent_scout_batch_size: int = 50
    talent_scout_max_postings: int = 500
    talent_scout_require_plan_approval: bool = False
    talent_scout_user_id: str = "default"
    talent_scout_log_level: str = "INFO"

    @field_validator("talent_scout_llm_provider", mode="before")
    @classmethod
    def _normalise_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("talent_scout_llm_fallback_provider", mode="before")
    @classmethod
    def _blank_fallback_provider(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("adzuna_country")
    @classmethod
    def _normalise_country(cls, value: str) -> str:
        return value.strip().lower()

    def resolved_data_mode(self) -> DataMode:
        if self.talent_scout_data_mode != "auto":
            return self.talent_scout_data_mode
        return "live" if (self.adzuna_app_id and self.adzuna_app_key) else "fixture"

    def api_key_for(self, provider: LLMProvider) -> str:
        return {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "google": self.google_api_key,
            "heuristic": "",
        }[provider]

    def require_real_llm(self) -> None:
        """Fail early with an actionable message instead of a deep stack trace."""
        provider = self.talent_scout_llm_provider
        if provider == "heuristic":
            return
        if not self.api_key_for(provider):
            env_name = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "google": "GOOGLE_API_KEY",
            }[provider]
            raise RuntimeError(
                f"TALENT_SCOUT_LLM_PROVIDER={provider} but {env_name} is empty. "
                "Add it to .env, or run with --heuristic for the offline demo."
            )

    def require_live_jobs(self) -> None:
        if not (self.adzuna_app_id and self.adzuna_app_key):
            raise RuntimeError(
                "Live jobs data requested but ADZUNA_APP_ID / ADZUNA_APP_KEY are empty. "
                "Create a free key at https://developer.adzuna.com/ or use --fixture."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
