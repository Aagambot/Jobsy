"""Application settings and YAML configuration loaders."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-driven settings for Jobsy."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="gemini")
    llm_model: str = Field(default="gemini-2.5-flash")
    llm_temperature: float = Field(default=0.0)

    google_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")
    tavily_api_key: str = Field(default="")

    langchain_tracing_v2: bool = Field(default=False)
    langchain_api_key: str = Field(default="")
    langchain_project: str = Field(default="jobsy-outreach")

    db_path: Path = Field(default=Path("data/jobsy.db"))
    checkpoint_db_path: Path = Field(default=Path("data/checkpoints.db"))
    resume_path: Path = Field(default=Path("assets/Aagam_Resume.pdf"))
    config_dir: Path = Field(default_factory=lambda: _default_project_root() / "config")

    discovery_lookback_days: int = Field(default=30)
    require_two_source_founder: bool = Field(default=True)
    dry_run: bool = Field(default=True)

    daily_cap: int = Field(default=15)
    monthly_credit_limit: int = Field(default=50)
    reserve_day: int = Field(default=20)
    reserve_credits: int = Field(default=10)
    reserve_min_score: int = Field(default=90)

    salesql_provider: str = Field(default="mock")
    salesql_api_key: str = Field(default="")
    salesql_base_url: str = Field(default="https://api-public.salesql.com/v1")
    salesql_daily_limit: int = Field(default=15)
    no_email_cooldown_days: int = Field(default=30)

    google_oauth_client_secrets_path: Path = Field(
        default_factory=lambda: Path("credentials/client_secret.json")
    )
    google_oauth_token_path: Path = Field(default_factory=lambda: Path("credentials/token.json"))
    gmail_draft_label: str = Field(default="Outreach/Pending")
    google_sheets_spreadsheet_id: str = Field(default="")
    drafts_preview_dir: Path = Field(default_factory=lambda: Path("data/drafts"))
    sheets_export_dir: Path = Field(default_factory=lambda: Path("data/sheets_sync"))
    max_draft_words: int = Field(default=150)
    followup_delay_days: int = Field(default=6)
    google_oauth_client_secrets_path: Path = Field(
        default_factory=lambda: Path("credentials/client_secret.json")
    )
    google_oauth_token_path: Path = Field(
        default_factory=lambda: Path("credentials/token.json")
    )
    gmail_draft_label: str = Field(default="Outreach/Pending")
    google_sheets_spreadsheet_id: str = Field(default="")
    drafts_preview_dir: Path = Field(default_factory=lambda: Path("data/drafts"))
    sheets_export_dir: Path = Field(default_factory=lambda: Path("data/sheets_sync"))
    max_draft_words: int = Field(default=150)
    followup_delay_days: int = Field(default=6)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


def load_scoring_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load scoring thresholds and weights from config/scoring.yaml."""
    base = config_dir or get_settings().config_dir
    path = base / "scoring.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_profile_config(config_dir: Path | None = None) -> dict[str, Any]:
    """Load candidate profile and project blurbs from config/profile.yaml."""
    base = config_dir or get_settings().config_dir
    path = base / "profile.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
