"""Central settings (pydantic-settings). Everything overridable via env / .env."""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    root: Path = ROOT
    seed: int = 7
    state_dim: int = 40
    max_len: int = 200  # training window; PRD allows up to 400
    llm_provider: str = "template"  # fake | template | anthropic | openai | ollama
    llm_api_key: str = ""
    llm_model: str = ""
    provider_timeout_s: float = 2.0
    max_agent_steps: int = 8
    max_learner_chars: int = 400
    rate_limit_per_min: int = 60

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def grammar_path(self) -> Path:
        return self.root / "data" / "grammar" / "cefr_grammar_notes.json"

    @property
    def models_dir(self) -> Path:
        return self.root / "artifacts" / "models"

    @property
    def index_dir(self) -> Path:
        return self.root / "artifacts" / "index"

    @property
    def lexicon_dir(self) -> Path:
        return self.root / "artifacts" / "lexicons"


def get_settings() -> Settings:
    return Settings()
