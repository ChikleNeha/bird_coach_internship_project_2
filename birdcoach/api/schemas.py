from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=64)
    cefr_level: str | None = Field(default=None, pattern="^(A1|A2|B1|B2)$")
    now: datetime | None = None


class TargetView(BaseModel):
    lemma: str
    p_now: float
    half_life_h: float | None
    delta_t_h: float | None


class SessionOut(BaseModel):
    session_id: str
    user_id: str
    cefr_level: str
    scene_id: str
    scene_title: str
    steps: int
    roleplay_words: list[str]
    lab_words: list[str]
    targets: list[TargetView]
    expected_success: float
    cold_start: bool
    grammar_notes: list[str]
    model_version: str
