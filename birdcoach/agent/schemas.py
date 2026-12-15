"""Pydantic contracts for tutor turns, feedback and streamed frames, plus the session state."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from birdcoach.core.protocols import Message


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    is_correct: bool
    error_type: str | None = None
    hint_level: int = Field(default=0, ge=0, le=4)
    minor_slip: bool = False
    tip: str | None = None  # shown in the UI when the answer is accepted but could be better


class TutorTurn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    utterance_es: str = Field(min_length=2, max_length=280)
    gloss_en: str | None = Field(default=None, max_length=500)
    target_lexemes_used: list[str] = []
    feedback: Feedback | None = None
    hint_level: int = Field(default=0, ge=0, le=4)

    @field_validator("utterance_es")
    @classmethod
    def no_answer_reveal_marker(cls, v: str) -> str:
        if re.search(r"(?i)(the correct answer is|la respuesta correcta es)", v):
            raise ValueError("answer leak phrasing")
        return v

    @model_validator(mode="after")
    def hint_requires_feedback(self) -> TutorTurn:
        if self.hint_level > 0 and self.feedback is None:
            raise ValueError("hint without feedback")
        return self


class TutorFrame(BaseModel):
    type: Literal["token", "turn_end", "error"]
    text: str = ""
    feedback: Feedback | None = None
    critic: dict[str, Any] | None = None
    latency_ms: dict[str, int] | None = None
    ended: bool = False
    gloss_en: str | None = None
    goal: str | None = None  # what the learner should do next (UI chip)


@dataclass
class TargetWord:
    lexeme_id: str
    lemma: str
    p_now: float
    half_life_h: float | None = None
    delta_t_h: float | None = None
    pos: str = ""
    gender: str = "none"


@dataclass
class SessionState:
    session_id: str
    user_id: str
    cefr: str
    scene_id: str
    targets: list[TargetWord]
    notes: list[Any] = field(default_factory=list)  # GrammarNote
    max_turns: int = 8
    beat_idx: int = 0
    attempts: int = 0  # failed attempts on the current beat
    error_streak: int = 0
    turn_count: int = 0
    injection_count: int = 0
    ended: bool = False
    plan: list[str] = field(default_factory=list)  # tutor line per beat (spotlights inserted)
    history: list[Message] = field(default_factory=list)
    used_targets: set[str] = field(default_factory=set)
    swapped: list[str] = field(default_factory=list)
    beats: list[Any] = field(default_factory=list)  # Beat objects for THIS session (scene beats + word-practice beats)
    title: str = ""
    roleplay_words: list[str] = field(default_factory=list)  # targets that appear naturally in the scene
    lab_words: list[str] = field(default_factory=list)  # targets practised in short word-practice beats
