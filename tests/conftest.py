from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from birdcoach.config import get_settings


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def have_artifacts(settings):
    ok = (settings.processed_dir / "meta.json").exists() and (settings.models_dir / "promoted.json").exists()
    if not ok:
        pytest.skip("run `make data train index` first")
    return True


def make_events(rows: list[tuple]) -> pd.DataFrame:
    """rows: (user, 'YYYY-MM-DD HH:MM:SS', lexeme, correct, rt, fmt, hlr_p, hlr_dh)"""
    df = pd.DataFrame(rows, columns=["user_id", "ts", "lexeme_id", "correct", "response_time_s", "exercise_format", "hlr_p_recall", "hlr_delta_h"])
    df["ts"] = pd.to_datetime(df["ts"], utc=True).astype("datetime64[us, UTC]")
    df["session_type"], df["client"] = "lesson", "ios"
    df["correct"] = df["correct"].astype("int8")
    df["response_time_s"] = df["response_time_s"].astype("float32")
    df["hlr_p_recall"] = df["hlr_p_recall"].astype("float32")
    df["hlr_delta_h"] = df["hlr_delta_h"].astype("float32")
    return df


ROOT = Path(__file__).resolve().parents[1]
