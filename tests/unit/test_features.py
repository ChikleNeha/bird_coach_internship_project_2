import numpy as np
import pandas as pd

from birdcoach.features.pipeline import (
    add_error_streak,
    add_hesitation,
    add_lags,
    add_sessions,
    build_event_features,
    clean_events,
    half_life_labels,
)
from tests.conftest import make_events

N = np.nan


def toy():
    return make_events([
        ("a", "2026-01-01 10:00:00", "L1", 1, 3.0, "listen", N, N),
        ("a", "2026-01-01 10:00:20", "L2", 0, 4.0, "listen", N, N),
        ("a", "2026-01-01 10:00:40", "L2", 0, 5.0, "listen", N, N),
        ("a", "2026-01-01 10:01:00", "L2", 0, 5.0, "listen", N, N),
        ("a", "2026-01-01 10:01:20", "L2", 1, 5.0, "listen", N, N),
        ("a", "2026-01-03 10:00:00", "L1", 1, 3.0, "listen", N, N),  # new session, L1 seen 48h ago
        ("b", "2026-01-01 09:00:00", "L1", 1, 3.0, "listen", N, N),
    ])


def prep():
    ev = clean_events(toy())
    return add_sessions(ev)


def test_sessions_split_on_30min_gap_and_per_user():
    ev = prep()
    assert ev.loc[ev.user_id == "a", "session_id"].nunique() == 2
    assert ev.loc[ev.user_id == "b", "session_id"].nunique() == 1
    assert list(ev[ev.user_id == "a"]["pos_in_session"]) == [0, 1, 2, 3, 4, 0]


def test_lags_per_user_lexeme_and_first_exposure_null():
    ev = add_lags(prep())
    a = ev[ev.user_id == "a"].reset_index(drop=True)
    assert np.isnan(a.loc[0, "delta_t_h"]) and np.isnan(a.loc[1, "delta_t_h"])
    assert abs(a.loc[5, "delta_t_h"] - 48.0) < 1e-3
    assert a.loc[5, "history_seen"] == 1 and a.loc[5, "history_correct"] == 1
    assert np.isnan(ev[ev.user_id == "b"].iloc[0]["delta_t_h"])  # no leakage across users


def test_error_streak_counts_previous_wrongs_and_resets():
    ev = add_error_streak(prep())
    a = ev[ev.user_id == "a"]
    assert list(a["error_streak"]) == [0, 0, 1, 2, 3, 0]


def test_hesitation_is_shifted_no_self_leak():
    ev = prep()
    ev = pd.concat([ev] * 1)
    rows = [("u", f"2026-01-01 10:{i:02d}:00", "L1", 1, 2.0, "listen", N, N) for i in range(15)]
    rows.append(("u", "2026-01-01 10:20:00", "L1", 1, 60.0, "listen", N, N))  # huge outlier
    e = add_hesitation(add_sessions(clean_events(make_events(rows))))
    assert e["hesitation_z"].iloc[-1] > 2.0 and e["hint_peek"].iloc[-1] == 1
    assert (e["hesitation_z"].iloc[:10] == 0).all()  # not enough history yet


def test_clean_drops_dupes_and_bad_rt():
    ev = make_events([("a", "2026-01-01 10:00:00", "L1", 1, 3.0, "listen", N, N)] * 2 + [("a", "2026-01-01 10:00:30", "L1", 1, -1.0, "listen", N, N)])
    out = clean_events(ev)
    assert len(out) == 2 and out["response_time_s"].isna().sum() == 1


def test_half_life_labels_edges():
    lab = half_life_labels(pd.Series([0.5, 0.0, 1.0, np.nan, 0.5]), pd.Series([24.0, 24.0, 24.0, 24.0, np.nan]))
    assert abs(2 ** lab.y_log2_h.iloc[0] - 24.0) < 1e-3  # p=.5 -> h = dt
    assert lab.mask_h.tolist() == [1, 1, 1, 0, 0]
    assert abs(2 ** lab.y_log2_h.iloc[1] - 24 / 13.2877) < 0.01  # p clipped to 1e-4
    assert abs(2 ** lab.y_log2_h.iloc[2] - 274 * 24) < 1  # upper clip
    low = half_life_labels(pd.Series([0.0]), pd.Series([1.0]))
    assert 2 ** low.y_log2_h.iloc[0] == 0.25  # lower clip (15 minutes)


def test_abandonment_requires_short_bad_end_and_long_gap():
    rows = []
    for d in range(1, 5):  # three normal long sessions on consecutive days
        rows += [("a", f"2026-01-0{d} 10:{m:02d}:00", "L1", 1, 3.0, "listen", N, N) for m in range(10)]
    rows += [("a", "2026-01-05 10:00:00", "L1", 0, 3.0, "listen", N, N), ("a", "2026-01-05 10:00:20", "L1", 0, 3.0, "listen", N, N)]
    rows += [("a", "2026-01-09 10:00:00", "L1", 1, 3.0, "listen", N, N)]
    e = build_event_features(make_events(rows))
    s5 = e[e.ts.dt.day == 5]
    assert (s5["abandoned_session"] == 1).all()
    assert (e[e.ts.dt.day == 2]["abandoned_session"] == 0).all()
