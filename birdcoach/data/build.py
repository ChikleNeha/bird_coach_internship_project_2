"""Build the four core tables + sharded sequences (``python -m birdcoach.data.build --synthetic``)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from birdcoach.config import get_settings
from birdcoach.data.loaders import read_raw
from birdcoach.data.seeds import LEMMA_SKILL, LEVELS, POS_SKILL, SKILLS
from birdcoach.data.synth import SynthConfig, write_raw
from birdcoach.data.validation import validate_catalog, validate_events
from birdcoach.features.pipeline import build_event_features

FORMATS = ["reverse_translate", "reverse_tap", "listen"]
STYPES = ["lesson", "practice", "test"]
CLIENTS = ["ios", "android", "web"]
LEVEL_CAT = pd.CategoricalDtype(LEVELS, ordered=True)


def zipf_band(z: pd.Series) -> pd.Series:
    """Zipf bands from the PRD: >=5.5 A1, 4.8-5.5 A2, 4.0-4.8 B1, <4.0 B2."""
    return pd.Series(np.select([z >= 5.5, z >= 4.8, z >= 4.0], ["A1", "A2", "B1"], "B2"), index=z.index)


def build_lexeme_catalog(lex_raw: pd.DataFrame) -> pd.DataFrame:
    from wordfreq import zipf_frequency

    cat = lex_raw.copy()
    parts = cat["lexeme_string"].str.extract(r"^(?P<surface>[^/]+)/(?P<lemma>[^<]+)(?P<tags><.*)$")
    cat["surface"], cat["lemma"] = parts["surface"], parts["lemma"]
    tags = parts["tags"].str.findall(r"<([^>]+)>")
    cat["pos"] = tags.str[0]
    cat["morph_tags"] = tags.str[1:]
    flat = tags.str.join(",")
    cat["gender"] = np.select([flat.str.contains(r"\bunc\b"), flat.str.contains(r"\bct\b")], ["unc", "ct"], "none")  # noun class
    # rule table: lemma override -> tag pattern -> topic skill (topic encoded via seeds)
    from birdcoach.data.seeds import all_seeds

    topic = {s.lexeme_string: s.topic for s in all_seeds()}
    cat["topic"] = cat["lexeme_string"].map(topic)
    pos_topic = {"n": "things", "adj": "adjectives", "vblex": "verbs_core", "vbser": "verbs_core", "vbmod": "verbs_core", "vaux": "verbs_core"}
    cat["topic"] = cat["topic"].fillna(cat["pos"].map(pos_topic)).fillna("function_words")  # real (non-seed) lexemes
    tagstr = tags.str.join("")
    skill = np.select(
        [
            cat["lemma"].isin(LEMMA_SKILL.keys()),
            cat["pos"].isin(POS_SKILL.keys()),
            tagstr.str.contains("vblex") & tagstr.str.contains("pri"),
        ],
        [cat["lemma"].map(LEMMA_SKILL), cat["pos"].map(POS_SKILL), "present_simple"],
        default="vocab_" + cat["topic"].fillna("things"),
    )
    cat["grammar_skill_id"] = skill
    cat["zipf_freq"] = [zipf_frequency(w, "es") for w in cat["lemma"]]
    cat["zipf_freq"] = cat["zipf_freq"].astype("float32")
    cat["cefr_band_zipf"] = zipf_band(cat["zipf_freq"])
    cat["cefr_level"] = cat["seed_level"]  # curated override (mentor-style) of the Zipf band
    cat = cat.drop(columns=["seed_level", "topic"])
    for c in ("pos", "gender", "grammar_skill_id"):
        cat[c] = cat[c].astype("category")
    cat["cefr_level"] = cat["cefr_level"].astype(LEVEL_CAT)
    return cat


def estimate_learner_levels(ev: pd.DataFrame, band: pd.Series) -> pd.Series:
    """Highest CEFR band whose rolling (last 50 events) accuracy >= 75%, min A1."""
    tmp = pd.DataFrame({"user_id": ev["user_id"], "band": band, "correct": ev["correct"]})
    last50 = tmp.groupby(["user_id", "band"], observed=True).tail(50)
    agg = last50.groupby(["user_id", "band"], observed=True)["correct"].agg(["mean", "size"]).reset_index()
    ok = agg[(agg["mean"] >= 0.75) & (agg["size"] >= 10)].copy()
    ok["rank"] = ok["band"].map({lv: i for i, lv in enumerate(LEVELS)}).astype(int)
    top = ok.groupby("user_id", observed=True)["rank"].max()
    users = pd.Index(ev["user_id"].unique(), name="user_id")
    rank = top.reindex(users).fillna(0).astype(int)
    return pd.Series(pd.Categorical([LEVELS[r] for r in rank], dtype=LEVEL_CAT), index=users)


def memory_report(raw: pd.DataFrame, opt: pd.DataFrame) -> dict[str, float]:
    """Same enriched table, naive dtypes (object/float64/int64) vs optimised (category/float32/int8)."""
    naive = raw.copy()
    for c in naive.columns:  # emulate a naive CSV load: object strings, float64, int64
        if naive[c].dtype.kind in "O" or str(naive[c].dtype).startswith(("string", "str")):
            naive[c] = naive[c].astype(object)
        elif naive[c].dtype.kind == "f":
            naive[c] = naive[c].astype("float64")
        elif naive[c].dtype.kind == "i":
            naive[c] = naive[c].astype("int64")
    before = float(naive.memory_usage(deep=True).sum())
    after = float(opt.memory_usage(deep=True).sum())
    return {"before_mb": before / 2**20, "after_mb": after / 2**20, "saving_pct": 100 * (1 - after / before)}


def optimise_dtypes(ev: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    for c in ("user_id", "lexeme_id", "grammar_skill_id", "exercise_format", "session_type", "client"):
        ev[c] = ev[c].astype("category")
    ev["session_id"] = ev["session_id"].astype("category")
    for c in ev.select_dtypes("float64").columns:
        ev[c] = ev[c].astype("float32")
    return ev.drop(columns=["event_id"]).assign(event_id=ev["event_id"].astype("string[pyarrow]"))


def encode_sequences(ev: pd.DataFrame, cat: pd.DataFrame, learners: pd.DataFrame, shard_dir: Path, n_shards: int = 4) -> dict:
    lex_index = {lid: i + 1 for i, lid in enumerate(cat["lexeme_id"].astype(str))}  # 0 = pad/unknown
    skills = sorted(set(cat["grammar_skill_id"].astype(str)))
    skill_index = {s: i + 1 for i, s in enumerate(skills)}
    dt = ev["delta_t_h"].astype("float64")
    seq = pd.DataFrame({
        "user_id": ev["user_id"].astype(str),
        "event_idx": ev["event_idx"],
        "lex": ev["lexeme_id"].astype(str).map(lex_index).astype("int32"),
        "skill": ev["grammar_skill_id"].astype(str).map(skill_index).astype("int16"),
        "fmt": ev["exercise_format"].astype(str).map({f: i + 1 for i, f in enumerate(FORMATS)}).astype("int8"),
        "stype": ev["session_type"].astype(str).map({f: i + 1 for i, f in enumerate(STYPES)}).astype("int8"),
        "client": ev["client"].astype(str).map({f: i + 1 for i, f in enumerate(CLIENTS)}).astype("int8"),
        "correct": ev["correct"].astype("int8"),
        # first exposure -> "very long ago" (1 year) so the model can tell unseen from just-seen
        "dt_feat": (np.log1p(dt.fillna(24 * 365.0)) / 5.0).astype("float32"),
        "lat_z": (ev["hesitation_z"] / 3.0).astype("float32"),
        "hint_peek": ev["hint_peek"].astype("float32"),
        "abandoned": ev["abandoned_session"].astype("float32"),
        "streak5": (ev["error_streak"].clip(upper=10) / 5.0).astype("float32"),
        "pos_sess": (ev["pos_in_session"].clip(upper=40) / 20.0).astype("float32"),
        "hc_f": (np.sqrt(ev["history_correct"] + 1.0) / 4.0).astype("float32"),
        "hw_f": (np.sqrt(ev["history_wrong"] + 1.0) / 4.0).astype("float32"),
        "dt_h": dt.fillna(-1.0).astype("float32"),  # raw hours (-1 = first exposure)
        "p_obs": ev["hlr_p_recall"].astype("float32"),
        "y_log2_h": ev["y_log2_h"].astype("float32"),
        "mask_h": ev["mask_h"].astype("int8"),
        "cold": (ev["event_idx"] < 20).astype("int8"),
    })
    seq = seq.merge(learners[["user_id", "split", "cefr_level"]].astype({"user_id": str}), on="user_id", how="left")
    seq["cefr_level"] = seq["cefr_level"].astype(str)
    shard_dir.mkdir(parents=True, exist_ok=True)
    for old in shard_dir.glob("part-*.parquet"):
        old.unlink()
    users = seq["user_id"].unique()
    for i, chunk in enumerate(np.array_split(users, n_shards)):
        part = seq[seq["user_id"].isin(set(chunk))]
        pq.write_table(pa.Table.from_pandas(part, preserve_index=False), shard_dir / f"part-{i:04d}.parquet", row_group_size=50_000)
    return {"lex_index": lex_index, "skill_index": skill_index}


def build(raw_dir: Path, out_dir: Path, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    raw = read_raw(raw_dir)
    cat = build_lexeme_catalog(raw["lexeme_raw"])
    validate_catalog(cat)
    ev = build_event_features(raw["events_raw"].drop(columns=["p_true"], errors="ignore"))  # never a model input
    ev = ev.merge(cat[["lexeme_id", "grammar_skill_id", "cefr_level"]], on="lexeme_id", how="left", validate="m:1")
    ev = ev.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    validate_events(ev)

    lr = raw["learners_raw"].copy()
    levels = estimate_learner_levels(ev, ev["cefr_level"].astype(str))
    client_primary = ev.groupby("user_id", observed=True)["client"].agg(lambda s: s.value_counts().index[0])
    last_day = ev.groupby("user_id", observed=True)["ts"].agg(["min", "max"])
    lr = lr.set_index("user_id")
    lr["client_primary"] = client_primary
    lr["first_seen_ts"] = last_day["min"]
    lr["days_active"] = ((last_day["max"] - last_day["min"]).dt.total_seconds() / 86400).astype("float32")
    lr["cefr_level"] = levels
    ids = lr.index.to_numpy()
    perm = rng.permutation(len(ids))
    split = np.empty(len(ids), dtype=object)
    n_tr, n_va = int(0.7 * len(ids)), int(0.15 * len(ids))
    split[perm[:n_tr]], split[perm[n_tr:n_tr + n_va]], split[perm[n_tr + n_va:]] = "train", "val", "test"
    lr["split"] = pd.Categorical(split, categories=["train", "val", "test"])
    for c in ("l1", "l2", "countries", "client_primary"):
        lr[c] = lr[c].astype("category")
    lr = lr.reset_index()

    first_ev = ev.merge(lr[["user_id", "first_seen_ts"]], on="user_id")
    first_ev["day"] = (first_ev["ts"] - first_ev["first_seen_ts"]).dt.total_seconds() / 86400
    fe = first_ev.groupby(["user_id", "grammar_skill_id"], observed=True)["day"].min().reset_index()
    med_day = fe.groupby("grammar_skill_id", observed=True)["day"].median()
    cg = pd.DataFrame([(s, p, lv) for s, (lv, p) in SKILLS.items()], columns=["skill_id", "prerequisite_skill_id", "cefr_level"])
    cg["median_first_exposure_day"] = cg["skill_id"].map(med_day).astype("float32")
    cg["cefr_level"] = cg["cefr_level"].astype(LEVEL_CAT)

    ev_out = optimise_dtypes(ev, cat)
    mem = memory_report(ev, ev_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(out_dir / "lexeme_catalog.parquet", index=False)
    lr.to_parquet(out_dir / "learners.parquet", index=False)
    ev_out.to_parquet(out_dir / "interaction_events.parquet", index=False)
    cg.to_parquet(out_dir / "curriculum_graph.parquet", index=False)
    maps = encode_sequences(ev, cat, lr, out_dir / "sequences")
    meta = {
        "n_lex": len(maps["lex_index"]), "n_skill": len(maps["skill_index"]), "n_events": int(len(ev)),
        "n_learners": int(len(lr)), "memory": mem, "abandoned_session_event_share": float(ev["abandoned_session"].mean()),
        "accuracy": float(ev["correct"].mean()), **maps,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic raw data first")
    ap.add_argument("--learners", type=int, default=600)
    a = ap.parse_args()
    s = get_settings()
    if a.synthetic:
        write_raw(s.raw_dir, SynthConfig(n_learners=a.learners, seed=s.seed))
    meta = build(s.raw_dir, s.processed_dir, s.seed)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("lex_index", "skill_index")}, indent=2))


if __name__ == "__main__":
    main()
