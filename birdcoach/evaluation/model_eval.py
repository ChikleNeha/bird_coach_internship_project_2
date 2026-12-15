"""Offline evaluation of Mini-Birdbrain vs HLR + logistic regression; scheduler and latency checks; figures."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from birdcoach.config import get_settings
from birdcoach.models.calibration import TemperatureScaler, reliability_bins
from birdcoach.models.dataset import LearnerSequenceDataset, load_split
from birdcoach.models.hlr_baseline import HalfLifeRegression, fit_logreg, logreg_features
from birdcoach.models.network import MiniBirdbrain
from birdcoach.models.predict import all_metrics, predict_frame, recall_metrics
from birdcoach.models.registry import ModelRegistry
from birdcoach.state.memory import BirdbrainMemory, Catalog
from birdcoach.state.store import StateStore

TARGETS = {"auc": (0.80, ">="), "brier": (0.15, "<="), "ece": (0.03, "<="), "mae_p": (0.12, "<="), "mae_log2h": (1.2, "<=")}


def _with_history(seq: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    h = events[["user_id", "event_idx", "history_correct", "history_wrong"]].copy()
    h["user_id"] = h["user_id"].astype(str)
    out = seq.merge(h, on=["user_id", "event_idx"], how="left")
    return out.rename(columns={"history_correct": "hc", "history_wrong": "hw"})


def baselines(train: pd.DataFrame, test_rows: pd.DataFrame, n_lex: int) -> dict[str, dict[str, Any]]:
    """Fit HLR + logistic regression on train rows; evaluate on the exact rows the neural model is scored on."""
    tr = train[train["event_idx"] >= 1].copy()
    tr["y"] = tr["correct"]
    hlr = HalfLifeRegression(n_lex).fit(tr[tr["mask_h"] > 0].rename(columns={"lex": "lex"}))
    first = tr[tr["dt_h"] <= 0]["y"].mean()
    hlr.first_p = float(first)
    lr = fit_logreg(tr, n_lex)
    t = test_rows
    p_hlr = hlr.predict_p(t["hc"].to_numpy(), t["hw"].to_numpy(), t["lex"].to_numpy(), t["dt_h"].to_numpy())
    p_lr = lr.predict_proba(logreg_features(t, n_lex))[:, 1]
    out: dict[str, dict[str, Any]] = {}
    for name, p in (("hlr", p_hlr), ("logreg", p_lr)):
        m = recall_metrics(t["y"].to_numpy(), p)
        if name == "hlr":
            hh = t[t["mask_h"] > 0]
            z = hlr.predict_z(hh["hc"].to_numpy(), hh["hw"].to_numpy(), hh["lex"].to_numpy())
            p_hat = np.exp2(-hh["dt_h"].to_numpy() / np.exp2(z))
            m["mae_p"] = float(np.mean(np.abs(hh["p_obs"].to_numpy() - p_hat)))
            m["mae_log2h"] = float(np.mean(np.abs(hh["y_log2_h"].to_numpy() - z)))
        out[name] = m
    return out


def scheduler_eval(mem: BirdbrainMemory, store: StateStore, n_sessions: int = 500, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    users = store.user_ids()
    now = datetime(2026, 12, 7, 18, 30, tzinfo=UTC)
    es: list[float] = []
    n_dec: list[int] = []
    cold = 0
    for uid in rng.choice(users, n_sessions, replace=True):
        d = mem.diagnose(store.get(str(uid)), now, k=5)  # type: ignore[arg-type]
        cold += int(d.cold_start)
        if not d.cold_start:
            es.append(d.expected_success)
            n_dec.append(len(d.decaying))
    a = np.array(es)
    return {"n_sessions": n_sessions, "cold_start": cold, "mean_expected_success": float(a.mean()),
            "share_in_078_082": float(((a >= 0.78) & (a <= 0.82)).mean()), "share_ge_078": float((a >= 0.78).mean()),
            "p10": float(np.quantile(a, .1)), "p50": float(np.quantile(a, .5)), "p90": float(np.quantile(a, .9)),
            "mean_decaying_words": float(np.mean(n_dec)), "share_with_any_decaying": float(np.mean(np.array(n_dec) > 0))}


def latency_eval(n_words: int = 2000, calls: int = 300) -> dict[str, Any]:
    torch.manual_seed(0)
    model = MiniBirdbrain(n_words, 19).eval()
    cat = Catalog.synthetic(n_words)
    mem = BirdbrainMemory(model, cat)
    now = datetime(2026, 12, 7, 18, 30, tzinfo=UTC)
    from birdcoach.state.learner_state import LearnerState
    from birdcoach.state.memory import InteractionEvent
    rng = np.random.default_rng(0)
    last = np.concatenate([[np.nan], now.timestamp() / 3600 - rng.uniform(1, 400, n_words)])
    st = LearnerState("u", rng.normal(size=40).astype(np.float32), "B2", now, 500, last,
                      rng.integers(0, 20, (n_words + 1, 2)).astype(np.float32))
    for _ in range(20):
        mem.diagnose(st, now, k=5)
    t_diag, t_step = [], []
    for _ in range(calls):
        t0 = time.perf_counter(); mem.diagnose(st, now, k=5); t_diag.append((time.perf_counter() - t0) * 1e3)
    ev = InteractionEvent(5, True, now)
    for _ in range(calls):
        t0 = time.perf_counter(); mem.step(st, ev); t_step.append((time.perf_counter() - t0) * 1e3)
    q = lambda a, p: float(np.quantile(a, p))  # noqa: E731
    return {"n_words": n_words, "diagnose_ms": {"p50": q(t_diag, .5), "p95": q(t_diag, .95)},
            "step_ms": {"p50": q(t_step, .5), "p95": q(t_step, .95)}}


def confusable_pairs(model: MiniBirdbrain, catalog: Catalog) -> list[dict[str, Any]]:
    e = model.lex_emb.weight[1:].detach().numpy()
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    sim = e @ e.T
    pos = {str(l): i for i, l in enumerate(catalog.lemma)}
    out = []
    for a, b in [("in", "on"), ("on", "at"), ("by", "with"), ("a", "an"), ("he", "she"), ("coffee", "tea")]:
        if a in pos and b in pos:
            row = sim[pos[a]].copy(); row[pos[a]] = -9
            rank = int((row > sim[pos[a], pos[b]]).sum()) + 1
            out.append({"pair": f"{a}/{b}", "cosine": float(sim[pos[a], pos[b]]), "rank_of_partner": rank})
    return out


def make_figures(fig_dir: Path, curve: list[dict[str, Any]], tdf: pd.DataFrame, p_raw: np.ndarray, p_cal: np.ndarray,
                 metrics: dict[str, Any]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    y = tdf["y"].to_numpy()
    files = []
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([c["epoch"] for c in curve], [c["val_auc"] for c in curve], marker="o")
    ax.set(xlabel="epoch", ylabel="val AUC", title="Learning curve"); fig.tight_layout(); fig.savefig(fig_dir / "learning_curve.png", dpi=120); plt.close(fig); files.append("learning_curve.png")
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fpr, tpr, _ = roc_curve(y, p_cal); ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y, p_cal):.3f}"); ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC (test)"); ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "roc.png", dpi=120); plt.close(fig); files.append("roc.png")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, p, t in ((axs[0], p_raw, "before temperature scaling"), (axs[1], p_cal, "after")):
        b = reliability_bins(p, y); ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.plot([x[0] for x in b], [x[1] for x in b], marker="o"); ax.set(title=t, xlabel="predicted")
    axs[0].set_ylabel("observed"); fig.tight_layout(); fig.savefig(fig_dir / "reliability.png", dpi=120); plt.close(fig); files.append("reliability.png")
    h = tdf[tdf["mask_h"] > 0]
    fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.hexbin(h["y_log2_h"], h["z"], gridsize=30, mincnt=1)
    ax.plot([-2, 12], [-2, 12], "r--", lw=.8); ax.set(xlabel="true log2 half-life (h)", ylabel="predicted", title="Half-life head (log scale)")
    fig.tight_layout(); fig.savefig(fig_dir / "halflife_pred_vs_true.png", dpi=120); plt.close(fig); files.append("halflife_pred_vs_true.png")
    names = [k for k in metrics["test"] if k != "overall"]
    fig, ax = plt.subplots(figsize=(7, 3.4)); ax.bar(names, [metrics["test"][n]["auc"] for n in names]); ax.axhline(0.8, color="r", ls="--", lw=.8)
    ax.set_ylim(0.5, 0.95); ax.set_ylabel("AUC"); plt.xticks(rotation=45, ha="right"); fig.tight_layout(); fig.savefig(fig_dir / "auc_by_slice.png", dpi=120); plt.close(fig); files.append("auc_by_slice.png")
    return files


def main() -> None:
    s = get_settings()
    P = s.processed_dir
    reg = ModelRegistry(s.models_dir)
    lm = reg.load()
    meta = json.loads((P / "meta.json").read_text())
    events = pd.read_parquet(P / "interaction_events.parquet", columns=["user_id", "event_idx", "history_correct", "history_wrong"])
    seq_all = _with_history(load_split(P, None), events)
    train, val, test = (seq_all[seq_all["split"] == k].reset_index(drop=True) for k in ("train", "val", "test"))
    ds = lambda df: LearnerSequenceDataset(df.drop(columns=["hc", "hw"]), lm.config["max_len"])  # noqa: E731
    vdf, tdf = predict_frame(lm.model, ds(val)), predict_frame(lm.model, ds(test))
    scaler = TemperatureScaler(); scaler.fit(vdf["logit"].to_numpy(), vdf["y"].to_numpy())
    p_cal, p_raw = scaler.transform(tdf["logit"].to_numpy()), 1 / (1 + np.exp(-tdf["logit"].to_numpy()))
    nn_metrics = all_metrics(tdf, p_cal)
    rows = tdf[["user_id", "event_idx", "y"]].merge(test, on=["user_id", "event_idx"], how="left")
    rows["dt_h"], rows["y"] = rows["dt_h"], rows["y"]
    base = baselines(train, rows.assign(y=tdf["y"].to_numpy()), meta["n_lex"])
    mem_cat = Catalog.load(P)
    mem = BirdbrainMemory(lm.model, mem_cat, lm.version, lm.extras.get("centroids"))
    store = StateStore(mem)
    store.bootstrap(load_split(P, None), pd.read_parquet(P / "interaction_events.parquet", columns=["user_id", "lexeme_id", "ts", "correct"]),
                    pd.read_parquet(P / "learners.parquet"), demo_rebase_to=datetime(2026, 12, 7, 18, 30, tzinfo=UTC))
    out = {
        "model_version": lm.version, "temperature": scaler.T, "neural": nn_metrics, "baselines": base,
        "scheduler": scheduler_eval(mem, store), "latency": latency_eval(), "confusable": confusable_pairs(lm.model, mem_cat),
        "cold_start_auc": nn_metrics["cold_start"]["auc"],
    }
    figs = make_figures(s.root / "reports" / "figures", lm.metrics["curve"], tdf, p_raw, p_cal, {"test": nn_metrics})
    out["figures"] = figs
    (s.root / "reports" / "model_eval.json").write_text(json.dumps(out, indent=2))
    o = nn_metrics["overall"]
    print(json.dumps({"neural": o, "hlr": base["hlr"], "logreg": base["logreg"], "scheduler": out["scheduler"], "latency": out["latency"], "confusable": out["confusable"]}, indent=2))


if __name__ == "__main__":
    main()
