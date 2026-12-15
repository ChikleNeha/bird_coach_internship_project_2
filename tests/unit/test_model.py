import numpy as np
import torch

from birdcoach.models.calibration import TemperatureScaler, ece
from birdcoach.models.dataset import collate_padded
from birdcoach.models.losses import composite_loss, masked_bce
from birdcoach.models.network import MiniBirdbrain


def item(L, seed=0, n_lex=30):
    r = np.random.default_rng(seed)
    f = lambda hi, dt=np.int64: r.integers(1, hi, L).astype(dt)  # noqa: E731
    return {"lex": f(n_lex, np.int32), "skill": f(5, np.int16), "fmt": f(4, np.int8), "stype": f(4, np.int8), "client": f(4, np.int8),
            "correct": r.integers(0, 2, L).astype(np.int8), "dt_feat": r.random(L).astype(np.float32), "lat_z": r.normal(size=L).astype(np.float32),
            "hint_peek": np.zeros(L, np.float32), "abandoned": np.zeros(L, np.float32), "streak5": np.zeros(L, np.float32),
            "pos_sess": r.random(L).astype(np.float32), "dt_h": r.random(L).astype(np.float32) * 50, "p_obs": r.random(L).astype(np.float32),
            "y_log2_h": r.random(L).astype(np.float32) * 6, "mask_h": r.integers(0, 2, L).astype(np.int8), "cold": np.zeros(L, np.int8),
            "event_idx": np.arange(L), "hc_f": r.random(L).astype(np.float32), "hw_f": r.random(L).astype(np.float32),
            "user_id": np.array([f"u{seed}"]), "cefr": np.array([0])}


def model():
    torch.manual_seed(0)
    return MiniBirdbrain(30, 5).eval()


def test_padding_invariance():
    m = model()
    short = collate_padded([item(8, 1)])
    padded = collate_padded([item(8, 1), item(20, 2)])
    a, b = m(short), m(padded)
    assert torch.allclose(a["logits"][0, :7], b["logits"][0, :7], atol=1e-5)
    assert torch.allclose(a["z"][0, :7], b["z"][0, :7], atol=1e-5)


def test_mask_excludes_last_step_and_padding():
    b = collate_padded([item(8, 1), item(20, 2)])
    assert b["mask"][0].sum() == 7 and b["mask"][1].sum() == 19 and b["mask"][0, 7:].sum() == 0


def test_loss_ignores_masked_positions():
    m = model()
    b = collate_padded([item(8, 1), item(12, 2)])
    out = m(b)
    l1, _ = composite_loss(out, b)
    b2 = dict(b)
    b2["y"] = b["y"].clone(); b2["y"][b["mask"] == 0] = 1 - b2["y"][b["mask"] == 0]  # flip only masked labels
    l2, _ = composite_loss(out, b2)
    assert torch.allclose(l1, l2)
    assert masked_bce(out["logits"], b["y"], torch.zeros_like(b["mask"])).item() == 0.0


def test_incremental_step_matches_full_encode():
    """Serving (one GRU step at a time) must equal the batch encoder's last state."""
    m = model()
    it = item(10, 3)
    b = collate_padded([it])
    h_full = m.encode(b)[0, -1]
    h = torch.zeros(40)
    for t in range(10):
        cont = [float(it[c][t]) for c in ("dt_feat", "lat_z", "hint_peek", "abandoned", "streak5", "pos_sess")]
        h = m.step_state(h, int(it["lex"][t]), int(it["skill"][t]), int(it["fmt"][t]), int(it["stype"][t]), int(it["client"][t]), float(it["correct"][t]), cont)
    assert torch.allclose(h, h_full, atol=1e-5)


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = MiniBirdbrain(30, 5)
    b = collate_padded([item(16, 4), item(16, 5)])
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(150):
        loss, _ = composite_loss(m(b), b)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or loss.item()
    assert loss.item() < 0.5 * first


def test_ece_perfect_and_temperature_fix():
    y = (np.random.default_rng(0).random(5000) < 0.7).astype(float)
    assert ece(np.full(5000, 0.7), y) < 0.02
    logits = np.where(y == 1, 1.0, -1.0) * 0 + np.random.default_rng(1).normal(0.8, 1.0, 5000) * 4  # overconfident
    y2 = (np.random.default_rng(2).random(5000) < 1 / (1 + np.exp(-logits / 4))).astype(float)
    sc = TemperatureScaler(); T = sc.fit(logits, y2)
    assert 3 < T < 5 and ece(sc.transform(logits), y2) < ece(1 / (1 + np.exp(-logits)), y2)
