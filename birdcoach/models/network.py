"""Mini-Birdbrain: GRU/LSTM deep knowledge tracing with a recall head and a log2-half-life head."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

Z_MIN, Z_MAX = -2.0, 12.7  # 15 minutes .. ~274 days in log2 hours


class MiniBirdbrain(nn.Module):
    def __init__(
        self, n_lex: int, n_skill: int, hidden: int = 40, rnn: str = "gru", lex_dim: int = 32, use_behaviour: bool = True
    ) -> None:
        super().__init__()
        self.n_lex, self.hidden, self.rnn_type, self.use_behaviour = n_lex, hidden, rnn, use_behaviour
        self.lex_dim = lex_dim
        self.lex_emb = nn.Embedding(n_lex + 1, lex_dim, padding_idx=0)
        self.skill_emb = nn.Embedding(n_skill + 1, 12, padding_idx=0)
        self.fmt_emb = nn.Embedding(4, 4, padding_idx=0)
        self.stype_emb = nn.Embedding(4, 3, padding_idx=0)
        self.client_emb = nn.Embedding(4, 3, padding_idx=0)
        d_in = lex_dim + 12 + 4 + 3 + 3 + 1 + 6  # = 61 for lex_dim=32
        self.in_proj = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU())
        rnn_cls = nn.GRU if rnn == "gru" else nn.LSTM
        self.rnn = rnn_cls(64, hidden, num_layers=1, batch_first=True)
        q_dim = lex_dim + 4 + 1 + 2  # next-lexeme emb + next-format emb + next dt + next-lexeme exposure counts
        self.head_recall = nn.Sequential(nn.Linear(hidden + q_dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_halflife = nn.Sequential(nn.Linear(hidden + lex_dim + 2, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.constant_(self.head_halflife[-1].bias, 5.0)  # start near the mean log2 half-life (~32 h)
        self.register_buffer("temperature", torch.ones(()))

    # -- encoding -----------------------------------------------------------------------------------------
    def _step_inputs(self, lex, skill, fmt, stype, client, prev_correct, cont) -> torch.Tensor:  # type: ignore[no-untyped-def]
        if not self.use_behaviour:
            cont = cont.clone()
            cont[..., 1:] = 0.0
        x = torch.cat(
            [self.lex_emb(lex), self.skill_emb(skill), self.fmt_emb(fmt), self.stype_emb(stype), self.client_emb(client),
             prev_correct.unsqueeze(-1), cont], dim=-1)
        return self.in_proj(x)

    def encode(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self._step_inputs(b["lex"], b["skill"], b["fmt"], b["stype"], b["client"], b["prev_correct"], b["cont"])
        T = x.shape[1]
        packed = pack_padded_sequence(x, b["lengths"].cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        h_all, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return h_all  # [B, T, hidden]

    def forward(self, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.encode(b)
        nl = self.lex_emb(b["nlex"])
        q = torch.cat([nl, self.fmt_emb(b["nfmt"]), b["ndt"].unsqueeze(-1), b["nhist"]], dim=-1)
        logits = self.head_recall(torch.cat([h, q], -1)).squeeze(-1)
        z = self.head_halflife(torch.cat([h, nl, b["nhist"]], -1)).squeeze(-1).clamp(Z_MIN, Z_MAX)
        return {"logits": logits, "z": z, "h_all": h}

    # -- single-step state update (serving) ---------------------------------------------------------------
    @torch.inference_mode()
    def step_state(self, h_prev: torch.Tensor, lex: int, skill: int, fmt: int, stype: int, client: int,
                   correct: float, cont: list[float]) -> torch.Tensor:
        if self.rnn_type != "gru":
            raise NotImplementedError("serving state store supports GRU only (LSTM needs (h, c))")
        t = lambda v: torch.tensor([[v]], dtype=torch.long)  # noqa: E731
        x = self._step_inputs(t(lex), t(skill), t(fmt), t(stype), t(client),
                              torch.tensor([[correct]], dtype=torch.float32),
                              torch.tensor([[cont]], dtype=torch.float32))
        _, h_new = self.rnn(x, h_prev.reshape(1, 1, -1))
        return h_new.reshape(-1)

    @torch.inference_mode()
    def halflife_all(self, h: torch.Tensor, hist: torch.Tensor, lex_ids: torch.Tensor | None = None) -> torch.Tensor:
        """z = log2 h for every lexeme given one 40-D state and per-lexeme exposure features [L, 2]: one matmul."""
        emb = self.lex_emb.weight[1:] if lex_ids is None else self.lex_emb(lex_ids)
        z = self.head_halflife(torch.cat([h.reshape(1, -1).expand(emb.shape[0], -1), emb, hist], -1)).squeeze(-1)
        return z.clamp(Z_MIN, Z_MAX)
