"""Learned scorers: B1 BPR-MF (Rendle et al., 2009), B2 LightGCN (He et al., 2020) and the
proposed content-aware scorer (LightGCN + content, proposal section 6, "Encode" and "Score").

Both are trained with the BPR loss on (user, positive, sampled negative) triples
and L2 regularization on the embeddings used in the batch (as in LightGCN's paper).
Model selection uses validation NDCG@10 only (early stopping, patience in evaluations).
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from . import metrics as M
from .evaluate import Split, topk_from_scores


def _sparse_tensor(m: sp.coo_matrix) -> torch.Tensor:  # noqa: D103
    idx = torch.from_numpy(np.vstack([m.row, m.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(m.data.astype(np.float32)),
                                   m.shape).coalesce()


class MF(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)

    def final(self):
        return self.user.weight, self.item.weight


class LightGCN(MF):
    """Embeddings propagated over the normalized user-item graph, layer mean."""

    def __init__(self, n_users, n_items, dim, layers, history: sp.csr_matrix):
        super().__init__(n_users, n_items, dim)
        self.layers, self.U = layers, n_users
        R = history.tocoo()
        A = sp.bmat([[None, R], [R.T, None]]).tocsr()
        deg = np.asarray(A.sum(axis=1)).ravel()
        d = np.power(np.maximum(deg, 1e-12), -0.5)
        d[deg == 0] = 0
        self.A = _sparse_tensor((sp.diags(d) @ A @ sp.diags(d)).tocoo())
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)

    def final(self):
        e = torch.cat([self.user.weight, self.item.weight])
        acc = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.A, e)
            acc.append(e)
        e = torch.stack(acc).mean(0)
        return e[:self.U], e[self.U:]


class ContentLightGCN(LightGCN):
    """Proposed scorer: LightGCN whose layer-0 item embedding is ID + MLP(content).

    content x_i = [Sentence-BERT text vector | one-hot cuisine | multi-hot course tags].
    The MLP fuses x_i into a d-dim vector f(x_i) (d = 64 in the chosen configuration; this
    vector is also the item vector of the bridge term). Content dropout in the style of
    DropoutNet (Volkovs et al., 2017): during training, each item's ID embedding is set to
    zero with probability p at every step, so the item must be scored from f(x_i) alone.
    """

    def __init__(self, n_users, n_items, dim, layers, history, content: np.ndarray,
                 dropout: float, hidden: int = 256):
        super().__init__(n_users, n_items, dim, layers, history)
        self.register_buffer("x", torch.from_numpy(content.astype(np.float32)))
        self.mlp = nn.Sequential(nn.Linear(content.shape[1], hidden), nn.ReLU(),
                                 nn.Linear(hidden, dim))
        self.p = dropout

    def content_vec(self):
        return self.mlp(self.x)

    def final(self):
        ids = self.item.weight
        if self.training and self.p > 0:
            keep = (torch.rand(ids.shape[0], 1, device=ids.device) >= self.p).float()
            ids = ids * keep
        e = torch.cat([self.user.weight, ids + self.content_vec()])
        acc = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.A, e)
            acc.append(e)
        e = torch.stack(acc).mean(0)
        return e[:self.U], e[self.U:]


class Trainer:
    """Fits a scorer with BPR; keeps the epoch with the best validation NDCG@10."""

    def __init__(self, kind="lightgcn", dim=64, layers=2, lr=1e-3, l2=1e-4, batch=2048,
                 epochs=300, eval_every=5, patience=10, seed=0, log=print, max_minutes=None,
                 device=None, dropout=0.5, content=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = dict(kind=kind, dim=dim, layers=layers, lr=lr, l2=l2, batch=batch,
                        epochs=epochs, eval_every=eval_every, patience=patience, seed=seed)
        if kind == "content":
            self.cfg["dropout"] = dropout
            if content is None:
                raise ValueError("the content scorer needs item content features")
        self.content = content
        self.log, self.max_minutes = log, max_minutes
        self.history_log = []

    def _build(self, split):
        c = self.cfg
        if c["kind"] == "bpr":
            return MF(split.n_users, split.n_items, c["dim"]).to(self.device)
        if c["kind"] == "content":
            m = ContentLightGCN(split.n_users, split.n_items, c["dim"], c["layers"],
                                split.history, self.content, c["dropout"])
        else:
            m = LightGCN(split.n_users, split.n_items, c["dim"], c["layers"], split.history)
        m.A = m.A.to(self.device)
        return m.to(self.device)

    @torch.no_grad()
    def _val_ndcg(self, split, val_targets):
        """Validation NDCG@10 / Recall@10 with the same full-ranking rule, on the GPU."""
        self.model.eval()
        U, I = self.model.final()
        H = split.history
        ranks = np.zeros(split.n_users, dtype=np.int64)
        for s in range(0, split.n_users, 2048):
            u = np.arange(s, min(s + 2048, split.n_users))
            sc = U[torch.from_numpy(u).to(self.device)] @ I.T
            sub = H[u].tocoo()
            sc[torch.from_numpy(sub.row).to(self.device),
               torch.from_numpy(sub.col).to(self.device)] = -float("inf")
            top = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            ranks[u] = M.ranks_of_targets(top, val_targets[u])
        return float(M.ndcg_at_k(ranks, 10).mean()), float(M.recall_at_k(ranks, 10).mean())

    @torch.no_grad()
    def _embeddings(self):
        self.model.eval()
        u, i = self.model.final()
        return u.cpu().numpy(), i.cpu().numpy()

    def fit(self, split: Split, val_targets: np.ndarray):
        c = self.cfg
        torch.manual_seed(c["seed"])
        self.log(f"  device {self.device}, config {c}")
        rng = np.random.default_rng(c["seed"])
        self.model = self._build(split)
        opt = torch.optim.Adam(self.model.parameters(), lr=c["lr"])
        H = split.history.tocoo()
        users, pos = H.row.astype(np.int64), H.col.astype(np.int64)
        Hcsr = split.history.tocsr()
        best, best_state, bad = -1.0, None, 0
        # training time, not wall time: a gap > 3 min between epochs (no epoch takes that long)
        # means the computer slept, and the gap is not counted against the time budget
        active, t_last = 0.0, time.time()
        for ep in range(1, c["epochs"] + 1):
            self.model.train()
            perm = rng.permutation(len(users))
            neg = rng.integers(0, split.n_items, size=len(users))
            # resample negatives that are positives (one pass covers almost all cases)
            for _ in range(3):
                clash = np.asarray(Hcsr[users, neg]).ravel() > 0
                if not clash.any():
                    break
                neg[clash] = rng.integers(0, split.n_items, size=int(clash.sum()))
            total = 0.0
            for s in range(0, len(perm), c["batch"]):
                b = perm[s:s + c["batch"]]
                u, p, n = (torch.from_numpy(x[b]).to(self.device) for x in (users, pos, neg))
                U, I = self.model.final()
                eu, ep_, en = U[u], I[p], I[n]
                x = (eu * ep_).sum(1) - (eu * en).sum(1)
                loss = -torch.nn.functional.logsigmoid(x).mean()
                e0u, e0p, e0n = self.model.user(u), self.model.item(p), self.model.item(n)
                reg = c["l2"] * 0.5 * (e0u.pow(2).sum() + e0p.pow(2).sum()
                                       + e0n.pow(2).sum()) / len(b)
                opt.zero_grad()
                (loss + reg).backward()
                opt.step()
                total += loss.item() * len(b)
            if ep % c["eval_every"] == 0 or ep == c["epochs"]:
                ndcg, rec = self._val_ndcg(split, val_targets)
            now = time.time()
            active += min(now - t_last, 180.0)
            t_last = now
            if ep % c["eval_every"] == 0 or ep == c["epochs"]:
                mins = active / 60
                self.history_log.append(dict(epoch=ep, loss=total / len(users),
                                             val_ndcg10=ndcg, val_recall10=rec, minutes=mins))
                self.log(f"  ep {ep:3d} loss {total/len(users):.4f} valNDCG@10 {ndcg:.4f} "
                         f"valRecall@10 {rec:.4f} ({mins:.1f} min)")
                if ndcg > best:
                    best, bad = ndcg, 0
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    self.best_epoch = ep
                else:
                    bad += 1
                    if bad >= c["patience"]:
                        break
                if self.max_minutes and mins > self.max_minutes:
                    self.log("  time budget reached")
                    break
        self.model.load_state_dict(best_state)
        self.best_val_ndcg10 = best
        self.U_emb, self.I_emb = self._embeddings()
        if c["kind"] == "content":
            with torch.no_grad():
                self.content_emb = self.model.content_vec().cpu().numpy()
        return self

    # harness interface
    def scores(self, users):
        return self.U_emb[users] @ self.I_emb.T

    def recommend(self, users, k, split):
        return topk_from_scores(self.scores(users), split.history[users], k)
