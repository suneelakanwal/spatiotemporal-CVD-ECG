"""Mini-batch training of the manuscript's Framingham network and its ablations. Used by cvd/training/framingham.py.

Rows of Z: real training patients first, then synthetic ones. Only the real ones (S) can send messages in the graph, and
nobody who is being validated or tested can influence another patient.
"""
import copy

import numpy as np
import torch

from cvd.graphs.patients import patient_edges
from cvd.models.gat_bilstm import ConvBiLSTM, FraminghamNet, focal_bce


class TableConvBiLSTM(torch.nn.Module):
    """The 15 columns are read as a sequence of 15 steps, although their order has no meaning."""

    def __init__(self, dropout):
        super().__init__()
        self.net = ConvBiLSTM(1, 1, dropout=dropout)

    def forward(self, nodes, edges, target, weight=None):
        return self.net(nodes[target].unsqueeze(2)).squeeze(1), {}


class Neighbourhood:
    """Cuts out the part of the graph that two GAT layers need for a batch. The output for the batch is unchanged."""

    def __init__(self, edges, weight, n):
        order = np.argsort(edges[1], kind="stable")
        self.src, self.dst, self.w = edges[0][order], edges[1][order], weight[order]
        self.start = np.searchsorted(self.dst, np.arange(n + 1))
        self.place = np.empty(n, dtype=np.int64)

    def incoming(self, nodes):
        a, size = self.start[nodes], self.start[nodes + 1] - self.start[nodes]
        return np.repeat(a - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())

    def cut(self, batch):
        """(nodes, edges between them, position of the batch, edge weights)."""
        inner = np.unique(np.r_[batch, self.src[self.incoming(batch)]])
        e = self.incoming(inner)
        nodes = np.unique(np.r_[inner, self.src[e]])
        self.place[nodes] = np.arange(len(nodes))
        return nodes, self.place[np.stack([self.src[e], self.dst[e]])], self.place[batch], self.w[e]


class ManuscriptModel:
    """Same interface as the other models: fit(...), score(...), save(...)."""

    def __init__(self, spec, hp, cfg, seed):
        self.spec, self.hp, self.cfg, self.seed, self.metric = spec, hp, cfg, seed, "euclidean"
        self.options = spec.get("options", {})
        self.epochs, self.history = None, []

    def _graph(self, readers):
        return patient_edges(self.S, readers, self.cfg["k"], self.spec.get("neighbours", "nearest"), self.seed)

    def build(self, Z, S):
        self.S = S
        torch.manual_seed(self.seed)
        self.model = (TableConvBiLSTM(self.hp["dropout"]) if self.spec.get("network") == "conv_bilstm" else
                      FraminghamNet(Z.shape[1], dropout=self.hp["dropout"], **self.options))
        self.n_parameters = sum(p.numel() for p in self.model.parameters())
        return self

    def _forward(self, x, edges, target, weight):
        weight = torch.tensor(weight, dtype=torch.float) if self.spec.get("edge_weights") else None
        return self.model(x, torch.tensor(edges), torch.tensor(target), weight)[0]

    def fit(self, Z, y, S, validation=None, epochs=None):
        """Early stopping on `validation` = (rows, rows, y), or a fixed number of `epochs` for the final refit."""
        if (validation is None) == (epochs is None):
            raise ValueError("give either validation data or a fixed number of epochs")
        if not np.array_equal(Z[:len(S)], S):
            raise ValueError("real patients must come first")
        self.build(Z, S)
        share = np.bincount(y) / len(y)
        balance = torch.tensor(0.5 / share, dtype=torch.float) if self.spec["imbalance"] == "class_weight" else None
        loss_of = lambda s, t: focal_bce(s, t, weight=None if balance is None else balance[t.long()])
        x, t = torch.tensor(Z, dtype=torch.float), torch.tensor(y, dtype=torch.float)
        near = Neighbourhood(*self._graph(Z[len(S):]), len(Z))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=self.hp["weight_decay"])
        best, state, self.epochs, self.history = np.inf, None, epochs, []
        for epoch in range(1, (epochs or self.cfg["max_epochs"]) + 1):
            self.model.train()
            total = 0.0
            for batch in torch.randperm(len(Z)).split(self.cfg["batch"]):
                nodes, edges, target, weight = near.cut(batch.numpy())
                opt.zero_grad()
                loss = loss_of(self._forward(x[nodes], edges, target, weight), t[batch])
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            if not np.isfinite(total):
                raise RuntimeError("training loss is not finite")
            if not validation:
                self.history.append((epoch, total / len(Z), None))
                continue
            with torch.no_grad():
                v = loss_of(torch.tensor(self.score(validation[0])[0], dtype=torch.float), torch.tensor(validation[2], dtype=torch.float)).item()
            self.history.append((epoch, total / len(Z), v))
            if v < best:
                best, self.epochs, state = v, epoch, copy.deepcopy(self.model.state_dict())
            elif epoch - self.epochs >= self.cfg["patience"]:
                break
        if validation:
            if state is None:
                raise RuntimeError("validation loss was never finite")
            self.model.load_state_dict(state)
        return self

    @torch.no_grad()
    def score(self, Z, S=None):
        """Log-odds for held-out patients. The graph holds the real training patients and these readers, nobody else."""
        self.model.eval()
        n, (edges, weight) = len(self.S), self._graph(Z)
        x = torch.tensor(np.vstack([self.S, Z]), dtype=torch.float)
        return self._forward(x, edges, np.arange(n, n + len(Z)), weight).double().numpy(), None

    def save(self, folder):
        torch.save({"state": self.model.state_dict(), "hp": self.hp, "options": self.options, "senders": self.S}, folder / "checkpoint.pt")
