"""The network described in the manuscript: GAT + Bi-LSTM with temporal attention + two learned fusion scalars.

Equation numbers are those of the manuscript. Points the manuscript leaves open are marked OPEN; the value used is the
usual default or, for the loss, the value in the authors' notebook. Nothing here is trained; see tests/test_gat_bilstm.py.
"""
import torch
from torch import nn
from torch.nn import functional as F


class GATLayer(nn.Module):
    """Graph attention over an edge list [2, edges] of (sender, receiver). Eq. 11 and Algorithm 1, lines 4-8.

    OPEN: every node also attends to itself, and each layer has a bias, as in the standard GAT.
    `weight` (one value per edge, optional) multiplies the attention before normalisation. Eq. 11 has no such term, so
    the main model does not use it.
    """

    def __init__(self, d_in, d_out, heads):
        super().__init__()
        self.heads, self.d_out = heads, d_out
        self.W = nn.Linear(d_in, heads * d_out, bias=False)
        self.a_receiver = nn.Parameter(torch.empty(heads, d_out))   # first half of the vector a
        self.a_sender = nn.Parameter(torch.empty(heads, d_out))     # second half
        self.bias = nn.Parameter(torch.zeros(heads * d_out))
        for p in (self.W.weight, self.a_receiver, self.a_sender):
            nn.init.xavier_uniform_(p)

    def forward(self, h, edges, weight=None):
        n = len(h)
        own = torch.arange(n, device=h.device)
        src, dst = torch.cat([edges[0], own]), torch.cat([edges[1], own])
        Wh = self.W(h).view(n, self.heads, self.d_out)
        e = F.leaky_relu((Wh * self.a_receiver).sum(-1)[dst] + (Wh * self.a_sender).sum(-1)[src], 0.2)
        if weight is not None:
            e = e + torch.cat([weight, weight.new_ones(n)]).log()[:, None]
        at = dst[:, None].expand_as(e)
        top = e.new_zeros(n, self.heads).scatter_reduce(0, at, e.detach(), "amax", include_self=False)
        e = (e - top[dst]).exp()
        alpha = e / e.new_zeros(n, self.heads).scatter_add(0, at, e)[dst]
        out = Wh.new_zeros(n, self.heads, self.d_out).index_add(0, dst, alpha.unsqueeze(-1) * Wh[src])
        return out.flatten(1) + self.bias, (src, dst, alpha)


class SpatialBranch(nn.Module):
    """Two GAT layers, 4 heads x 64 then 1 head x 16. ReLU follows each layer (Algorithm 1, line 6)."""

    def __init__(self, d_in, dropout):
        super().__init__()
        self.gat1, self.gat2, self.drop = GATLayer(d_in, 64, 4), GATLayer(256, 16, 1), nn.Dropout(dropout)

    def forward(self, x, edges, weight=None):
        h, a1 = self.gat1(x, edges, weight)
        z, a2 = self.gat2(self.drop(F.relu(h)), edges, weight)
        return F.relu(z), (a1, a2)


class TemporalBranch(nn.Module):
    """Three Bi-LSTM layers, LayerNorm, tanh attention over the steps, projection to H. Eq. 13-17."""

    def __init__(self, d_in, hidden, dropout, layers=3):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(2 * hidden)
        self.Wh, self.v = nn.Linear(2 * hidden, 2 * hidden), nn.Linear(2 * hidden, 1, bias=False)
        self.project = nn.Linear(2 * hidden, hidden)

    def forward(self, x):
        h = self.norm(self.lstm(x)[0])
        alpha = F.softmax(self.v(torch.tanh(self.Wh(h))).squeeze(-1), dim=1)   # [batch, steps]
        return self.project((alpha.unsqueeze(-1) * h).sum(1)), alpha


class FusionHead(nn.Module):
    """[gamma z ; delta c] -> 128 -> 64 -> output, ReLU after both layers. Eq. 18-21. Returns logits.

    OPEN: gamma and delta start at 1. learn_scales=False keeps them there (control model).
    """

    def __init__(self, hidden, n_out, learn_scales=True):
        super().__init__()
        if learn_scales:
            self.gamma, self.delta = nn.Parameter(torch.ones(())), nn.Parameter(torch.ones(()))
        else:
            self.register_buffer("gamma", torch.ones(()))
            self.register_buffer("delta", torch.ones(()))
        self.W1, self.W2, self.out = nn.Linear(16 + hidden, 128), nn.Linear(128, 64), nn.Linear(64, n_out)

    def forward(self, z, c):
        return self.out(F.relu(self.W2(F.relu(self.W1(torch.cat([self.gamma * z, self.delta * c], 1))))))


class FraminghamNet(nn.Module):
    """Patients are graph nodes. The Bi-LSTM reads `repeats` identical copies of one record, which is not a time series."""

    def __init__(self, n_features=15, repeats=5, dropout=0.3, learn_scales=True):
        super().__init__()
        self.repeats = repeats
        self.spatial = SpatialBranch(n_features, dropout)
        self.temporal = TemporalBranch(n_features, 64, dropout)
        self.fusion = FusionHead(64, 1, learn_scales)

    def forward(self, nodes, edges, target, weight=None):
        """nodes [patients, features]; target: rows to predict. Returns logits [targets] and the attention weights."""
        z, spatial = self.spatial(nodes, edges, weight)
        c, temporal = self.temporal(nodes[target].unsqueeze(1).expand(-1, self.repeats, -1))
        return self.fusion(z[target], c).squeeze(1), {"spatial": spatial, "temporal": temporal}


def lead_edges(batch, leads=12, device=None):
    """Complete lead graph for each window in the batch (self-connections are added in the GAT layer)."""
    i, j = torch.meshgrid(torch.arange(leads, device=device), torch.arange(leads, device=device), indexing="ij")
    pair = torch.stack([i[i != j], j[i != j]])
    return (pair[:, None] + leads * torch.arange(batch, device=device)[None, :, None]).flatten(1)


class PTBXLNet(nn.Module):
    """Leads are graph nodes. One Bi-LSTM is shared by the 12 leads; both branches average over the leads."""

    def __init__(self, n_out=5, dropout=0.3, learn_scales=True):
        super().__init__()
        self.spatial = SpatialBranch(2, dropout)
        self.temporal = TemporalBranch(1, 32, dropout)
        self.fusion = FusionHead(32, n_out, learn_scales)

    def forward(self, window, lead_features):
        """window [batch, steps, leads] (standardised); lead_features [batch, leads, 2] (mean, SD). Returns logits [batch, n_out]."""
        b, steps, leads = window.shape
        z, spatial = self.spatial(lead_features.flatten(0, 1), lead_edges(b, leads, window.device))
        c, temporal = self.temporal(window.transpose(1, 2).reshape(b * leads, steps, 1))
        z, c = z.view(b, leads, -1).mean(1), c.view(b, leads, -1).mean(1)
        return self.fusion(z, c), {"spatial": spatial, "temporal": temporal.view(b, leads, steps)}


def focal_bce(logits, y, alpha=0.75, focus=2.0, bce_share=0.5):
    """Table 2, "Focal + BCE". OPEN: the constants are not in the manuscript; these are the notebook's."""
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_true = torch.exp(-ce)
    focal = (alpha * y + (1 - alpha) * (1 - y)) * (1 - p_true) ** focus * ce
    return ((1 - bce_share) * focal + bce_share * ce).mean()
