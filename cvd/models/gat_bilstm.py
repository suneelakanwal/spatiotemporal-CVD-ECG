"""The network described in the manuscript: GAT + Bi-LSTM with temporal attention + two learned fusion scalars.

Equation numbers are those of the manuscript. Points the manuscript leaves open are marked OPEN; the value used is the
usual default or, for the loss, the value in the authors' notebook. See tests/test_gat_bilstm.py.

The default arguments give the manuscript's network. Every other argument value is an ablation and changes one thing.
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
    """Two GAT layers, 4 heads x 64 then 1 head x 16. ReLU follows each layer (Algorithm 1, line 6).

    layers=1 keeps only the output layer (1 head x 16), for the manuscript's Configuration 1.
    """

    def __init__(self, d_in, dropout, layers=2):
        super().__init__()
        self.gat1 = GATLayer(d_in, 64, 4) if layers == 2 else None
        self.gat2, self.drop = GATLayer(256 if layers == 2 else d_in, 16, 1), nn.Dropout(dropout)

    def forward(self, x, edges, weight=None):
        if self.gat1 is None:
            z, a = self.gat2(x, edges, weight)
            return F.relu(z), (a,)
        h, a1 = self.gat1(x, edges, weight)
        z, a2 = self.gat2(self.drop(F.relu(h)), edges, weight)
        return F.relu(z), (a1, a2)


class TemporalBranch(nn.Module):
    """Three Bi-LSTM layers, LayerNorm, tanh attention over the steps, projection to H. Eq. 13-17.

    attention=False replaces the attention by the plain mean over the steps.
    """

    def __init__(self, d_in, hidden, dropout, layers=3, attention=True):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0.)
        self.norm = nn.LayerNorm(2 * hidden)
        self.attention = attention
        if attention:
            self.Wh, self.v = nn.Linear(2 * hidden, 2 * hidden), nn.Linear(2 * hidden, 1, bias=False)
        self.project = nn.Linear(2 * hidden, hidden)

    def forward(self, x):
        h = self.norm(self.lstm(x)[0])
        if self.attention:
            alpha = F.softmax(self.v(torch.tanh(self.Wh(h))).squeeze(-1), dim=1)   # [batch, steps]
        else:
            alpha = h.new_full(h.shape[:2], 1 / h.shape[1])
        return self.project((alpha.unsqueeze(-1) * h).sum(1)), alpha


class RecordMLP(nn.Module):
    """Replaces the Bi-LSTM branch: two dense layers on the single record, with the same output size."""

    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 2 * hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * hidden, hidden))

    def forward(self, x):
        return self.net(x[:, 0]), None          # all steps are the same record


class FusionHead(nn.Module):
    """[gamma z ; delta c] -> 128 -> 64 -> output, ReLU after both layers. Eq. 18-21. Returns logits.

    OPEN: gamma and delta start at 1. learn_scales=False keeps them there (control model).
    z=False or c=False: that branch does not exist. dense=1: one layer to 64 instead of 128 -> 64 (Configurations 1-3).
    """

    def __init__(self, hidden, n_out, learn_scales=True, z=True, c=True, dense=2):
        super().__init__()
        if learn_scales:
            self.gamma, self.delta = nn.Parameter(torch.ones(())), nn.Parameter(torch.ones(()))
        else:
            self.register_buffer("gamma", torch.ones(()))
            self.register_buffer("delta", torch.ones(()))
        size = 16 * z + hidden * c
        if not size:
            raise ValueError("at least one branch is needed")
        self.W1 = nn.Linear(size, 128 if dense == 2 else 64)
        self.W2 = nn.Linear(128, 64) if dense == 2 else None
        self.out = nn.Linear(64, n_out)

    def forward(self, z, c):
        parts = [scale * v for scale, v in ((self.gamma, z), (self.delta, c)) if v is not None]
        h = F.relu(self.W1(torch.cat(parts, 1)))
        return self.out(h if self.W2 is None else F.relu(self.W2(h)))


class FraminghamNet(nn.Module):
    """Patients are graph nodes. The Bi-LSTM reads `repeats` identical copies of one record, which is not a time series."""

    def __init__(self, n_features=15, repeats=5, dropout=0.3, learn_scales=True, graph=True, sequence="bilstm",
                 attention=True, gat_layers=2, lstm_layers=3, dense=2):
        super().__init__()
        self.repeats = repeats
        self.spatial = SpatialBranch(n_features, dropout, gat_layers) if graph else None
        self.temporal = {"bilstm": lambda: TemporalBranch(n_features, 64, dropout, layers=lstm_layers, attention=attention),
                         "mlp": lambda: RecordMLP(n_features, 64, dropout)}[sequence]()
        self.fusion = FusionHead(64, 1, learn_scales and graph, z=graph, dense=dense)

    def forward(self, nodes, edges, target, weight=None):
        """nodes [patients, features]; target: rows to predict. Returns logits [targets] and the attention weights."""
        z, spatial = None, None
        if self.spatial is not None:
            z, spatial = self.spatial(nodes, edges, weight)
            z = z[target]
        c, temporal = self.temporal(nodes[target].unsqueeze(1).expand(-1, self.repeats, -1))
        return self.fusion(z, c).squeeze(1), {"spatial": spatial, "temporal": temporal}


def lead_edges(batch, leads=12, device=None):
    """Complete lead graph for each window in the batch (self-connections are added in the GAT layer)."""
    i, j = torch.meshgrid(torch.arange(leads, device=device), torch.arange(leads, device=device), indexing="ij")
    pair = torch.stack([i[i != j], j[i != j]])
    return (pair[:, None] + leads * torch.arange(batch, device=device)[None, :, None]).flatten(1)


class PTBXLNet(nn.Module):
    """Leads are graph nodes. One Bi-LSTM is shared by the 12 leads; both branches average over the leads.

    lead_identity=True adds twelve 0/1 inputs that name the lead, in both branches. Without it, the network gives the same
    answer for any order of the leads.
    """

    def __init__(self, n_out=5, dropout=0.3, learn_scales=True, graph=True, sequence=True, attention=True,
                 gat_layers=2, lstm_layers=3, dense=2, lead_identity=False):
        super().__init__()
        extra = 12 if lead_identity else 0
        self.lead_identity = lead_identity
        self.spatial = SpatialBranch(2 + extra, dropout, gat_layers) if graph else None
        self.temporal = TemporalBranch(1 + extra, 32, dropout, lstm_layers, attention) if sequence else None
        self.fusion = FusionHead(32, n_out, learn_scales and graph and sequence, z=graph, c=sequence, dense=dense)

    def forward(self, window, lead_features):
        """window [batch, steps, leads] (standardised); lead_features [batch, leads, 2] (mean, SD). Returns logits [batch, n_out]."""
        b, steps, leads = window.shape
        z = c = spatial = temporal = None
        name = torch.eye(leads, device=window.device, dtype=window.dtype).repeat(b, 1) if self.lead_identity else None
        if self.spatial is not None:
            x = lead_features.flatten(0, 1)
            z, spatial = self.spatial(x if name is None else torch.cat([x, name], 1), lead_edges(b, leads, window.device))
            z = z.view(b, leads, -1).mean(1)
        if self.temporal is not None:
            x = window.transpose(1, 2).reshape(b * leads, steps, 1)
            c, temporal = self.temporal(x if name is None else torch.cat([x, name[:, None].expand(-1, steps, -1)], 2))
            c, temporal = c.view(b, leads, -1).mean(1), temporal.view(b, leads, steps)
        return self.fusion(z, c), {"spatial": spatial, "temporal": temporal}


class ConvBiLSTM(nn.Module):
    """CNN-BiLSTM baseline: two convolution blocks, one Bi-LSTM layer, mean over the steps. Input [batch, steps, channels].

    There is no single published CNN-BiLSTM for these data. The sizes are fixed here in advance and are not tuned.
    """

    def __init__(self, channels, n_out, hidden=64, dropout=0.3):
        super().__init__()
        block = lambda a, b, k: [nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2)]
        self.conv = nn.Sequential(*block(channels, 64, 5), *block(64, 128, 3), nn.Dropout(dropout))
        self.lstm = nn.LSTM(128, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_out))

    def forward(self, x):
        return self.out(self.lstm(self.conv(x.transpose(1, 2)).transpose(1, 2))[0].mean(1))


def focal_bce(logits, y, alpha=0.75, focus=2.0, bce_share=0.5, weight=None):
    """Table 2, "Focal + BCE". OPEN: the constants are not in the manuscript; these are the notebook's."""
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_true = torch.exp(-ce)
    focal = (alpha * y + (1 - alpha) * (1 - y)) * (1 - p_true) ** focus * ce
    loss = (1 - bce_share) * focal + bce_share * ce
    return (loss if weight is None else loss * weight).mean()
