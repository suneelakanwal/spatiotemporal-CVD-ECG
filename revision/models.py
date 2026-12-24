"""GAT + Bi-LSTM + temporal attention + scalar-weighted fusion (Section 3.4 of the paper).

Both branches are implemented exactly as the manuscript describes them:
  * two-layer GAT, 4 x 64 (concatenated) -> 1 x 16                          Eq. (11)-(12)
  * three-layer Bi-LSTM, H = 64 (Framingham) or 32 (PTB-XL, shared by leads) Eq. (13)
  * additive temporal attention and projection back to R^H                  Eq. (14)-(17)
  * learnable scalars gamma, delta, then FC 128 -> FC 64                     Eq. (18)-(19)
The constructor flags only switch single components off for the ablation study.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ACT = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "prelu": nn.PReLU, "gelu": nn.GELU, "swish": nn.SiLU}


class DenseGATLayer(nn.Module):
    """Multi-head attention over a complete graph. x: (B, N, d_in)."""

    def __init__(self, d_in, d_out, heads, dropout, concat):
        super().__init__()
        self.h, self.d, self.concat = heads, d_out, concat
        self.W = nn.Linear(d_in, d_out * heads, bias=False)
        self.src = nn.Parameter(torch.empty(heads, d_out))
        self.dst = nn.Parameter(torch.empty(heads, d_out))
        for p in (self.src, self.dst):
            nn.init.xavier_uniform_(p)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, _ = x.shape
        Wh = self.W(x).view(B, N, self.h, self.d)
        e = F.leaky_relu((Wh * self.dst).sum(-1).unsqueeze(2) + (Wh * self.src).sum(-1).unsqueeze(1), 0.2)
        a = self.drop(e.softmax(dim=2))                          # (B, i, j, heads), normalised over j
        out = torch.einsum("bijh,bjhd->bihd", a, Wh)
        return F.elu(out.reshape(B, N, -1)) if self.concat else out.mean(2)


class SparseGATLayer(nn.Module):
    """The same operator on an edge list. Gaussian edge weights enter as a prior on the attention."""

    def __init__(self, d_in, d_out, heads, dropout, concat):
        super().__init__()
        self.h, self.d, self.concat = heads, d_out, concat
        self.W = nn.Linear(d_in, d_out * heads, bias=False)
        self.src = nn.Parameter(torch.empty(heads, d_out))
        self.dst = nn.Parameter(torch.empty(heads, d_out))
        for p in (self.src, self.dst):
            nn.init.xavier_uniform_(p)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_src, x_dst, j, i, w):
        """Edges j -> i with weight w; returns embeddings of the destination nodes and the attention."""
        n = x_dst.shape[0]
        Ws = self.W(x_src).view(-1, self.h, self.d)
        Wd = self.W(x_dst).view(-1, self.h, self.d)
        e = F.leaky_relu((Wd * self.dst).sum(-1)[i] + (Ws * self.src).sum(-1)[j], 0.2) + w.log().unsqueeze(1)
        top = torch.full((n, self.h), -1e30).scatter_reduce(0, i.unsqueeze(1).expand_as(e), e.detach(), "amax")
        ex = (e - top[i]).exp()
        a = ex / torch.zeros(n, self.h).index_add(0, i, ex)[i]
        out = torch.zeros(n, self.h, self.d).index_add(0, i, self.drop(a).unsqueeze(-1) * Ws[j])
        return (F.elu(out.reshape(n, -1)) if self.concat else out.mean(1)), a


class TemporalBranch(nn.Module):
    def __init__(self, d_in, H, layers, dropout, attention=True):
        super().__init__()
        self.attention = attention
        self.lstm = nn.LSTM(d_in, H, layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.norm = nn.LayerNorm(2 * H)
        if attention:
            self.Wh = nn.Linear(2 * H, 2 * H)
            self.v = nn.Linear(2 * H, 1, bias=False)
        self.proj = nn.Linear(2 * H, H)

    def forward(self, x):
        h = self.norm(self.lstm(x)[0])
        if self.attention:
            a = self.v(torch.tanh(self.Wh(h))).squeeze(-1).softmax(-1)
        else:
            a = torch.full(h.shape[:2], 1.0 / h.shape[1], dtype=h.dtype)
        return self.proj((a.unsqueeze(-1) * h).sum(1)), a


class FusionHead(nn.Module):
    """fusion = 'learnable' (proposed), 'fixed' (identical, scalars held at 1),
    'expand' (Configuration 4: single expansion layer), 'simple' (Configurations 1-3: single FC)."""

    def __init__(self, dz, dc, n_out, fusion, dropout, act):
        super().__init__()
        self.use_z, self.use_c = dz > 0, dc > 0
        s = torch.ones(2)
        self.scalars = nn.Parameter(s) if fusion == "learnable" else None
        d = dz + dc
        A = ACT[act]
        if fusion in ("learnable", "fixed"):
            self.fc = nn.Sequential(nn.Linear(d, 128), A(), nn.Dropout(dropout), nn.Linear(128, 64), A())
            d = 64
        else:
            k = 128 if fusion == "expand" else 64
            self.fc = nn.Sequential(nn.Linear(d, k), A(), nn.Dropout(dropout))
            d = k
        self.out = nn.Linear(d, n_out)

    def forward(self, z, c, return_features=False):
        if self.scalars is not None:
            z = self.scalars[0] * z if self.use_z else z
            c = self.scalars[1] * c if self.use_c else c
        f = self.fc(torch.cat([t for t in (z, c) if t is not None], -1))
        return (self.out(f), f) if return_features else self.out(f)


class FraminghamNet(nn.Module):
    def __init__(self, n_feat=15, H=64, gat_layers=2, lstm_layers=3, fusion="learnable", dropout=0.3,
                 attention=True, use_gat=True, use_lstm=True, act="relu"):
        super().__init__()
        self.use_gat, self.use_lstm, self.gat_layers = use_gat, use_lstm, gat_layers
        if use_gat:
            if gat_layers == 2:
                self.g1 = SparseGATLayer(n_feat, 64, 4, dropout, True)
                self.g2 = SparseGATLayer(256, 16, 1, dropout, False)
            else:
                self.g2 = SparseGATLayer(n_feat, 16, 4, dropout, False)
        if use_lstm:
            self.t = TemporalBranch(n_feat, H, lstm_layers, dropout, attention)
        self.head = FusionHead(16 * use_gat, H * use_lstm, 1, fusion, dropout, act)

    def forward(self, X, nodes, graph, W=5, **kw):
        z = c = None
        if self.use_gat:
            src1, j2, i2, w2 = graph.incoming(nodes)
            if self.gat_layers == 2:
                src0, j1, i1, w1 = graph.incoming(src1)
                h, _ = self.g1(X[src0], X[src1], j1, i1, w1)
            else:
                h = X[src1]
            # every node has a self-loop, so the targets are always among their own sources
            pos = torch.searchsorted(src1, nodes)
            z, self.last_attention = self.g2(h, h[pos], j2, i2, w2)
            self.last_edges = (src1[j2], i2)
        if self.use_lstm:
            c, _ = self.t(X[nodes].unsqueeze(1).expand(-1, W, -1))
        return self.head(z, c, **kw)


class ECGNet(nn.Module):
    def __init__(self, n_out=5, H=32, gat_layers=2, lstm_layers=3, fusion="learnable", dropout=0.3,
                 attention=True, use_gat=True, use_lstm=True, act="relu", lead_pool=False):
        """lead_pool=True replaces the plain mean over leads by a mean with learnable per-lead weights
        (initialised at 1, i.e. at the plain mean), so that the pooled vector keeps lead identity."""
        super().__init__()
        self.use_gat, self.use_lstm = use_gat, use_lstm
        self.gz = nn.Parameter(torch.ones(12, 16)) if lead_pool and use_gat else None
        self.gc = nn.Parameter(torch.ones(12, H)) if lead_pool and use_lstm else None
        if use_gat:
            self.gat = nn.Sequential(DenseGATLayer(2, 64, 4, dropout, True), DenseGATLayer(256, 16, 1, dropout, False)) \
                if gat_layers == 2 else DenseGATLayer(2, 16, 4, dropout, False)
        if use_lstm:
            self.t = TemporalBranch(1, H, lstm_layers, dropout, attention)
        self.head = FusionHead(16 * use_gat, H * use_lstm, n_out, fusion, dropout, act)

    def forward(self, x, nodes, return_attention=False, **kw):
        """x: (B, 200, 12) z-scored window; nodes: (B, 12, 2) lead mean and SD in standardised units."""
        z = c = a = None
        if self.use_gat:
            z = self.gat(nodes)
            z = (z if self.gz is None else z * self.gz).mean(1)
        if self.use_lstm:
            B, T, L = x.shape
            c, a = self.t(x.transpose(1, 2).reshape(B * L, T, 1))
            c, a = c.float().view(B, L, -1), a.float().view(B, L, T)
            c = (c if self.gc is None else c * self.gc).mean(1)
        out = self.head(z, c, **kw)
        return (out, a) if return_attention else out


def focal_bce(logit, y, alpha=0.75, gamma=2.0):
    """0.5 focal + 0.5 BCE, as in the original training code."""
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p = logit.sigmoid()
    pt = y * p + (1 - y) * (1 - p)
    at = y * alpha + (1 - y) * (1 - alpha)
    return (0.5 * at * (1 - pt) ** gamma * bce + 0.5 * bce).mean()


def focal_ce(logit, y, weight, gamma=2.0):
    """The categorical counterpart of focal_bce, with class weights."""
    ce = F.cross_entropy(logit, y, reduction="none")
    pt = (-ce).exp()
    w = weight[y]
    return ((0.5 * (1 - pt) ** gamma * ce + 0.5 * ce) * w).sum() / w.sum()


def n_params(m):
    return sum(p.numel() for p in m.parameters())
