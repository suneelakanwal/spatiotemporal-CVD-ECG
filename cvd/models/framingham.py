"""Networks for the Framingham task: feature encoder, patient-graph encoder and fusion."""
import torch
from torch import nn
from torch.nn import functional as F


class GATLayer(nn.Module):
    """Multi-head graph attention over a fixed-size neighbour table [nodes, k + 1]."""

    def __init__(self, d_in, d_out, heads, dropout):
        super().__init__()
        self.heads, self.d_out = heads, d_out
        self.W = nn.Linear(d_in, heads * d_out, bias=False)
        self.a_self = nn.Parameter(torch.empty(1, heads, d_out))
        self.a_nbr = nn.Parameter(torch.empty(1, heads, d_out))
        nn.init.xavier_uniform_(self.a_self)
        nn.init.xavier_uniform_(self.a_nbr)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, nbr):
        Wh = self.W(h).view(-1, self.heads, self.d_out)
        score = (Wh * self.a_self).sum(-1).unsqueeze(1) + (Wh * self.a_nbr).sum(-1)[nbr]
        att = F.softmax(F.leaky_relu(score, 0.2), dim=1)            # [nodes, k + 1, heads]
        return (self.drop(att).unsqueeze(-1) * Wh[nbr]).sum(1), att  # [nodes, heads, d_out]


class GraphEncoder(nn.Module):
    def __init__(self, d_in, hidden, heads, dropout):
        super().__init__()
        self.l1 = GATLayer(d_in, hidden // heads, heads, dropout)
        self.l2 = GATLayer(hidden, hidden, heads, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, nbr):
        h = self.drop(F.elu(self.l1(x, nbr)[0].flatten(1)))
        return F.elu(self.l2(h, nbr)[0].mean(1))


class MLPEncoder(nn.Module):
    def __init__(self, d_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ELU())

    def forward(self, x):
        return self.net(x)


class RepeatedBiLSTM(nn.Module):
    """Bi-LSTM over T identical copies of one static record (an ablation, not a time series)."""

    def __init__(self, d_in, hidden, repeats):
        super().__init__()
        self.repeats = repeats
        self.lstm = nn.LSTM(d_in, hidden // 2, batch_first=True, bidirectional=True)
        self.att = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(1).expand(-1, self.repeats, -1))
        return (F.softmax(self.att(out), dim=1) * out).sum(1)


class Fusion(nn.Module):
    """How graph vector g and feature vector x are combined.

    fixed: g + x                              global: two trainable scalars shared by all patients
    concat: linear map of [g, x]              scalar_gate: a*g + (1-a)*x, one a per patient
    feature_gate: a*g + (1-a)*x, one a per patient and hidden unit
    """

    def __init__(self, rule, hidden):
        super().__init__()
        self.rule = rule
        if rule == "global":
            self.w = nn.Parameter(torch.ones(2))
        elif rule in ("concat", "scalar_gate", "feature_gate"):
            self.map = nn.Linear(2 * hidden, 1 if rule == "scalar_gate" else hidden)
        elif rule != "fixed":
            raise ValueError(f"unknown fusion rule {rule}")

    def forward(self, g, x):
        """Returns the fused vector and the mean [graph, feature] weight of each patient."""
        both = torch.cat([g, x], 1)
        if self.rule == "concat":
            return self.map(both), None
        if self.rule in ("scalar_gate", "feature_gate"):
            a = torch.sigmoid(self.map(both))
            m = a.mean(1, keepdim=True)
            return a * g + (1 - a) * x, torch.cat([m, 1 - m], 1)
        w = self.w if self.rule == "global" else g.new_ones(2)
        return w[0] * g + w[1] * x, w.expand(len(g), 2)


class RiskNet(nn.Module):
    def __init__(self, d_in, net, dropout, encoder=None, graph=False, fusion=None, repeats=1):
        super().__init__()
        if bool(fusion) != bool(encoder and graph) or not (encoder or graph):
            raise ValueError("fusion is needed exactly when both encoders are used")
        h = net["hidden"]
        self.features = {None: lambda: None, "mlp": lambda: MLPEncoder(d_in, h, dropout),
                         "bilstm": lambda: RepeatedBiLSTM(d_in, h, repeats)}[encoder]()
        self.graph = GraphEncoder(d_in, h, net["heads"], dropout) if graph else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(h, 1))
        # Built last, so encoders and head start from the same weights under every fusion rule.
        self.fusion = Fusion(fusion, h) if fusion else None

    def forward(self, x, nbr=None):
        g = self.graph(x, nbr) if self.graph is not None else None
        f = self.features(x) if self.features is not None else None
        z, w = self.fusion(g, f) if self.fusion is not None else (g if f is None else f, None)
        return self.head(z).squeeze(1), w
