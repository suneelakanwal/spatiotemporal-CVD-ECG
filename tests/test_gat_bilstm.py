"""Does the implemented network equal the one in the manuscript? Random numbers only; nothing is trained.

Three independent checks: shapes, parameter counts worked out by hand, and the forward pass recomputed in NumPy with
plain loops from the published equations. If PyTorch Geometric is installed, its GAT layer is compared as well.
"""
import numpy as np
import pytest
import torch

from cvd.models.gat_bilstm import FraminghamNet, GATLayer, PTBXLNet, focal_bce, lead_edges

torch.manual_seed(0)
count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
arr = lambda p: p.detach().double().numpy()
relu = lambda a: np.maximum(a, 0)
lin = lambda layer, x: x @ arr(layer.weight).T + (arr(layer.bias) if layer.bias is not None else 0)
softmax = lambda e: np.exp(e - e.max()) / np.exp(e - e.max()).sum()
sig = lambda a: 1 / (1 + np.exp(-a))

# (layer, count worked out by hand)
def by_hand(F, lstm_in, H, C):
    gat = lambda i, o, k: i * o * k + 2 * o * k + o * k                       # W, both halves of a, bias
    lstm = lambda i: 2 * 4 * (i * H + H * H + 2 * H)                          # 2 directions, 4 gates, two biases in PyTorch
    return {"spatial.gat1": gat(F, 64, 4), "spatial.gat2": gat(256, 16, 1),
            "temporal.lstm": lstm(lstm_in) + 2 * lstm(2 * H), "temporal.norm": 4 * H,
            "temporal.Wh": 2 * H * 2 * H + 2 * H, "temporal.v": 2 * H, "temporal.project": 2 * H * H + H,
            "fusion.W1": (16 + H) * 128 + 128, "fusion.W2": 128 * 64 + 64, "fusion.out": 64 * C + C}


@pytest.mark.parametrize("net,args,total", [(FraminghamNet, (15, 15, 64, 1), 292_723), (PTBXLNet, (2, 1, 32, 5), 85_847)])
def test_parameter_counts_layer_by_layer(net, args, total):
    m, hand = net(), by_hand(*args)
    assert {k: count(m.get_submodule(k)) for k in hand} == hand
    assert count(m) == sum(hand.values()) + 2 == total                        # + gamma and delta
    assert count(net(learn_scales=False)) == total - 2


@pytest.mark.parametrize("net,H,C", [(FraminghamNet(), 64, 1), (PTBXLNet(), 32, 5)])
def test_layers_and_settings_are_those_of_the_manuscript(net, H, C):
    s, t, f = net.spatial, net.temporal, net.fusion
    assert (s.gat1.heads, s.gat1.d_out, s.gat2.heads, s.gat2.d_out, s.drop.p) == (4, 64, 1, 16, .3)
    assert (t.lstm.num_layers, t.lstm.hidden_size, t.lstm.bidirectional, t.lstm.dropout) == (3, H, True, .3)
    assert (t.norm.normalized_shape, tuple(t.Wh.weight.shape), tuple(t.v.weight.shape), tuple(t.project.weight.shape)) == ((2 * H,), (2 * H, 2 * H), (1, 2 * H), (H, 2 * H))
    assert (tuple(f.W1.weight.shape), tuple(f.W2.weight.shape), tuple(f.out.weight.shape)) == ((128, 16 + H), (64, 128), (C, 64))
    assert f.gamma.shape == f.delta.shape == () and f.gamma == f.delta == 1


def sizes(m, names, *inputs):
    seen, hooks = {}, []
    for n in names:
        hooks.append(m.get_submodule(n).register_forward_hook(lambda _, i, o, n=n: seen.update({n: (tuple(i[0].shape), tuple((o[0] if isinstance(o, tuple) else o).shape))})))
    out = m.eval()(*inputs)
    [h.remove() for h in hooks]
    return seen, out


LAYERS = ["spatial.gat1", "spatial.gat2", "temporal.lstm", "temporal.norm", "temporal.project", "fusion.W1", "fusion.W2", "fusion.out"]


def test_framingham_tensor_sizes():
    seen, (y, a) = sizes(FraminghamNet(), LAYERS, torch.randn(40, 15), torch.randint(0, 40, (2, 90)), torch.arange(8))
    assert [seen[n] for n in LAYERS] == [((40, 15), (40, 256)), ((40, 256), (40, 16)), ((8, 5, 15), (8, 5, 128)), ((8, 5, 128), (8, 5, 128)),
                                         ((8, 128), (8, 64)), ((8, 80), (8, 128)), ((8, 128), (8, 64)), ((8, 64), (8, 1))]
    assert y.shape == (8,) and a["temporal"].shape == (8, 5)


def test_ptbxl_tensor_sizes():
    seen, (y, a) = sizes(PTBXLNet(), LAYERS, torch.randn(3, 200, 12), torch.randn(3, 12, 2))
    assert [seen[n] for n in LAYERS] == [((36, 2), (36, 256)), ((36, 256), (36, 16)), ((36, 200, 1), (36, 200, 64)), ((36, 200, 64), (36, 200, 64)),
                                         ((36, 64), (36, 32)), ((3, 48), (3, 128)), ((3, 128), (3, 64)), ((3, 64), (3, 5))]
    assert y.shape == (3, 5) and a["temporal"].shape == (3, 12, 200)
    e = lead_edges(3)
    assert e.shape == (2, 3 * 12 * 11) and (e[0] != e[1]).all() and (e[0] // 12 == e[1] // 12).all()   # complete; no edge between windows


# ------------------------------------------------------------ the equations again, in plain loops

def gat_loops(layer, x, edges):
    n, K, D = len(x), layer.heads, layer.d_out
    W, ar, as_ = arr(layer.W.weight).reshape(K, D, -1), arr(layer.a_receiver), arr(layer.a_sender)
    out = np.zeros((n, K, D))
    for i in range(n):
        J = [int(s) for s, d in edges.T if d == i] + [i]
        for k in range(K):
            e = np.array([np.concatenate([ar[k], as_[k]]) @ np.concatenate([W[k] @ x[i], W[k] @ x[j]]) for j in J])
            alpha = softmax(np.where(e > 0, e, .2 * e))                       # LeakyReLU, then softmax over the neighbours
            out[i, k] = sum(a * (W[k] @ x[j]) for a, j in zip(alpha, J))
    return out.reshape(n, K * D) + arr(layer.bias)


def lstm_loops(m, x):
    """Stacked bidirectional LSTM for one sequence [steps, inputs]."""
    p, H = dict(m.named_parameters()), m.hidden_size
    for l in range(m.num_layers):
        both = []
        for tag, order in (("", range(len(x))), ("_reverse", range(len(x) - 1, -1, -1))):
            W, U, b, r = (arr(p[f"{n}_l{l}{tag}"]) for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
            h, c, out = np.zeros(H), np.zeros(H), np.zeros((len(x), H))
            for t in order:
                i, f, g, o = np.split(W @ x[t] + b + U @ h + r, 4)
                c = sig(f) * c + sig(i) * np.tanh(g)
                h = sig(o) * np.tanh(c)
                out[t] = h
            both.append(out)
        x = np.hstack(both)
    return x


def temporal_loops(m, x):
    h = lstm_loops(m.lstm, x)
    h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + m.norm.eps) * arr(m.norm.weight) + arr(m.norm.bias)
    alpha = softmax(np.array([arr(m.v.weight)[0] @ np.tanh(lin(m.Wh, r)) for r in h]))
    return lin(m.project, sum(a * r for a, r in zip(alpha, h)))


def fusion_loops(m, z, c):
    f = np.concatenate([m.gamma.item() * z, m.delta.item() * c])
    return lin(m.out, relu(lin(m.W2, relu(lin(m.W1, f)))))


def test_framingham_forward_equals_the_equations():
    m = FraminghamNet().double().eval()
    m.fusion.gamma.data.fill_(.7), m.fusion.delta.data.fill_(-1.3)
    x, e, t = torch.randn(12, 15).double(), torch.randint(0, 12, (2, 40)).unique(dim=1), torch.tensor([0, 5, 11])
    e = e[:, e[0] != e[1]]
    z = relu(gat_loops(m.spatial.gat2, relu(gat_loops(m.spatial.gat1, arr(x), e.numpy())), e.numpy()))
    want = [fusion_loops(m.fusion, z[i], temporal_loops(m.temporal, np.repeat(arr(x)[None, i], 5, 0)))[0] for i in t]
    np.testing.assert_allclose(m(x, e, t)[0].detach(), want, rtol=1e-9)


def test_ptbxl_forward_equals_the_equations():
    m = PTBXLNet().double().eval()
    w, s = torch.randn(2, 30, 12).double(), torch.randn(2, 12, 2).double()
    full = np.array([(i, j) for i in range(12) for j in range(12) if i != j]).T
    want = []
    for b in range(2):
        z = relu(gat_loops(m.spatial.gat2, relu(gat_loops(m.spatial.gat1, arr(s[b]), full)), full)).mean(0)
        c = np.mean([temporal_loops(m.temporal, arr(w[b])[:, [l]]) for l in range(12)], 0)
        want.append(fusion_loops(m.fusion, z, c))
    np.testing.assert_allclose(m(w, s)[0].detach(), want, rtol=1e-9)


def test_gat_layer_equals_pytorch_geometric(monkeypatch):
    if not hasattr(torch.jit, "script"):                                       # removed from PyTorch; only a compile step in PyG
        monkeypatch.setattr(torch.jit, "script", lambda f, *a, **k: f, raising=False)
    pyg = pytest.importorskip("torch_geometric.nn", reason="PyTorch Geometric is only needed for this comparison")
    for heads, d in ((4, 64), (1, 16)):
        a, b = GATLayer(15, d, heads).double(), pyg.GATConv(15, d, heads).double()
        assert count(a) == count(b)
        b.lin.weight.data, b.att_src.data, b.att_dst.data = a.W.weight.data, a.a_sender.data[None], a.a_receiver.data[None]
        x, e = torch.randn(30, 15).double(), torch.randint(0, 30, (2, 120)).unique(dim=1)
        e = e[:, e[0] != e[1]]
        torch.testing.assert_close(a(x, e)[0], b(x, e))


# ------------------------------------------------------------ behaviour

def test_attention_weights_sum_to_one():
    m = FraminghamNet().eval()
    _, a = m(torch.randn(20, 15), torch.randint(0, 20, (2, 60)), torch.arange(20))
    for src, dst, alpha in a["spatial"]:
        torch.testing.assert_close(torch.zeros(20, alpha.shape[1]).index_add(0, dst, alpha), torch.ones(20, alpha.shape[1]))
        assert (alpha >= 0).all()
    torch.testing.assert_close(a["temporal"].sum(1), torch.ones(20))
    torch.testing.assert_close(PTBXLNet().eval()(torch.randn(2, 200, 12), torch.randn(2, 12, 2))[1]["temporal"].sum(-1), torch.ones(2, 12))


@pytest.mark.parametrize("net,x", [(FraminghamNet, lambda: (torch.randn(20, 15), torch.randint(0, 20, (2, 60)), torch.arange(20))),
                                   (PTBXLNet, lambda: (torch.randn(4, 200, 12), torch.randn(4, 12, 2)))])
def test_every_component_affects_the_output_and_gets_a_gradient(net, x):
    m, x = net(dropout=0.), x()
    y = m(*x)[0]
    y.square().sum().backward()
    assert not [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    for branch in ("gamma", "delta"):
        with torch.no_grad():
            old = getattr(m.fusion, branch).clone()
            getattr(m.fusion, branch).fill_(0.)
            assert not torch.allclose(m(*x)[0], y)
            getattr(m.fusion, branch).copy_(old)


def test_a_node_reads_only_its_neighbours():
    m, x = FraminghamNet().eval(), torch.randn(6, 15)
    e = torch.tensor([[1, 2], [0, 1]])                                         # 2 -> 1 -> 0; 3, 4 and 5 are not connected
    y = m(x, e, torch.tensor([0]))[0]
    far, near = x.clone(), x.clone()
    far[3:] += 5
    near[2] += 5
    torch.testing.assert_close(m(far, e, torch.tensor([0]))[0], y)
    assert not torch.allclose(m(near, e, torch.tensor([0]))[0], y)              # two layers reach two steps


def test_fusion_scalars_can_be_absorbed_by_the_next_layer():
    """Any gamma, delta can be reproduced with both fixed at 1 and other weights in W1."""
    a, b = FraminghamNet().double().eval(), FraminghamNet(learn_scales=False).double().eval()
    a.fusion.gamma.data.fill_(.4), a.fusion.delta.data.fill_(2.5)
    b.load_state_dict({**a.state_dict(), "fusion.gamma": torch.tensor(1.), "fusion.delta": torch.tensor(1.)})
    b.fusion.W1.weight.data *= torch.cat([torch.full((16,), .4), torch.full((64,), 2.5)]).double()
    x = torch.randn(10, 15).double(), torch.randint(0, 10, (2, 30)), torch.arange(10)
    torch.testing.assert_close(a(*x)[0], b(*x)[0])


def test_ptbxl_network_cannot_tell_the_leads_apart():
    """A property of the published design: both branches average over leads that are treated alike."""
    m, order = PTBXLNet().double().eval(), torch.randperm(12)
    w, s = torch.randn(2, 200, 12).double(), torch.randn(2, 12, 2).double()
    torch.testing.assert_close(m(w[:, :, order], s[:, order])[0], m(w, s)[0])


def test_loss_equals_its_definition():
    s, y = torch.randn(50).double(), (torch.rand(50) < .5).double()
    p = sig(arr(s))
    pt, a = np.where(y == 1, p, 1 - p), np.where(y == 1, .75, .25)
    assert focal_bce(s, y).item() == pytest.approx(np.mean(-.5 * a * (1 - pt) ** 2 * np.log(pt) - .5 * np.log(pt)))


def test_edge_weights_change_attention_only_when_given():
    m, x, e = GATLayer(4, 8, 2).double(), torch.randn(3, 4).double(), torch.tensor([[1, 2], [0, 0]])
    torch.testing.assert_close(m(x, e)[0], m(x, e, torch.ones(2).double())[0])
    alpha = m(x, e, torch.tensor([1e-30, 1.]).double())[1][2]
    assert (alpha[0] < 1e-12).all()


# ------------------------------------------------------------ ablations: each changes one thing

FRAM = lambda: (torch.randn(20, 15), torch.randint(0, 20, (2, 60)), torch.arange(20))
ECG = lambda: (torch.randn(4, 200, 12), torch.randn(4, 12, 2))
ABLATIONS = [  # network, change, parameters removed (-) or added (+) relative to the manuscript's network
    (FraminghamNet, {"learn_scales": False}, -2), (PTBXLNet, {"learn_scales": False}, -2),
    (FraminghamNet, {"graph": False}, -(8752 + 2 + 16 * 128)), (PTBXLNet, {"graph": False}, -(5424 + 2 + 16 * 128)),
    (FraminghamNet, {"sequence": "mlp"}, 15 * 128 + 128 + 128 * 64 + 64 - 265_280),
    (PTBXLNet, {"sequence": False}, -(65_568 + 2 + 32 * 128)),
    (FraminghamNet, {"attention": False}, -16_640), (PTBXLNet, {"attention": False}, -4_224),
    (FraminghamNet, {"repeats": 1}, 0), (FraminghamNet, {"repeats": 10}, 0),
    (PTBXLNet, {"lead_identity": True}, 12 * 256 + 2 * 12 * 128)]


@pytest.mark.parametrize("net,change,params", ABLATIONS)
def test_ablation_changes_only_the_named_part(net, change, params):
    x, base, m = (FRAM if net is FraminghamNet else ECG)(), net(), net(**change)
    assert count(m) - count(base) == params
    shapes = lambda n: {k: v.shape for k, v in n.state_dict().items()}
    touched = {k.split(".")[0] + "." + k.split(".")[1] for k in shapes(base).keys() ^ shapes(m).keys()} | {
        ".".join(k.split(".")[:2]) for k in shapes(base).keys() & shapes(m).keys() if shapes(base)[k] != shapes(m)[k]}
    allowed = {"learn_scales": {"fusion.gamma", "fusion.delta"}, "graph": {"spatial.gat1", "spatial.gat2", "fusion.W1"},
               "attention": {"temporal.Wh", "temporal.v"}, "repeats": set(), "lead_identity": {"spatial.gat1", "temporal.lstm"},
               "sequence": {"temporal." + p for p in ("lstm", "norm", "Wh", "v", "project", "net")} | {"fusion.W1"}}[next(iter(change))]
    assert touched <= allowed
    y = m(*x)[0]
    y.square().sum().backward()
    assert y.shape == base(*x)[0].shape
    unused = {n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0}
    # With one step the LSTM starts from a zero state and the attention has nothing to choose from: both do nothing.
    one_step = {n for n, _ in m.named_parameters() if "weight_hh" in n or n.startswith(("temporal.Wh", "temporal.v"))} if change == {"repeats": 1} else set()
    assert unused == one_step


@pytest.mark.parametrize("net", [FraminghamNet, PTBXLNet])
@pytest.mark.parametrize("gat,lstm", [(1, 1), (2, 1), (2, 3)])
def test_published_configurations_1_to_3(net, gat, lstm):
    m = net(learn_scales=False, gat_layers=gat, lstm_layers=lstm, dense=1).eval()
    assert (m.spatial.gat1 is None) == (gat == 1) and m.temporal.lstm.num_layers == lstm and m.fusion.W2 is None
    m(*(FRAM if net is FraminghamNet else ECG)())


def test_lead_identity_lets_the_network_tell_the_leads_apart():
    m, order = PTBXLNet(lead_identity=True).double().eval(), torch.randperm(12)
    w, s = torch.randn(2, 200, 12).double(), torch.randn(2, 12, 2).double()
    assert not torch.allclose(m(w[:, :, order], s[:, order])[0], m(w, s)[0])


def test_number_of_copies_changes_the_output():
    a, b, x = FraminghamNet().eval(), FraminghamNet(repeats=1).eval(), FRAM()
    b.load_state_dict(a.state_dict())
    assert not torch.allclose(a(*x)[0], b(*x)[0])
