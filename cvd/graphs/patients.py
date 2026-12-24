"""Patient-similarity graph of the manuscript (section 3.4.1), restricted so that nobody outside the training set can send messages.

Senders are REAL TRAINING patients only. Synthetic training rows and held-out patients read from their k nearest real
training patients and send nothing. Connections between real training patients are made symmetric, as published.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def patient_edges(train, readers, k=5, neighbours="nearest", seed=0):
    """Nodes are ordered [real training rows, readers]. Returns edges [2, E] = (sender, receiver) and Gaussian weights.

    The kernel width is not given in the manuscript; the median neighbour distance in the training set is used.
    The main model ignores the weights, because the published attention equation has no place for them.
    """
    if neighbours not in ("nearest", "random"):
        raise ValueError(neighbours)
    n = len(train)
    if not 0 < k < n:
        raise ValueError(f"k = {k} needs more than {k} training patients")
    nn = NearestNeighbors(n_neighbors=k + 1).fit(train)
    dist, idx = nn.kneighbors(train)
    if neighbours == "random":                                                 # control graph: same size, arbitrary neighbours
        rng = np.random.default_rng(seed)
        draw = lambda rows, m: (lambda i: (np.linalg.norm(train[i] - rows[:, None], axis=2), i))(
            np.stack([rng.choice(n, m, replace=False) for _ in rows]))
        dist, idx = draw(train, k + 1)
    pairs = {}
    for i in range(n):
        near = [(j, d) for j, d in zip(idx[i], dist[i]) if j != i][:k]        # self is dropped by index: twins can tie at 0
        for j, d in near:
            pairs[(j, i)] = pairs[(i, j)] = d                                  # symmetric
    width = np.median([d for d in pairs.values()]) or 1.0
    if len(readers):
        dist, idx = draw(readers, k) if neighbours == "random" else nn.kneighbors(readers, n_neighbors=k)
        for r in range(len(readers)):
            for j, d in zip(idx[r], dist[r]):
                pairs[(j, n + r)] = d                                          # one direction only
    order = sorted(pairs)
    edges = np.array(order, dtype=np.int64).T
    if edges[0].max() >= n:
        raise RuntimeError("a synthetic or held-out patient is sending messages")
    return edges, np.exp(-np.array([pairs[e] for e in order]) ** 2 / (2 * width ** 2))
