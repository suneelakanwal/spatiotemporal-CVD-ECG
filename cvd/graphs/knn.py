"""Inductive patient-similarity graph.

Every node receives messages from k TRAINING patients and from itself. Held-out patients never send
messages, so they cannot influence training patients or one another. Labels are not an input here.
"""
import zlib

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_neighbours(S_train, S_held, k, metric="euclidean", mode="knn", seed=0):
    """Table of senders for nodes ordered [training rows, held-out rows]; column 0 is the node itself.

    mode: knn = the k most similar; random = k arbitrary training patients (control); none = self only.
    """
    n, m = len(S_train), len(S_held)
    own = np.arange(n + m)[:, None]
    if mode == "none":
        return own
    if mode == "random":
        # Drawn from the patient's own values, so the choice does not depend on who else is held out.
        rows = []
        for i, s in enumerate(np.vstack([S_train, S_held])):
            pick = np.random.default_rng([seed, zlib.crc32(s.tobytes())]).choice(n, k + 1, replace=False)
            rows.append(pick[pick != i][:k])
        nbr = np.array(rows)
    elif mode == "knn":
        nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(S_train)
        cand = nn.kneighbors(S_train, return_distance=False)
        # Drop self by index, not by position: identical patients can tie at distance zero.
        nbr = np.array([c[c != i][:k] for i, c in enumerate(cand)])
        if m:
            nbr = np.vstack([nbr, nn.kneighbors(S_held, n_neighbors=k, return_distance=False)])
    else:
        raise ValueError(mode)
    if nbr.max() >= n:
        raise RuntimeError("a held-out patient is acting as a neighbour")
    return np.hstack([own, nbr])
