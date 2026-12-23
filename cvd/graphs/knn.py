"""Inductive patient-similarity graph.

Every node receives messages from its k most similar TRAINING patients and from itself. Held-out
patients never send messages, so they cannot influence training patients or one another.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_neighbours(X_train, X_held, k):
    """Neighbour table for nodes ordered [training rows, held-out rows]; column 0 is the node itself."""
    n = len(X_train)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_train)
    cand = nn.kneighbors(X_train, return_distance=False)
    # Drop self by index, not by position: identical patients can tie at distance zero.
    rows = []
    for i, c in enumerate(cand):
        rows.append(c[c != i][:k])
    table = [np.column_stack([np.arange(n), np.array(rows)])]
    if len(X_held):
        held = nn.kneighbors(X_held, n_neighbors=k, return_distance=False)
        table.append(np.column_stack([np.arange(n, n + len(X_held)), held]))
    table = np.vstack(table)
    if table[:, 1:].max() >= n:
        raise RuntimeError("a held-out patient is acting as a neighbour")
    return table
