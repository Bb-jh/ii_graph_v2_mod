"""Weighted modularity from the existing RCH P1/P2 probe."""
import numpy as np

def modularity(y, a, b, w, k):
    """Weighted Newman modularity of partition y on undirected edges listed once."""
    W = float(w.sum())
    if W <= 0 or len(a) == 0:
        return dict(Q=float('nan'), within_frac=float('nan'), n_edges=int(len(a)), weight=W)
    same = y[a] == y[b]
    e_in = float(w[same].sum())
    deg = np.bincount(y[a], weights=w, minlength=k) + np.bincount(y[b], weights=w, minlength=k)
    q = e_in / W - float(((deg / (2 * W)) ** 2).sum())
    return dict(Q=q, within_frac=e_in / W, n_edges=int(len(a)), weight=W)
