"""Sign-production metrics.

All distances are in shoulder-width units (the BSL normalisation) on x/y only:
MediaPipe z is a relative depth estimate and is not compared.
"""
import numpy as np
from scipy import linalg


def frame_cost(gen_xy, real_xy, real_pres):
    """(L1,J,2), (L2,J,2), (L2,J) bool -> (L1,L2) mean joint distance over joints present in the real frame."""
    d = np.linalg.norm(gen_xy[:, None] - real_xy[None], axis=-1)
    w = real_pres[None].astype(np.float32)
    denom = w.sum(-1)
    cost = (d * w).sum(-1) / np.maximum(denom, 1.0)
    cost[:, denom[0] == 0] = 0.0
    return cost


def dtw_mean_cost(cost):
    """Average per-step cost along the optimal DTW path."""
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    P = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        ci = cost[i - 1]
        for j in range(1, m + 1):
            a, b, c = D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]
            if a <= b and a <= c:
                D[i, j], P[i, j] = a + ci[j - 1], P[i - 1, j - 1] + 1
            elif b <= c:
                D[i, j], P[i, j] = b + ci[j - 1], P[i - 1, j] + 1
            else:
                D[i, j], P[i, j] = c + ci[j - 1], P[i, j - 1] + 1
    return float(D[n, m] / P[n, m])


def dtw_mje(gen_coords, real_coords, real_pres, joints=None):
    """Mean DTW joint error over pairs. coords (N,L,J,3), pres (N,L,J)."""
    out = []
    for g, r, p in zip(gen_coords, real_coords, real_pres):
        if joints is not None:
            g, r, p = g[:, joints], r[:, joints], p[:, joints]
        out.append(dtw_mean_cost(frame_cost(g[..., :2], r[..., :2], p)))
    return float(np.mean(out)), np.asarray(out)


def frechet_distance(fa, fb):
    mu1, mu2 = fa.mean(0), fb.mean(0)
    s1, s2 = np.cov(fa, rowvar=False), np.cov(fb, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):          # older SciPy returns (sqrtm, error)
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def diversity(coords, pres, labels, pairs_per_label, seed):
    """Mean frame-aligned joint distance between two samples of the same sign."""
    rng = np.random.default_rng(seed)
    vals = []
    for lab in np.unique(labels):
        idx = np.where(labels == lab)[0]
        if len(idx) < 2:
            continue
        for _ in range(pairs_per_label):
            a, b = rng.choice(idx, 2, replace=False)
            both = pres[a] & pres[b]
            d = np.linalg.norm(coords[a][..., :2] - coords[b][..., :2], axis=-1)
            vals.append(float((d * both).sum() / max(both.sum(), 1)))
    return float(np.mean(vals)) if vals else 0.0
