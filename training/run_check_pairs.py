"""Recompute the real-clip diversity split by signer (Section 6.3): same pairs as metrics.diversity."""
import numpy as np
from slp.common import Encoder, Layout, compute_stats, load_config, load_splits
cfg = load_config(); L = Layout(cfg["features"]); D = load_splits(cfg)
m, s = compute_stats(D["train"].items, L); e = Encoder(L, m, s, cfg["data"]["seq_len"]); te = D["test"]
c, k = e.decode_all(e.clean(te.items)); p = k[..., np.asarray(L.part_of_joint)].astype(bool)
sg = te.signers
rng = np.random.default_rng(cfg["evaluation"]["seed"]); same, other = [], []
for g in np.unique(te.labels):
    idx = np.where(te.labels == g)[0]
    for _ in range(cfg["evaluation"]["diversity_pairs_per_gloss"]):
        a, b = rng.choice(idx, 2, replace=False); q = p[a] & p[b]
        d = np.linalg.norm(c[a][..., :2] - c[b][..., :2], axis=-1)
        (same if sg[a] == sg[b] else other).append((d * q).sum() / max(q.sum(), 1))
print("signers", np.unique(sg.astype(str))); print("pairs", len(same) + len(other), "same signer", len(same), "mean", np.mean(same), "different", np.mean(other), "all", np.mean(same + other))
