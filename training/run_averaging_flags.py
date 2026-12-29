"""Does averaging raise the scores because it marks the hands as present more often? (added 2026-12-29)

PROTOCOL (fixed before any score was seen; every result is reported). For each diffusion model and seed, with the stored samples:
  samples                 the stored samples
  averaged                mean of the samples of a sign (coordinates and flags; flags decoded with the usual 0.5 threshold)
  averaged_sample_flags   averaged coordinates, but the four flags of each single stored sample: hands are present exactly as
                          often, and in the same frames, as in the samples
  samples_averaged_flags  coordinates of the samples with the flags of the average: the reverse exchange
If more frequent hands explain the gain, averaged_sample_flags should fall to the level of the samples, and
samples_averaged_flags should rise to the level of the average.
Scores: BT-A, BT-B, BT-C on the 1,399 test labels, and the joint error for the first three. Intervals: bootstrap over signs.

    ..\\train_env\\Scripts\\python.exe -u run_averaging_flags.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp import metrics
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

torch.set_num_threads(2)
cfg = load_config()
out = cfg["paths"]["output"]
S, DJ = out.parent / "outputs_seeds", out.parent / "outputs_disjoint"
log = Logger(out / "baselines" / "run_averaging_flags.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
n, cd, part = len(load_meanings(cfg)[0]), L.coord_dim, np.asarray(L.part_of_joint)
enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
rc = cfg["recognizer"]
rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
B, C = R.load_final_recognizer(cfg, out, L, n, log), R.load_final_recognizer(cfg, DJ, L, n, log)
te = D["test"]
y = te.labels
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q, k=100: [k * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
per = lambda h: np.array([h[y == g].mean() for g in range(n)])
rco, rma = enc.decode_all(enc.clean(te.items))
rpr = rma[..., part].astype(bool)
share = lambda m: {"dominant": float(m[..., 3].mean()), "other": float(m[..., 2].mean()), "any": float(m[..., 2:].max(-1).mean())}
res, Q, P = {"real_test_hands": share(rma)}, {}, {}
for k in ("gcdm", "gcdm_minilm", "gcdm_clip"):
    for s in (0, 1, 2):
        X = np.load((out if s == 0 else S / f"seed{s}") / "generated" / f"{k}.npz")["x"].astype(np.float32)
        A = np.stack([X[y == g].mean(0) for g in range(n)])[y]
        V = {"samples": X, "averaged": A, "averaged_sample_flags": np.concatenate([A[..., :cd], X[..., cd:]], -1),
             "samples_averaged_flags": np.concatenate([X[..., :cd], A[..., cd:]], -1)}
        r = {}
        for v, Z in V.items():
            c, m = enc.decode_all(Z)
            q = {"btA": R.recognize(rec, enc.reencode(Z), y)[0] == 0, "btB": R.recognize_final(B, c, m, y) == 0, "btC": R.recognize_final(C, c, m, y) == 0}
            r[v] = {a: 100 * float(h.mean()) for a, h in q.items()} | {"hands": share(m)}
            if v != "samples_averaged_flags":
                e = metrics.dtw_mje(c, rco, rpr)[1]
                r[v]["dtw"] = float(e.mean())
                Q.setdefault((k, v, "dtw"), []).append(per(e))
            for a, h in q.items():
                Q.setdefault((k, v, a), []).append(per(h))
            P.setdefault((k, v), []).append(r[v]["hands"])
        res[f"{k}_seed{s}"] = r
        log(f"{k} seed {s}: {json.dumps(r)}")
    M = {v: {a: ci(np.mean(Q[k, v, a], 0)) for a in ("btA", "btB", "btC")} | {"hands": {h: float(np.mean([p[h] for p in P[k, v]])) for h in ("dominant", "other", "any")}} for v in V}
    for a in ("btA", "btB", "btC", "dtw"):
        z = {v: np.mean(Q[k, v, a], 0) for v in V if (k, v, a) in Q}
        f = 1 if a == "dtw" else 100
        M[f"diff_{a}"] = {f"{p} - {q}": ci(z[p] - z[q], f) for p, q in (("averaged", "samples"), ("averaged_sample_flags", "samples"), ("averaged", "averaged_sample_flags"), ("samples_averaged_flags", "samples")) if p in z and q in z}
    res[f"{k}_mean"] = M
    log(f"{k} MEAN: {json.dumps(M)}")
write_atomic(out / "baselines" / "averaging_flags.json", json.dumps(res, indent=2))
log("done")
