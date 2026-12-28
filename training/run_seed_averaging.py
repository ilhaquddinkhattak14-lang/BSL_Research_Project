"""Averaging test (part E of run_robustness.py) and distance to the class mean for training seeds 1 and 2.

Same procedure as for seed 0, fixed before scoring; every seed is reported (added 2026-12-28).

    ..\\train_env\\Scripts\\python.exe run_seed_averaging.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp import metrics
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

cfg = load_config()
out = cfg["paths"]["output"]
root = out.parent / "outputs_seeds"
log = Logger(root / "run_seed_averaging.log")
torch.set_num_threads(cfg["runtime"]["threads"])
layout = Layout(cfg["features"])
data = load_splits(cfg)
glosses, _ = load_meanings(cfg)
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
n, part = len(glosses), np.asarray(layout.part_of_joint)
rc = cfg["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, layout, n, log)
y = data["test"].labels
Xr = enc.clean(data["test"].items)
rco, rma = enc.decode_all(Xr)
rpr = rma[..., part].astype(bool)
_, rfeat = R.recognize(rec, Xr, y)
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
Mc, Mm = enc.decode_all(np.load(out / "baselines" / "class_mean_and_medoid.npz")["class_mean"])
first = np.array([np.where(y == g)[0][0] for g in range(n)])
res, D = {}, {}
for seed in (0, 1, 2):
    gen = lambda k: np.load((out if seed == 0 else root / f"seed{seed}") / "generated" / f"{k}.npz")["x"].astype(np.float32)
    c, m = enc.decode_all(gen("gnn_lstm")[first])
    p = m[..., part].astype(bool) & Mm[..., part].astype(bool)
    res[f"seed{seed}_lstm_distance_to_class_mean"] = float((np.linalg.norm(c[..., :2] - Mc[..., :2], axis=-1) * p).sum() / p.sum())
    log(f"seed {seed}: LSTM-GCN distance to class mean {res[f'seed{seed}_lstm_distance_to_class_mean']:.4f}")
    for k in ("gcdm", "gcdm_minilm", "gcdm_clip"):
        X = gen(k)
        b0 = R.recognize_final(final, *enc.decode_all(X), y) == 0
        Xa = np.stack([X[y == g].mean(0) for g in range(n)])[y]
        c, m = enc.decode_all(Xa)
        b1 = R.recognize_final(final, c, m, y) == 0
        ra, f = R.recognize(rec, enc.reencode(Xa), y)
        D.setdefault(k, []).append([b1[y == g].mean() - b0[y == g].mean() for g in range(n)])
        res[f"seed{seed}_{k}"] = r = {"btB_samples": float(b0.mean()), "btB_averaged": float(b1.mean()), "btA_averaged": float((ra == 0).mean()),
                                      "dtw_averaged": metrics.dtw_mje(c, rco, rpr)[0], "fid_averaged": metrics.frechet_distance(rfeat, f)}
        log(f"seed {seed} {k}: " + " ".join(f"{a}={v:.4f}" for a, v in r.items()))
for k, v in D.items():
    d = np.mean(v, 0)
    lo, hi = np.percentile((d[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5])
    res[f"{k}_gain_mean_ci"] = [100 * float(q) for q in ((d * w).sum() / w.sum(), lo, hi)]
    log(f"{k}: mean BT-B gain over 3 seeds {[round(q, 1) for q in res[f'{k}_gain_mean_ci']]}")
write_atomic(root / "seed_averaging.json", json.dumps(res, indent=2))
log("done")
