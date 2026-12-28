"""Controls for the averaging experiment (added 2026-12-28 after an internal review of the evaluation paper).

Averaging the stored samples of a sign removes the variation between outputs AND smooths each pose sequence. Two controls:
  repeated   one stored sample per sign, drawn at random and used for every label (8 draws per seed): no variation, no averaging
  smoothed   every stored sample smoothed over time with a centred moving average of 5 frames: variation kept, less jitter
The window (5), the number of draws (8) and the random seed (1) were fixed before scoring; everything is reported.
Also: hand motion per frame, FID of one training clip per sign, a leave-one-sign-out jackknife for differences in FID, and an
interval for the joint error of the class mean minus LSTM-GCN.

    ..\\train_env\\Scripts\\python.exe run_averaging_control.py            scores with BT-A and BT-B
    ..\\train_env\\Scripts\\python.exe run_averaging_control.py --btc      scores with BT-C only (run_disjoint_recognizer.py)
"""
import json
import sys

import numpy as np
import torch

import run_all as R
from slp import metrics
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

btc = "--btc" in sys.argv
torch.set_num_threads(2)
cfg = load_config()
out = cfg["paths"]["output"]
S, DJ = out.parent / "outputs_seeds", out.parent / "outputs_disjoint"
dst = DJ if btc else out / "baselines"
log = Logger(dst / "run_averaging_control.log")
L = Layout(cfg["features"])
D = load_splits(cfg)
gl, _ = load_meanings(cfg)
n, part = len(gl), np.asarray(L.part_of_joint)
mean, std = compute_stats(D["train"].items, L)
enc = Encoder(L, mean, std, cfg["data"]["seq_len"])
fin = R.load_final_recognizer(cfg, DJ if btc else out, L, n, log)
tr, te = D["train"], D["test"]
y, G = te.labels, np.arange(n)
w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda q, k=100: [k * float(z) for z in ((q * w).sum() / w.sum(), *np.percentile((q[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5]))]
KS = ("gcdm", "gcdm_minilm", "gcdm_clip")
hand = slice(L.left_slice.start, L.right_slice.stop)


def gen(k, s):
    return np.load((out if s == 0 else S / f"seed{s}") / "generated" / f"{k}.npz")["x"].astype(np.float32)


def motion(X):
    c, m = enc.decode_all(X)
    p = m[..., part].astype(bool)
    p = p[:, 1:, hand] & p[:, :-1, hand]
    return float((np.linalg.norm(np.diff(c[:, :, hand, :2], axis=1), axis=-1) * p).sum() / p.sum())


def smooth(X, k=5):
    P = np.pad(X, ((0, 0), (k // 2, k // 2), (0, 0)), mode="edge")
    return np.mean([P[:, i:i + X.shape[1]] for i in range(k)], 0).astype(np.float32)


def btb(X, lab):
    h = R.recognize_final(fin, *enc.decode_all(X), lab) == 0
    return np.array([h[lab == g].mean() for g in range(n)])


rng = np.random.default_rng(1)
draws = {(k, s): [np.array([rng.choice(np.where(y == g)[0]) for g in range(n)]) for _ in range(8)] for k in KS for s in (0, 1, 2)}
res, Q = {}, {}
if not btc:
    rc = cfg["recognizer"]
    rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
    rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
    Xr = enc.clean(te.items)
    rco, rma = enc.decode_all(Xr)
    rpr = rma[..., part].astype(bool)
    fr = R.recognize(rec, Xr, y)[1]
    bta = lambda X, lab: R.recognize(rec, enc.reencode(X), lab)
    fid = lambda f: metrics.frechet_distance(fr, f)
    dtw = lambda X: metrics.dtw_mje(enc.decode_all(X)[0], rco, rpr)[1]
    F = {}
for k in KS:
    for s in (0, 1, 2):
        X = gen(k, s)
        A = np.stack([X[y == g].mean(0) for g in range(n)])
        Z = smooth(X)
        U = [X[i] for i in draws[k, s]]
        q = {"samples": btb(X, y), "averaged": btb(A, G), "smoothed": btb(Z, y), "repeated": np.mean([btb(u, G) for u in U], 0)}
        for a, b in q.items():
            Q.setdefault((k, a), []).append(b)
        r = {f"bt_{a}": 100 * float((b * w).sum() / w.sum()) for a, b in q.items()}
        if not btc:
            F[k, s] = bta(X, y)[1]
            fa, fz, fu = bta(A, G), bta(Z, y), [bta(u, G) for u in U]
            r |= {"btA_averaged": 100 * float(((fa[0] == 0) * w).sum() / w.sum()), "btA_smoothed": 100 * float((fz[0] == 0).mean()),
                  "btA_repeated": 100 * float(np.mean([((v[0] == 0) * w).sum() / w.sum() for v in fu])),
                  "fid_samples": fid(F[k, s]), "fid_averaged": fid(fa[1][y]), "fid_smoothed": fid(fz[1]), "fid_repeated": float(np.mean([fid(v[1][y]) for v in fu])),
                  "motion_samples": motion(X), "motion_averaged": motion(A), "motion_smoothed": motion(Z),
                  "dtw_samples": float(dtw(X).mean()), "dtw_smoothed": float(dtw(Z).mean()), "dtw_repeated_first_draw": float(dtw(U[0][y]).mean())}
        res[f"{k}_seed{s}"] = r
        log(f"{k} seed {s}: " + " ".join(f"{a}={v:.4f}" for a, v in r.items()))
    m = {a: float(np.mean([res[f"{k}_seed{s}"][a] for s in (0, 1, 2)])) for a in res[f"{k}_seed0"]}
    m |= {f"gain_{a}_ci": ci(np.mean(Q[k, a], 0) - np.mean(Q[k, "samples"], 0)) for a in ("averaged", "smoothed", "repeated")}
    m["averaged_minus_smoothed_ci"] = ci(np.mean(Q[k, "averaged"], 0) - np.mean(Q[k, "smoothed"], 0))
    res[f"{k}_mean"] = m
    log(f"{k} MEAN: {json.dumps(m)}")
if not btc:
    z = np.load(out / "baselines" / "class_mean_and_medoid.npz")
    first = np.array([np.where(y == g)[0][0] for g in range(n)])
    lstm = [gen("gnn_lstm", s) for s in (0, 1, 2)]
    C = enc.clean(tr.items)
    res["motion"] = {"real_test": motion(Xr), "real_train": motion(C), "class_mean": motion(z["class_mean"]), "lstm": [motion(X[first]) for X in lstm]}
    one = [C[np.array([rng.choice(np.where(tr.labels == g)[0]) for g in range(n)])] for _ in range(8)]
    res["fid_one_training_clip_per_sign"] = [fid(bta(u, G)[1][y]) for u in one]
    a = dtw(z["class_mean"][y])
    B = [dtw(X) for X in lstm]
    d = a - np.mean(B, 0)
    ds = np.array([d[y == g].mean() for g in range(n)])
    res["dtw_class_mean_minus_lstm"] = {"ci": ci(ds, 1), "by_seed": [float((a - b).mean()) for b in B], "signs_lower": int((ds < 0).sum()),
                                        "by_signer": {str(u): float(d[te.signers == u].mean()) for u in np.unique(te.signers)}}
    sysF = {"lstm": [bta(X, y)[1] for X in lstm], "class_mean": [bta(z["class_mean"], G)[1][y]], "central_clip": [bta(z["medoid"], G)[1][y]]} | {k: [F[k, s] for s in (0, 1, 2)] for k in KS}
    val = lambda k, i: float(np.mean([metrics.frechet_distance(fr[i], f[i]) for f in sysF[k]]))
    full = {k: val(k, slice(None)) for k in sysF}
    jk = {k: np.array([val(k, y != g) for g in range(n)]) for k in sysF}
    res["fid"] = full
    res["fid_jackknife"] = {}
    for p in ("lstm", "class_mean", "central_clip"):
        for q in KS:
            j = jk[p] - jk[q]
            se = float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()))
            v = full[p] - full[q]
            res["fid_jackknife"][f"{p} - {q}"] = [v, v - 1.96 * se, v + 1.96 * se]
    log(json.dumps({k: res[k] for k in ("motion", "fid_one_training_clip_per_sign", "dtw_class_mean_minus_lstm", "fid", "fid_jackknife")}))
write_atomic(dst / "averaging_control.json", json.dumps(res, indent=2))
log("done")
