"""Training-free baselines for the BdSLW60 sign-production comparison (added 2026-12-28).

PROTOCOL (fixed before any baseline was scored; each baseline is scored once, nothing is tuned):
  class_mean   per sign: mean over all training clips of the clean 64-frame encoding. A coordinate is averaged
               over the clips in which its joint is detected; a mask channel is the share of clips in which
               the component is detected (decoded with the usual 0.5 threshold). No learned parameters.
  medoid_clip  per sign: the real training clip with the smallest summed Euclidean distance to the other
               training clips of the sign, in the full encoding (missing joints = 0, mask included).
  random_clip  per test clip: a random real training clip of the same sign (seed 1234, i.e. the partners of
               the DTW reference in run_all.real_reference). BT is repeated for seeds 1-20.
Only training signers are used to build the baselines. Metrics and recognizers are those of run_all.py.
Check first: the stored LSTM-GCN output must reproduce its recorded scores, otherwise the script stops.

    ..\\train_env\\Scripts\\python.exe run_baselines.py
"""
import json
import sys

import numpy as np
import torch

import run_all as R
from slp import metrics
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

cfg = load_config()
out = cfg["paths"]["output"]
dst = out / "baselines"
dst.mkdir(parents=True, exist_ok=True)
log = Logger(dst / "run_baselines.log")
torch.set_num_threads(cfg["runtime"]["threads"])
layout = Layout(cfg["features"])
data = load_splits(cfg)
glosses, english = load_meanings(cfg)
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
cd, part = layout.coord_dim, np.asarray(layout.part_of_joint)
rc = cfg["recognizer"]
rec = BiGRUClassifier(layout.input_dim, len(glosses), rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, layout, len(glosses), log)
tr, te = data["train"], data["test"]
ref = R.real_reference(data, enc, rec, cfg, log)
rk_real = R.recognize_final(final, ref["coords"], ref["mask"], te.labels) == 0


def ev(name, X):
    m = R.evaluate(name, X, data, enc, rec, ref, cfg, glosses, final)
    log(f"[{name}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)))
    return m


Xl = np.load(out / "generated" / "gnn_lstm.npz")["x"].astype(np.float32)
old = json.loads((out / "results" / "gnn_lstm.json").read_text(encoding="utf-8"))["metrics"]
new = ev("check:gnn_lstm", Xl)
for k in ("bt_top1", "bt2_top1", "dtw_mje_all", "dtw_mje_hands", "fid"):
    if abs(new[k] - old[k]) > 2e-3 * max(1, abs(old[k])):
        sys.exit(f"CHECK FAILED {k}: {new[k]} vs recorded {old[k]}")
log("check passed: recorded LSTM-GCN scores reproduced")

C = enc.clean(tr.items)
n = len(glosses)
Xm, medoid = np.zeros((n,) + C.shape[1:], np.float32), np.zeros(n, int)
for g in range(n):
    i = np.where(tr.labels == g)[0]
    c = C[i]
    p = np.repeat(c[..., cd:][..., part], 3, -1)
    Xm[g, :, :cd] = (c[..., :cd] * p).sum(0) / np.maximum(p.sum(0), 1)
    Xm[g, :, cd:] = c[..., cd:].mean(0)
    f = c.reshape(len(i), -1)
    d = np.sqrt(np.maximum((f ** 2).sum(1)[:, None] + (f ** 2).sum(1)[None] - 2 * f @ f.T, 0))
    medoid[g] = i[d.sum(1).argmin()]


def partners(seed):
    r = np.random.default_rng(seed)
    return np.array([r.choice(np.where(tr.labels == y)[0]) for y in te.labels])


gen = {"class_mean": Xm[te.labels], "medoid_clip": C[medoid[te.labels]], "random_clip": C[partners(1234)]}
res = {k: ev(k, X) for k, X in gen.items()}

rs = []
for s in range(1, 21):
    X = C[partners(s)]
    a = (R.recognize(rec, enc.reencode(X), te.labels)[0] == 0).mean()
    b = (R.recognize_final(final, *enc.decode_all(X), te.labels) == 0).mean()
    rs.append([float(a), float(b)])
log(f"random_clip, 20 seeds: BT-A mean {np.mean(rs, 0)[0]:.4f} sd {np.std(rs, 0, ddof=1)[0]:.4f}; "
    f"BT-B mean {np.mean(rs, 0)[1]:.4f} sd {np.std(rs, 0, ddof=1)[1]:.4f}")

# bootstrap over signs, weighted by clips: same method and seed as the paper
w = np.bincount(te.labels, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
ci = lambda a: [float(v) for v in np.percentile((a[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5])]
acc = {k: np.array([m["bt2_top1_per_gloss"][g] for g in glosses]) for k, m in res.items()}
acc["gnn_lstm"] = np.array([old["bt2_top1_per_gloss"][g] for g in glosses])
acc["real"] = np.array([rk_real[te.labels == g].mean() for g in range(n)])
stats = {"bt2_ci": {k: ci(a) for k, a in acc.items()},
         "lstm_minus": {k: [float(((acc["gnn_lstm"] - acc[k]) * w).sum() / w.sum())] + ci(acc["gnn_lstm"] - acc[k])
                        for k in ("class_mean", "medoid_clip", "random_clip")},
         "signs_missed": {k: [english[g] for g in range(n) if acc[k][g] < .5] for k in acc},
         "random_clip_20_seeds_btA_btB": rs, "medoid_ids": [str(tr.ids[i]) for i in medoid]}

# how close is LSTM-GCN to the class mean? x,y distance in shoulder widths, frame by frame, shared joints
first = np.array([np.where(te.labels == g)[0][0] for g in range(n)])
def dec(X):
    c, m = enc.decode_all(X)
    return c, m[..., part].astype(bool)
def dist(a, b):
    p = a[1] & b[1]
    return float((np.linalg.norm(a[0][..., :2] - b[0][..., :2], axis=-1) * p).sum() / p.sum())
def motion(a):                                       # mean frame-to-frame displacement of the hand joints
    h = slice(layout.left_slice.start, layout.right_slice.stop)
    p = a[1][:, 1:, h] & a[1][:, :-1, h]
    return float((np.linalg.norm(np.diff(a[0][:, :, h, :2], axis=1), axis=-1) * p).sum() / p.sum())
L, M, D = dec(Xl[first]), dec(Xm), dec(C[medoid])
allreal = dec(C)
stats["distance_to_class_mean"] = {"gnn_lstm": dist(L, M), "medoid_clip": dist(D, M),
                                   "real_training_clips": dist(allreal, tuple(v[tr.labels] for v in M))}
stats["hand_motion_per_frame"] = {"gnn_lstm": motion(L), "class_mean": motion(M), "real_training_clips": motion(allreal),
                                  "real_test_clips": motion((ref["coords"], ref["pres"]))}
log(json.dumps({k: v for k, v in stats.items() if k not in ("medoid_ids", "random_clip_20_seeds_btA_btB")}))
write_atomic(dst / "baselines.json", json.dumps({"metrics": res, "stats": stats}, indent=2))
np.savez_compressed(dst / "class_mean_and_medoid.npz", class_mean=Xm, medoid=C[medoid], glosses=np.array(glosses))
log("done")
