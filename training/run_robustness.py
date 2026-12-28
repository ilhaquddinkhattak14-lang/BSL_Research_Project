"""Do the test scores depend on the detection flags or on output averaging? (added 2026-12-28)

PROTOCOL (fixed before any of these scores was seen; everything is reported, nothing is tuned or selected).
Uses only stored outputs (outputs/generated/*.npz) and the baselines of run_baselines.py. Models: the five
generators + class_mean + medoid_clip + random_clip.
  A  DTW-MJE variants. "real" = paper's Eq. 7 (joints present in the real frame; a joint the generator marks absent
     sits at the shoulder midpoint). "both" = only joints present in BOTH frames (frame pairs without a shared joint
     cost 0; the share of real-present joints that are compared is reported as coverage).
  B  Hand-flag agreement with the paired real clip, frame by frame.
  C  BT-A/BT-B with the flags replaced, coordinates unchanged: "common" = every model gets the class-mean flags of
     its sign (training signers only), so models differ only in coordinates; "real" = flags of the paired test clip.
  D  Flags only: class-mean flags with ALL coordinates at the training mean (0 in standardised units).
  E  For the three diffusion models: mean of all stored samples of a sign (standardised space, flags averaged,
     threshold 0.5), scored like any other output. Tests whether averaging by itself raises the scores.
  F  Paired bootstrap over signs (5,000, seed 0, clip-weighted) of BT-B differences between all pairs of models.

    ..\\train_env\\Scripts\\python.exe run_robustness.py
"""
import itertools
import json

import numpy as np
import torch

import run_all as R
from slp import metrics
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

cfg = load_config()
out = cfg["paths"]["output"]
dst = out / "baselines"
log = Logger(dst / "run_robustness.log")
torch.set_num_threads(cfg["runtime"]["threads"])
layout = Layout(cfg["features"])
data = load_splits(cfg)
glosses, english = load_meanings(cfg)
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
cd, part, n = layout.coord_dim, np.asarray(layout.part_of_joint), len(glosses)
rc = cfg["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, layout, n, log)
tr, te = data["train"], data["test"]
y = te.labels
hands = list(range(layout.left_slice.start, layout.right_slice.stop))
Xreal = enc.clean(te.items)
rco, rma = enc.decode_all(Xreal)
rpr = rma[..., part].astype(bool)
_, rfeat = R.recognize(rec, Xreal, y)

b = np.load(dst / "class_mean_and_medoid.npz")
rng = np.random.default_rng(1234)
partner = [rng.choice(np.where(tr.labels == lab)[0]) for lab in y]
gens = {k: np.load(out / "generated" / f"{k}.npz")["x"].astype(np.float32) for k in cfg["models"]["run"]}
gens |= {"class_mean": b["class_mean"][y], "medoid_clip": b["medoid"][y], "random_clip": enc.clean([tr.items[i] for i in partner])}
common = b["class_mean"][y][..., cd:]


def bt(X):
    ra, f = R.recognize(rec, enc.reencode(X), y)
    rb = R.recognize_final(final, *enc.decode_all(X), y)
    return ra == 0, rb == 0, f


def dtw_both(c, p, joints=None):
    j = joints if joints is not None else list(range(len(part)))
    v = []
    for g, r, pg, pr in zip(c[:, :, j], rco[:, :, j], p[:, :, j], rpr[:, :, j]):
        d = np.linalg.norm(g[:, None, :, :2] - r[None, :, :, :2], axis=-1)
        w = (pg[:, None] & pr[None]).astype(np.float32)
        v.append(metrics.dtw_mean_cost((d * w).sum(-1) / np.maximum(w.sum(-1), 1)))
    return float(np.mean(v)), float((p[:, :, j] & rpr[:, :, j]).sum() / rpr[:, :, j].sum())


res, okB = {}, {}
for k, X in gens.items():
    c, m = enc.decode_all(X)
    p = m[..., part].astype(bool)
    a, bb, _ = bt(X)
    okB[k] = bb
    r = {"btA": a.mean(), "btB": bb.mean()}
    r["dtw_real"], r["dtw_real_hands"] = metrics.dtw_mje(c, rco, rpr)[0], metrics.dtw_mje(c, rco, rpr, joints=hands)[0]
    r["dtw_both"], r["coverage"] = dtw_both(c, p)
    r["dtw_both_hands"], r["coverage_hands"] = dtw_both(c, p, hands)
    r["flag_agree_left"], r["flag_agree_right"] = (m[..., 2] == rma[..., 2]).mean(), (m[..., 3] == rma[..., 3]).mean()
    for tag, fl in (("common", common), ("realflags", Xreal[..., cd:])):
        a, bb, _ = bt(np.concatenate([X[..., :cd], fl], -1))
        r[f"btA_{tag}"], r[f"btB_{tag}"] = a.mean(), bb.mean()
    res[k] = {q: float(v) for q, v in r.items()}
    log(f"[{k}] " + " ".join(f"{q}={v:.4f}" for q, v in res[k].items()))

X = np.concatenate([np.zeros_like(Xreal[..., :cd]), common], -1)
a, bb, _ = bt(X)
res["flags_only"] = {"btA": float(a.mean()), "btB": float(bb.mean())}
log(f"[flags_only] {res['flags_only']}")

for k in ("gcdm", "gcdm_minilm", "gcdm_clip"):
    Xa = np.stack([gens[k][y == g].mean(0) for g in range(n)])[y]
    c, m = enc.decode_all(Xa)
    a, bb, f = bt(Xa)
    res[k + "_averaged"] = {"btA": float(a.mean()), "btB": float(bb.mean()), "dtw_real": metrics.dtw_mje(c, rco, rpr)[0],
                            "dtw_real_hands": metrics.dtw_mje(c, rco, rpr, joints=hands)[0],
                            "fid": metrics.frechet_distance(rfeat, f)}
    okB[k + "_averaged"] = bb
    log(f"[{k}_averaged] " + " ".join(f"{q}={v:.4f}" for q, v in res[k + "_averaged"].items()))

w = np.bincount(y, minlength=n)
idx = np.random.default_rng(0).integers(0, n, (5000, n))
acc = {k: np.array([v[y == g].mean() for g in range(n)]) for k, v in okB.items()}
pairs = {}
for i, j in itertools.combinations(acc, 2):
    d = acc[i] - acc[j]
    lo, hi = np.percentile((d[idx] * w[idx]).sum(1) / w[idx].sum(1), [2.5, 97.5])
    pairs[f"{i} - {j}"] = [round(100 * float(v), 2) for v in ((d * w).sum() / w.sum(), lo, hi)]
    log(f"BT-B {i} - {j}: {pairs[f'{i} - {j}']}")
write_atomic(dst / "robustness.json", json.dumps({"scores": res, "btB_pairs_points": pairs}, indent=2))
log("done")
