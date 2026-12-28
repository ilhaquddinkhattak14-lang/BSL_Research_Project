"""Saved evidence: accuracy of BT-A and BT-B on real test clips by signer and by sign, and its rank correlation with the
accuracy of the generators per sign (mean of three seeds). Added 2026-12-28; no training.

    ..\\train_env\\Scripts\\python.exe run_real_by_signer.py
"""
import json

import numpy as np
import torch
from scipy.stats import spearmanr

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier

cfg = load_config(); out = cfg["paths"]["output"]; log = Logger(out / "baselines" / "run_real_by_signer.log"); torch.set_num_threads(1)
L = Layout(cfg["features"]); D = load_splits(cfg); gl, en = load_meanings(cfg); n = len(gl)
m, s = compute_stats(D["train"].items, L); enc = Encoder(L, m, s, cfg["data"]["seq_len"]); te = D["test"]; y = te.labels
rc = cfg["recognizer"]; rec = BiGRUClassifier(L.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
X = enc.clean(te.items); A = R.recognize(rec, X, y)[0] == 0
B = R.recognize_final(R.load_final_recognizer(cfg, out, L, n, log), *enc.decode_all(X), y) == 0
res = {"by_signer": {str(u): {"clips": int((te.signers == u).sum()), "btA": float(A[te.signers == u].mean()), "btB": float(B[te.signers == u].mean())} for u in np.unique(te.signers)}}
q = np.array([B[y == g].mean() for g in range(n)]); res["btB_by_sign"] = {gl[g]: float(q[g]) for g in range(n)}
J = lambda p: json.loads(p.read_text(encoding="utf8")); S = out.parent / "outputs_seeds"; res["spearman_real_vs_generated"] = {}
for k in ("gcdm", "gcdm_minilm", "gcdm_clip", "signllm_gated"):
    f = [J(out / "baselines" / "fixes.json")[k] if k == "signllm_gated" else J(out / "results" / f"{k}.json")["metrics"]] + [J(S / f"seed{i}" / "results" / f"{k}.json")["metrics"] for i in (1, 2)]
    r = spearmanr(q, np.mean([[a["bt2_top1_per_gloss"][g] for g in gl] for a in f], 0)); res["spearman_real_vs_generated"][k] = [float(r.statistic), float(r.pvalue)]
hand = np.array([[bool(z) for z in (enc.decode_all(X[i:i + 1])[1][0][:, 2:4].max(1) > 0)] for i in range(len(X))]); res["share_test_frames_without_hand"] = float(1 - hand.mean())
write_atomic(out / "baselines" / "real_by_signer.json", json.dumps(res, indent=2)); log(json.dumps({k: v for k, v in res.items() if k != "btB_by_sign"}))
