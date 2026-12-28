"""Corrections that need no retraining (added 2026-12-28).

PROTOCOL (fixed before these scores were seen, except that a code audit had already tried variant 1 on one
sequence per sign and guidance 1/2/3 on 180 samples; this is stated because it means the direction was known):
  1  AR-Transformer rollout. In training the coordinates of absent joints are exactly 0 and flags are 0/1, but
     ARTransformer.generate feeds back unconstrained coordinates (never supervised for absent joints) and soft flags.
     Correction, chosen because it is the training input format and not by score: flags thresholded at 0.5 and
     coordinates of absent joints set to 0 before a frame is fed back. Test labels, same as the paper.
  2  AR one-step error: teacher-forced MSE on all validation clips vs copying the previous frame.
  3  Guidance of the three diffusion models: w in {1, 1.5, 2, 2.5, 3, 4, 5} on the VALIDATION labels, seed 1234,
     selected by BT-A (BT-B was trained on the validation signers; reported only). The selected w is then
     generated for the test labels once and reported next to w = 2.

    ..\\train_env\\Scripts\\python.exe run_fixes.py
"""
import json

import numpy as np
import torch

import run_all as R
from slp.common import Encoder, Layout, Logger, compute_stats, load_ckpt, load_config, load_meanings, load_splits, write_atomic
from slp.models import BiGRUClassifier, GaussianDiffusion

cfg = load_config()
out = cfg["paths"]["output"]
dst = out / "baselines"
log = Logger(dst / "run_fixes.log")
torch.set_num_threads(cfg["runtime"]["threads"])
layout = Layout(cfg["features"])
data = load_splits(cfg)
glosses, english = load_meanings(cfg)
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
cd, n, part = layout.coord_dim, len(glosses), torch.as_tensor(np.asarray(layout.part_of_joint))
rc = cfg["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, layout, n, log)
ref = R.real_reference(data, enc, rec, cfg, log)
yt, va = data["test"].labels, data["validation"]
res = {}


def load(name):
    m = R.build_generator(name, cfg, layout, n, text)
    m.load_state_dict(load_ckpt(out / "checkpoints" / name / "final.pt")["model"])
    return m.eval()


def test_eval(tag, X):
    m = R.evaluate(tag, X, data, enc, rec, ref, cfg, glosses, final)
    res[tag] = m
    np.savez_compressed(out / "baselines" / f"gen_{tag}.npz", x=X.astype(np.float16))
    log(f"[TEST {tag}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)))


text = R.text_embeddings(cfg, english, log)
ar = load("signllm")


@torch.no_grad()
def rollout(y):
    prev = torch.zeros(len(y), 0, layout.input_dim)
    for _ in range(enc.length):
        o = ar._run(y, prev)[:, -1:]
        f = (torch.sigmoid(o[..., cd:]) > 0.5).float()
        prev = torch.cat([prev, torch.cat([o[..., :cd] * f[..., part].repeat_interleave(3, -1), f], -1)], 1)
    return prev


one = rollout(torch.arange(n))                      # deterministic: one sequence per sign
test_eval("signllm_gated", one.numpy()[yt].astype(np.float32))

c = torch.as_tensor(enc.clean(va.items))
q = (c[..., cd:] > .5)[..., part].repeat_interleave(3, -1)[:, 1:]
se = cp = cnt = 0.0
with torch.no_grad():
    for s in range(0, len(c), 128):
        x, w = c[s:s + 128], q[s:s + 128]
        o = ar(torch.as_tensor(va.labels[s:s + 128]).long(), x)
        se += float(((o[:, 1:, :cd] - x[:, 1:, :cd]) ** 2 * w).sum())
        cp += float(((x[:, :-1, :cd] - x[:, 1:, :cd]) ** 2 * w).sum())
        cnt += float(w.sum())
res["ar_one_step_val_mse"] = {"model": se / cnt, "copy_previous_frame": cp / cnt}
log(f"AR one-step validation MSE {res['ar_one_step_val_mse']}")

diff = GaussianDiffusion(cfg["diffusion"]["timesteps"], "x0")
for name in ("gcdm", "gcdm_minilm", "gcdm_clip"):
    m, sweep = load(name), {}
    for w in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        cfg["diffusion"]["guidance"] = w
        X = R.generate(name, m, diff, va.labels, enc, cfg, 1234, log=lambda s: None)
        a = float((R.recognize(rec, enc.reencode(X), va.labels)[0] == 0).mean())
        b = float((R.recognize_final(final, *enc.decode_all(X), va.labels) == 0).mean())
        sweep[w] = [a, b]
        log(f"[VAL {name} w={w}] BT-A={a:.4f} BT-B={b:.4f}")
    best = max(sweep, key=lambda k: sweep[k][0])
    res[f"{name}_guidance_val"] = {str(k): v for k, v in sweep.items()} | {"selected": best}
    if best != 2.0:
        cfg["diffusion"]["guidance"] = best
        test_eval(f"{name}_w{best}", R.generate(name, m, diff, yt, enc, cfg, cfg["evaluation"]["seed"], log=lambda s: None))
    write_atomic(dst / "fixes.json", json.dumps(res, indent=2))
log("done")
