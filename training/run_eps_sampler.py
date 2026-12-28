"""Is the failure of the noise-prediction (eps) model caused by the sampler's first step? (added 2026-12-28)

PROTOCOL (fixed before scoring; all settings reported): the saved eps checkpoint (outputs_psl_recipe) and the final x0
PoseDiff-Gloss checkpoint are sampled for the VALIDATION labels with 50 DDIM steps, guidance 2, seed 1234, starting
at t = 999 (as in the paper), 980, 950 and 900 instead. At t=999 the eps -> x0 conversion multiplies the prediction
error by sqrt((1-a)/a). No test clip is used. Scores: BT-A, BT-B, share of clean estimates at the +-6 clamp at the
first and last step, and SD of the final sample (clean validation data for comparison).

    ..\\train_env\\Scripts\\python.exe run_eps_sampler.py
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
log = Logger(dst / "run_eps_sampler.log")
torch.set_num_threads(cfg["runtime"]["threads"])
layout = Layout(cfg["features"])
data = load_splits(cfg)
glosses, _ = load_meanings(cfg)
mean, std = compute_stats(data["train"].items, layout)
enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
cd, n, dc = layout.coord_dim, len(glosses), cfg["diffusion"]
rc = cfg["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(out / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg, out, layout, n, log)
yv = data["validation"].labels


@torch.no_grad()
def sample(model, diff, y, start, gen):
    """GaussianDiffusion.sample with a chosen first timestep and clamp statistics."""
    x = torch.randn(len(y), enc.length, layout.input_dim, generator=gen)
    null = torch.full_like(y, model.num_classes)
    ts = torch.linspace(start, 0, dc["sample_steps"]).round().long()
    clamp = []
    for i, t in enumerate(ts):
        tt = torch.full((len(y),), int(t), dtype=torch.long)
        u = model(x, tt, null)
        o = u + dc["guidance"] * (model(x, tt, y) - u)
        a = diff.alphas_cumprod[t]
        ap = diff.alphas_cumprod[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
        x0 = (x - (1 - a).sqrt() * o) / a.sqrt() if diff.prediction == "eps" else o
        clamp.append(float((x0.abs() >= 6).float().mean()))
        x0 = x0.clamp(-6, 6)
        x = ap.sqrt() * x0 + (1 - ap).sqrt() * (x - a.sqrt() * x0) / (1 - a).sqrt()
    return x, clamp[0], clamp[-1]


log(f"clean validation coordinates: SD {enc.clean(data['validation'].items)[..., :cd].std():.3f}")
res = {}
for pred, path in (("eps", R.ROOT / "outputs_psl_recipe" if hasattr(R, "ROOT") else out.parent / "outputs_psl_recipe"), ("x0", out)):
    model = R.build_generator("gcdm", cfg, layout, n, None)
    model = model[0] if isinstance(model, tuple) else model
    model.load_state_dict(load_ckpt(path / "checkpoints" / "gcdm" / "final.pt")["model"])
    model.eval()
    diff = GaussianDiffusion(dc["timesteps"], pred)
    for start in (999, 980, 950, 900):
        g, xs, cl = torch.Generator().manual_seed(1234), [], []
        for s in range(0, len(yv), 128):
            x, c0, c1 = sample(model, diff, torch.as_tensor(yv[s:s + 128], dtype=torch.long), start, g)
            x[..., cd:] = (x[..., cd:] + 1) / 2
            xs.append(x.numpy())
            cl.append((c0, c1))
        X = np.concatenate(xs).astype(np.float32)
        a = float((R.recognize(rec, enc.reencode(X), yv)[0] == 0).mean())
        b = float((R.recognize_final(final, *enc.decode_all(X), yv) == 0).mean())
        al = float(diff.alphas_cumprod[start])
        res[f"{pred}_{start}"] = r = {"btA": a, "btB": b, "sd": float(X[..., :cd].std()), "clamp_first": float(np.mean(cl, 0)[0]),
                                      "clamp_last": float(np.mean(cl, 0)[1]), "error_factor": ((1 - al) / al) ** .5}
        log(f"[{pred} start={start}] " + " ".join(f"{k}={v:.4f}" for k, v in r.items()))
write_atomic(dst / "eps_sampler.json", json.dumps(res, indent=2))
log("done")
