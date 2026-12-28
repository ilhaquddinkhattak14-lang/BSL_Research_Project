"""Repeat the five generators with further training seeds (started 2026-12-28).

PROTOCOL (fixed before any result): architecture, data, augmentation, optimiser and 126 epochs exactly as in
run_all.py/config.toml; final-epoch weights; no selection between seeds, every finished run is reported. Seed 0 is
the original run. A seed changes the initial weights, batch order, augmentation, diffusion noise, dropout and the
sampling noise (1234 + seed). The evaluators (BT-A, BT-B) and DTW references stay fixed. The AR-Transformer is scored
twice from the same weights: "signllm" = original rollout, "signllm_gated" = rollout in the training input format
(see run_fixes.py). Resumable: run the same command again after an interruption.

    ..\\train_env\\Scripts\\python.exe run_seeds.py [--seeds 1,2] [--smoke]
"""
import argparse
import copy
import json
import sys
import time

import numpy as np
import torch

import run_all as R
from slp.common import (Augmenter, Encoder, Layout, Logger, MemoryGuard, acquire_lock, compute_stats, keep_awake,
                        load_ckpt, load_config, load_meanings, load_splits, write_atomic)
from slp.models import BiGRUClassifier, GaussianDiffusion

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="1,2")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
cfg0 = load_config()
src = cfg0["paths"]["output"]                                        # evaluators of the original run
root = src.parent / ("outputs_seeds_smoke" if args.smoke else "outputs_seeds")
root.mkdir(exist_ok=True)
log = Logger(root / "run_seeds.log")
if not acquire_lock(root / "run.lock"):
    log("another run_seeds is already running - exiting (code 3)")
    sys.exit(3)
rt = cfg0["runtime"]
R.GUARD = MemoryGuard(log, rt["memory_pause_gb"], rt["memory_resume_gb"])
keep_awake()
torch.set_num_threads(rt["threads"])
layout = Layout(cfg0["features"])
data = load_splits(cfg0)
glosses, english = load_meanings(cfg0)
n, cd, part = len(glosses), layout.coord_dim, torch.as_tensor(np.asarray(layout.part_of_joint))
text = R.text_embeddings(cfg0, english, log)
mean, std = compute_stats(data["train"].items, layout)                # always the full training split
enc = Encoder(layout, mean, std, cfg0["data"]["seq_len"])
if args.smoke:
    data = {"train": data["train"].subset(320), "validation": data["validation"].subset(64), "test": data["test"].subset(120)}
    cfg0["train"].update(epochs=2, warmup_epochs=1, val_every=1)
    cfg0["diffusion"]["sample_steps"] = 5
aug = Augmenter(cfg0["augment"], layout)
rc = cfg0["recognizer"]
rec = BiGRUClassifier(layout.input_dim, n, rc["hidden"], rc["layers"], rc["dropout"])
rec.load_state_dict(load_ckpt(src / "checkpoints" / "recognizer" / "best_val.pt")["model"])
final = R.load_final_recognizer(cfg0, src, layout, n, log)
ref = R.real_reference(data, enc, rec, cfg0, log)
yt = data["test"].labels


@torch.no_grad()
def gated_rollout(model, y):
    """AR rollout whose fed-back frames have the training format: 0/1 flags, 0 for absent joints."""
    model.eval()
    prev = torch.zeros(len(y), 0, layout.input_dim)
    for _ in range(enc.length):
        o = model._run(y, prev)[:, -1:]
        f = (torch.sigmoid(o[..., cd:]) > 0.5).float()
        prev = torch.cat([prev, torch.cat([o[..., :cd] * f[..., part].repeat_interleave(3, -1), f], -1)], 1)
    return prev.numpy()


for seed in [int(s) for s in args.seeds.split(",")]:
    cfg = copy.deepcopy(cfg0)
    cfg["runtime"]["seed"] = seed
    out = root / f"seed{seed}"
    for d in ("checkpoints", "results", "generated"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for name in ("gnn_lstm", "gcdm", "gcdm_minilm", "gcdm_clip", "signllm"):
        tags = [name] + (["signllm_gated"] if name == "signllm" else [])
        if all((out / "results" / f"{t}.json").exists() for t in tags):
            log(f"seed {seed} {name}: already finished")
            continue
        log(f"--- seed {seed} {name}")
        torch.manual_seed(seed)                                      # set per model: weights do not depend on order
        model = R.build_generator(name, cfg, layout, n, text)
        kind = R.SPECS[name]["kind"]
        diff = GaussianDiffusion(cfg["diffusion"]["timesteps"], cfg["diffusion"]["prediction"]) if kind == "diffusion" else None
        ck = R.train_generator(name, out / "checkpoints" / name, model, diff, data, enc, aug, cfg, log)
        for t in tags:
            X = (gated_rollout(model, torch.arange(n))[yt] if t == "signllm_gated" else
                 R.generate(name, model, diff, yt, enc, cfg, cfg["evaluation"]["seed"] + seed, log=lambda s: None))
            X = X.astype(np.float32)
            np.savez(out / "generated" / f"{t}.npz", x=X.astype(np.float16), labels=yt)
            m = R.evaluate(t, X, data, enc, rec, ref, cfg, glosses, final)
            write_atomic(out / "results" / f"{t}.json", json.dumps(
                {"model": t, "seed": seed, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "train_seconds": ck["elapsed"],
                 "metrics": m, "history": ck["history"]}, indent=2))
            log(f"[seed {seed} {t}] " + " ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)))
write_atomic(root / "complete.json", json.dumps({"seeds": args.seeds, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
log("=== all seeds done")
