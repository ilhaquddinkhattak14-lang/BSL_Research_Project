"""Recognizer study: find a stronger back-translation evaluator, using the VALIDATION split only.

The test split is never touched here. Each variant is trained on the training signers and
scored on the validation signers (5, 12, 18); the best variant is then used by run_all.py.

Feature sets (per frame, shoulder-normalised coordinates):
  psl      - PSL encoding: 89 joints x (x, y, z) + 4 mask channels (the current recognizer input)
  hands    - x/y only (MediaPipe z is noisy): 7 upper-body + 42 hand joints, hand shape relative to the
             wrist (scaled by palm size), frame-to-frame velocity, 4 mask channels; no face
  hands_face - hands + 40 lip/eyebrow points

  ..\\train_env\\Scripts\\python.exe recognizer_study.py --variants hands_gru,hands_face_gru
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slp.common import (Augmenter, Layout, Logger, MemoryGuard, batches, compute_stats,  # noqa: E402
                        load_config, load_splits, lr_at, save_ckpt, write_atomic)
from slp.recognition import FeatureBuilder, HandDrop, build_model                        # noqa: E402

VARIANTS = {
    "psl_gru":        {"features": "psl", "model": "gru", "hidden": 128, "dropout": 0.1},
    "hands_gru":      {"features": "hands", "model": "gru", "hidden": 128, "dropout": 0.2},
    "hands_face_gru": {"features": "hands_face", "model": "gru", "hidden": 128, "dropout": 0.2},
    "hands_tf":       {"features": "hands", "model": "transformer", "d_model": 128, "dropout": 0.15},
    "hands_face_tf":  {"features": "hands_face", "model": "transformer", "d_model": 128, "dropout": 0.15},
    "hands_gru256":   {"features": "hands", "model": "gru", "hidden": 256, "dropout": 0.3},
    # hand-dropout augmentation: simulates MediaPipe losing the hands (validation signer 12 has the
    # right hand detected in only 34% of frames, against a busy patterned background)
    "hands_gru_drop":      {"features": "hands", "model": "gru", "hidden": 128, "dropout": 0.2, "hand_drop": True},
    "hands_face_gru_drop": {"features": "hands_face", "model": "gru", "hidden": 128, "dropout": 0.2, "hand_drop": True},
    "hands_tf_drop":       {"features": "hands", "model": "transformer", "d_model": 128, "dropout": 0.15,
                            "hand_drop": True},
}


@torch.no_grad()
def top_k(model, X, y, batch=256):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        out.append(model(torch.from_numpy(X[s:s + batch])).numpy())
    logits = np.concatenate(out)
    true = logits[np.arange(len(y)), y]
    rank = (logits > true[:, None]).sum(1)
    return float((rank == 0).mean()), float((rank < 5).mean())


@torch.no_grad()
def top_k_pred(model, X, batch=256):
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[s:s + batch])).argmax(1).numpy()
                           for s in range(0, len(X), batch)])


def run_variant(name, v, data, layout, cfg, args, log, out):
    run_dir = out / name
    res_path = run_dir / "result.json"
    if res_path.exists():
        log(f"[{name}] already done: {res_path.read_text(encoding='utf-8')[:200]}")
        return json.loads(res_path.read_text(encoding="utf-8"))
    rc = cfg["recognizer"]
    psl_stats = compute_stats(data["train"].items, layout)
    fb = FeatureBuilder(layout, v["features"])
    fb.fit(data["train"].items, cfg["data"]["seq_len"], psl_stats)
    aug = Augmenter(cfg["augment"], layout)
    if v.get("hand_drop"):
        aug = HandDrop(aug, layout)
    Xval, yval = fb.clean(data["validation"].items), data["validation"].labels
    val_s = data["validation"].signers
    in_dim = Xval.shape[-1]
    model = build_model(v, in_dim, 60)
    nparams = sum(p.numel() for p in model.parameters())
    log(f"[{name}] features={v['features']} dim={in_dim} model={v['model']} params={nparams:,} epochs={args.epochs}")
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    labels = torch.as_tensor(data["train"].labels, dtype=torch.long)
    guard = MemoryGuard(log)
    best, hist, t_start = (-1.0, 0.0, 0), [], time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch, args.epochs, rc["lr"], 3)
        rng = np.random.default_rng(3000 + epoch)
        torch.manual_seed(3000 + epoch)
        model.train()
        tot = nb = 0
        for idx in batches(len(data["train"]), rc["batch_size"], rng):
            guard.check()
            x = torch.from_numpy(fb.augmented(data["train"].items, idx, aug, rng))
            loss = F.cross_entropy(model(x), labels[idx], label_smoothing=rc["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        t1, t5 = top_k(model, Xval, yval)
        if t1 > best[0]:
            best = (t1, t5, epoch + 1)
            save_ckpt(run_dir / "best_val.pt", {"model": model.state_dict(), "variant": v, "epoch": epoch + 1,
                                                "feat_mean": fb.mean, "feat_std": fb.std, "val_top1": t1})
        hist.append({"epoch": epoch + 1, "loss": tot / nb, "val_top1": t1, "val_top5": t5})
        per = {int(s): float((top_k_pred(model, Xval[val_s == s]) == yval[val_s == s]).mean()) for s in np.unique(val_s)}
        hist[-1]["per_signer"] = per
        log(f"[{name}] epoch {epoch + 1}/{args.epochs} loss {tot / nb:.4f} val top-1 {t1:.3f} top-5 {t5:.3f} "
            f"(best {best[0]:.3f} @ {best[2]}) per signer {per} {time.time() - t0:.0f}s")
    res = {"variant": name, **v, "params": nparams, "epochs": args.epochs, "best_val_top1": best[0],
           "best_val_top5": best[1], "best_epoch": best[2], "minutes": (time.time() - t_start) / 60,
           "history": hist}
    write_atomic(res_path, json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="hands_gru,hands_face_gru,hands_tf")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    torch.set_num_threads(args.threads)
    out = cfg["paths"]["output"] / "recognizer_study"
    log = Logger(out / "study.log")
    layout = Layout(cfg["features"])
    data = load_splits(cfg)
    log(f"=== recognizer study: {args.variants} (validation signers {sorted(set(data['validation'].signers.tolist()))}; "
        f"test split not used)")
    summary = {}
    for name in [v for v in args.variants.split(",") if v]:
        summary[name] = run_variant(name, VARIANTS[name], data, layout, cfg, args, log, out)
    for name, r in summary.items():
        log(f"  {name}: best val top-1 {r['best_val_top1']:.3f} top-5 {r['best_val_top5']:.3f} (epoch {r['best_epoch']})")


if __name__ == "__main__":
    main()
