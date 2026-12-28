"""Train and compare the five G2 PSL sign-production models on BSL (BdSLW60).

Stages (each one is skipped or resumed if its output already exists):
  1. feature cache from the train/validation/test H5 files
  2. frozen MiniLM and CLIP text embeddings of the 60 English meanings
  3. back-translation recognizer (PSL BiGRU) trained on real BSL training clips
  4. for each generator: train -> generate one sequence per test clip -> evaluate
  5. comparison report, CSV and figures

  ..\\train_env\\Scripts\\python.exe run_all.py [--smoke] [--only gcdm,signllm]
"""
import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slp import metrics                                                   # noqa: E402
from slp.common import (Augmenter, Encoder, Layout, Logger, MemoryGuard, Resumable, acquire_lock,  # noqa: E402
                        batches, build_cache, compute_stats, free_memory_gb, keep_awake, load_ckpt,
                        load_config, load_meanings, load_splits, lr_at, save_ckpt, write_atomic)

GUARD = None            # MemoryGuard, set in main(); pauses work when the machine is low on memory


def guard_check():
    if GUARD is not None:
        GUARD.check()
from slp.models import (ARTransformer, BiGRUClassifier, Denoiser, GaussianDiffusion, GNNLSTM,  # noqa: E402
                        count_params)
from slp.recognition import FeatureBuilder, build_model                                  # noqa: E402

SPECS = {
    "gcdm": {"title": "GCDM (gloss-conditioned diffusion)", "kind": "diffusion", "cond": "label",
             "paper": "Tang et al., Gloss-driven Conditional Diffusion Models for Sign Language Production, ACM TOMM 2025"},
    "gcdm_minilm": {"title": "GCDM + MiniLM", "kind": "diffusion", "cond": "minilm",
                    "paper": "Wang et al., MiniLM, NeurIPS 2020 (all-MiniLM-L6-v2 text encoder, frozen)"},
    "gcdm_clip": {"title": "GCDM + CLIP", "kind": "diffusion", "cond": "clip",
                  "paper": "Radford et al., CLIP, ICML 2021 (ViT-B/32 text encoder, frozen)"},
    "gnn_lstm": {"title": "GNN-LSTM (Neural Sign Actors-inspired)", "kind": "gnn_lstm", "cond": "label",
                 "paper": "Baltatzis et al., Neural Sign Actors, CVPR 2024"},
    "signllm": {"title": "SignLLM-inspired Transformer", "kind": "signllm", "cond": "label",
                "paper": "Fang et al., SignLLM, ICCV Workshops 2025"},
}


# --------------------------------------------------------------------------- text embeddings

def text_embeddings(cfg, english, log):
    path = cfg["paths"]["text_cache"]
    if path.exists():
        z = np.load(path)
        if list(z["texts"]) == list(english):
            return {"minilm": z["minilm"], "clip": z["clip"]}
    log("  text: encoding meanings with MiniLM and CLIP (downloads the models once)")
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(cfg["text"]["minilm"], device="cpu")
    mini = st.encode(list(english), normalize_embeddings=True, convert_to_numpy=True)
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(cfg["text"]["clip"])
    clip_model = CLIPTextModelWithProjection.from_pretrained(cfg["text"]["clip"]).eval()
    with torch.no_grad():
        e = clip_model(**tok(list(english), padding=True, return_tensors="pt")).text_embeds
    clip = F.normalize(e, dim=-1).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, texts=np.array(english), minilm=mini.astype(np.float32), clip=clip.astype(np.float32))
    log(f"  text: MiniLM {mini.shape}, CLIP {clip.shape}")
    return {"minilm": mini, "clip": clip}


# --------------------------------------------------------------------------- recognizer

@torch.no_grad()
def recognize(model, X, y, batch=256):
    model.eval()
    logits, feats = [], []
    for s in range(0, len(X), batch):
        x = torch.from_numpy(np.ascontiguousarray(X[s:s + batch]))
        f = model.features(x)
        feats.append(f.numpy())
        logits.append(model.head(f).numpy())
    logits = np.concatenate(logits)
    true = logits[np.arange(len(y)), y]
    ranks = (logits > true[:, None]).sum(1)
    return ranks, np.concatenate(feats)


def load_final_recognizer(cfg, out, layout, num_classes, log):
    """The second evaluator from train_final_recognizer.py (ensemble, 15 signers); None until it is trained."""
    fc = cfg.get("final_recognizer")
    if not fc:
        return None
    members = []
    for name in fc["members"]:
        ck = load_ckpt(out / "checkpoints" / "final_recognizer" / name / "final.pt")
        if ck is None:
            log(f"  final recognizer: {name} not trained yet - second back-translation score skipped for now")
            return None
        fb = FeatureBuilder(layout, ck["variant"]["features"])
        fb.mean, fb.std, fb.length = ck["feat_mean"], ck["feat_std"], cfg["data"]["seq_len"]
        model = build_model(ck["variant"], len(fb.mean) + 4, num_classes)
        model.load_state_dict(ck["model"])
        model.eval()
        members.append((model, fb))
    log(f"  final recognizer: {fc['members']} trained on signers {ck['signers']}")
    return members


def wait_for_final_recognizer(cfg, out, log, max_hours=8.0, idle_minutes=20):
    """At the end of the run, wait while train_final_recognizer.py is still training (its log keeps growing)."""
    fc = cfg.get("final_recognizer")
    if not fc:
        return
    ck_dir, log_path = out / "checkpoints" / "final_recognizer", out / "logs" / "final_recognizer.log"
    t_end, announced = time.time() + max_hours * 3600, False
    while time.time() < t_end:
        if all((ck_dir / n / "final.pt").exists() for n in fc["members"]):
            return
        if not log_path.exists() or time.time() - log_path.stat().st_mtime > idle_minutes * 60:
            log(f"  final recognizer is not training (no log activity for {idle_minutes} min) - continuing without it")
            return
        if not announced:
            log("  all generators done; waiting for train_final_recognizer.py to finish")
            announced = True
        time.sleep(60)


@torch.no_grad()
def recognize_final(members, coords, mask, y, batch=256):
    """Ranks of the true sign under the final recognizer (softmax averaged over members).
    coords/mask are decoded fixed-length sequences, as from Encoder.decode_all."""
    probs = 0.0
    for model, fb in members:
        X = np.stack([fb(c, m) for c, m in zip(coords, mask)])
        probs = probs + np.concatenate([torch.softmax(model(torch.from_numpy(X[s:s + batch])), 1).numpy()
                                        for s in range(0, len(X), batch)])
    true = probs[np.arange(len(y)), y]
    return (probs > true[:, None]).sum(1)


def train_recognizer(run_dir, data, enc, aug, cfg, log, num_classes):
    rc = cfg["recognizer"]
    model = BiGRUClassifier(enc.layout.input_dim, num_classes, rc["hidden"], rc["layers"], rc["dropout"])
    best_path, final_path = run_dir / "best_val.pt", run_dir / "final.pt"
    if final_path.exists():
        model.load_state_dict(load_ckpt(best_path)["model"])
        return model, load_ckpt(final_path)
    train, val = data["train"], data["validation"]
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    r = Resumable(run_dir, model, opt, cfg["runtime"]["save_every"], log)
    Xval, yval = enc.clean(val.items), val.labels
    best = load_ckpt(best_path)
    best_acc = best["val_top1"] if best else -1.0
    labels = torch.as_tensor(train.labels, dtype=torch.long)
    hist = r.extra.get("history", [])
    for epoch in range(r.start, rc["epochs"]):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch, rc["epochs"], rc["lr"], rc["warmup_epochs"])
        rng = np.random.default_rng(3000 + epoch)
        torch.manual_seed(3000 + epoch)
        model.train()
        tot, nb = 0.0, 0
        for idx in batches(len(train), rc["batch_size"], rng):
            guard_check()
            x = torch.from_numpy(enc.augmented(train.items, idx, aug, rng))
            loss = F.cross_entropy(model(x), labels[idx], label_smoothing=rc["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        rk, _ = recognize(model, Xval, yval)
        vacc = float((rk == 0).mean())
        if vacc > best_acc:
            best_acc = vacc
            save_ckpt(best_path, {"model": model.state_dict(), "epoch": epoch + 1, "val_top1": vacc})
        hist.append({"epoch": epoch + 1, "loss": tot / nb, "val_top1": vacc})
        r.extra["history"] = hist
        log(f"  [recognizer] epoch {epoch + 1}/{rc['epochs']} loss {tot / nb:.4f} val top-1 {vacc:.3f} "
            f"(best {best_acc:.3f}) {time.time() - t0:.0f}s")
        r.end_epoch(epoch, rc["epochs"])
    info = {"elapsed": r.total_elapsed(), "best_val_top1": best_acc, "history": hist,
            "best_epoch": load_ckpt(best_path)["epoch"]}
    save_ckpt(final_path, info)
    model.load_state_dict(load_ckpt(best_path)["model"])
    return model, info


# --------------------------------------------------------------------------- generators

def build_generator(name, cfg, layout, num_classes, text):
    spec = SPECS[name]
    if spec["kind"] == "diffusion":
        dc = cfg["diffusion"]
        tt = None if spec["cond"] == "label" else text[spec["cond"]]
        return Denoiser(layout.input_dim, num_classes, dc["d_model"], dc["layers"], dc["heads"], dc["ff_dim"],
                        text_table=tt)
    if spec["kind"] == "gnn_lstm":
        return GNNLSTM(layout.num_joints, layout.graph_edges(), num_classes, **cfg["gnn_lstm"])
    sc = {k: v for k, v in cfg["signllm"].items() if k != "input_noise"}
    return ARTransformer(layout.input_dim, num_classes, **sc)


def to_diff(x, cd):
    x = x.clone()
    x[..., cd:] = x[..., cd:] * 2 - 1
    return x


def reg_loss(pred, target, cd, part_idx):
    pres = target[..., cd:][..., part_idx].repeat_interleave(3, dim=-1)
    mse = (((pred[..., :cd] - target[..., :cd]) ** 2) * pres).sum() / pres.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(pred[..., cd:], target[..., cd:])
    return mse + bce


def compute_loss(name, model, diff, x, y, cfg, layout, part_idx, train=True, generator=None):
    kind, cd = SPECS[name]["kind"], layout.coord_dim
    if kind == "diffusion":
        return diff.loss(model, to_diff(x, cd), y, cfg["diffusion"]["label_dropout"] if train else 0.0, generator)
    if kind == "gnn_lstm":
        return reg_loss(model(y, x.size(1)), x, cd, part_idx)
    x_in = x.clone()
    if train:
        x_in[..., :cd] += cfg["signllm"]["input_noise"] * torch.randn_like(x_in[..., :cd])
    return reg_loss(model(y, x_in), x, cd, part_idx)


def train_generator(name, run_dir, model, diff, data, enc, aug, cfg, log):
    tc, layout = cfg["train"], enc.layout
    final_path = run_dir / "final.pt"
    if final_path.exists():
        ck = load_ckpt(final_path)
        model.load_state_dict(ck["model"])
        return ck
    part_idx = torch.as_tensor(layout.part_of_joint)
    train = data["train"]
    val = data["validation"].subset(tc["val_max_samples"], seed=1)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    r = Resumable(run_dir, model, opt, cfg["runtime"]["save_every"], log)
    clean = None if tc["augment"] else enc.clean(train.items)
    Xval = torch.from_numpy(enc.clean(val.items))
    yval = torch.as_tensor(val.labels, dtype=torch.long)
    labels = torch.as_tensor(train.labels, dtype=torch.long)
    hist = r.extra.get("history", [])
    epochs = tc["epochs"]
    for epoch in range(r.start, epochs):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(epoch, epochs, tc["lr"], tc["warmup_epochs"])
        base = 2000 + 1_000_000 * cfg["runtime"]["seed"]        # seed 0 = the original runs
        rng = np.random.default_rng(base + epoch)
        torch.manual_seed(base + epoch)
        model.train()
        tot, nb = 0.0, 0
        for idx in batches(len(train), tc["batch_size"], rng):
            guard_check()
            x = enc.augmented(train.items, idx, aug, rng) if clean is None else clean[idx]
            loss = compute_loss(name, model, diff, torch.from_numpy(x), labels[idx], cfg, layout, part_idx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            tot += loss.item()
            nb += 1
        entry = {"epoch": epoch + 1, "train_loss": tot / nb}
        if (epoch + 1) % tc["val_every"] == 0 or epoch + 1 == epochs:
            model.eval()
            gen = torch.Generator().manual_seed(7)
            with torch.no_grad():
                vl = [compute_loss(name, model, diff, Xval[s:s + 128], yval[s:s + 128], cfg, layout, part_idx,
                                   train=False, generator=gen).item() for s in range(0, len(Xval), 128)]
            entry["val_loss"] = float(np.mean(vl))
        hist.append(entry)
        r.extra["history"] = hist
        dt = time.time() - t0
        eta = dt * (epochs - epoch - 1) / 3600
        log(f"  [{name}] epoch {epoch + 1}/{epochs} loss {entry['train_loss']:.4f}"
            + (f" val {entry['val_loss']:.4f}" if "val_loss" in entry else "") + f" {dt:.0f}s (ETA {eta:.1f} h)")
        r.end_epoch(epoch, epochs)
    ck = {"model": model.state_dict(), "elapsed": r.total_elapsed(), "history": hist}
    save_ckpt(final_path, ck)
    return ck


@torch.no_grad()
def generate(name, model, diff, labels, enc, cfg, seed, batch=128, log=print):
    model.eval()
    layout, L, cd = enc.layout, enc.length, enc.layout.coord_dim
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in range(0, len(labels), batch):
        if GUARD is not None:
            GUARD.check(force=True)
        y = torch.as_tensor(labels[s:s + batch], dtype=torch.long)
        kind = SPECS[name]["kind"]
        if kind == "diffusion":
            dc = cfg["diffusion"]
            x = diff.sample(model, y, L, layout.input_dim, dc["sample_steps"], dc["guidance"], g)
            x[..., cd:] = (x[..., cd:] + 1) / 2
        elif kind == "gnn_lstm":
            p = model(y, L)
            x = torch.cat([p[..., :cd], torch.sigmoid(p[..., cd:])], dim=-1)
        else:
            x = model.generate(y, L, cd)
        out.append(x.numpy())
        log(f"  [{name}] generated {min(s + batch, len(labels))}/{len(labels)}")
    return np.concatenate(out).astype(np.float32)


# --------------------------------------------------------------------------- evaluation

def real_reference(data, enc, recognizer, cfg, log):
    """Reference numbers computed on real videos (what a perfect generator would score)."""
    layout, test = enc.layout, data["test"]
    Xreal = enc.clean(test.items)
    coords, mask = enc.decode_all(Xreal)
    pres = mask[..., layout.part_of_joint].astype(bool)
    rk, feats = recognize(recognizer, Xreal, test.labels)
    Xval = enc.clean(data["validation"].items)
    _, vfeats = recognize(recognizer, Xval, data["validation"].labels)
    # DTW reference: each test clip vs a random training clip of the same sign (a different, real signer)
    rng = np.random.default_rng(cfg["evaluation"]["seed"])
    tr = data["train"]
    partner = np.array([rng.choice(np.where(tr.labels == lab)[0]) for lab in test.labels])
    Xpart = enc.clean([tr.items[i] for i in partner])
    pc, _ = enc.decode_all(Xpart)
    hands = list(range(layout.left_slice.start, layout.right_slice.stop))
    dtw_all, _ = metrics.dtw_mje(pc, coords, pres)
    dtw_hands, _ = metrics.dtw_mje(pc, coords, pres, joints=hands)
    ref = {
        "coords": coords, "pres": pres, "feats": feats, "mask": mask,
        "summary": {
            "recognizer_test_top1": float((rk == 0).mean()), "recognizer_test_top5": float((rk < 5).mean()),
            "dtw_mje_all": dtw_all, "dtw_mje_hands": dtw_hands,
            "fid": metrics.frechet_distance(vfeats, feats),
            "diversity": metrics.diversity(coords, pres, test.labels,
                                           cfg["evaluation"]["diversity_pairs_per_gloss"], cfg["evaluation"]["seed"]),
            "right_hand_presence": float(mask[..., 3].mean()), "left_hand_presence": float(mask[..., 2].mean()),
        },
    }
    log(f"  reference (real test videos): {json.dumps(ref['summary'])}")
    return ref


def final_bt(members, coords, mask, labels, glosses):
    rk = recognize_final(members, coords, mask, labels)
    return {"bt2_top1": float((rk == 0).mean()), "bt2_top5": float((rk < 5).mean()),
            "bt2_top1_per_gloss": {glosses[lab]: float((rk[labels == lab] == 0).mean()) for lab in np.unique(labels)}}


def evaluate(name, Xgen, data, enc, recognizer, ref, cfg, glosses, final_rec=None):
    layout, test = enc.layout, data["test"]
    rk, feats = recognize(recognizer, enc.reencode(Xgen), test.labels)
    coords, mask = enc.decode_all(Xgen)
    extra = final_bt(final_rec, coords, mask, test.labels, glosses) if final_rec else {}
    pres = mask[..., layout.part_of_joint].astype(bool)
    hands = list(range(layout.left_slice.start, layout.right_slice.stop))
    dtw_all, _ = metrics.dtw_mje(coords, ref["coords"], ref["pres"])
    dtw_hands, _ = metrics.dtw_mje(coords, ref["coords"], ref["pres"], joints=hands)
    per_gloss = {glosses[lab]: float((rk[test.labels == lab] == 0).mean()) for lab in np.unique(test.labels)}
    return {
        "bt_top1": float((rk == 0).mean()), "bt_top5": float((rk < 5).mean()),
        "dtw_mje_all": dtw_all, "dtw_mje_hands": dtw_hands,
        "fid": metrics.frechet_distance(ref["feats"], feats),
        "diversity": metrics.diversity(coords, pres, test.labels, cfg["evaluation"]["diversity_pairs_per_gloss"],
                                       cfg["evaluation"]["seed"]),
        "right_hand_presence": float(mask[..., 3].mean()), "left_hand_presence": float(mask[..., 2].mean()),
        "bt_top1_per_gloss": per_gloss,
        **extra,
    }


# --------------------------------------------------------------------------- figures and report

def draw_figure(path, title, coords, mask, labels, glosses, layout, pick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frames = np.linspace(0, coords.shape[1] - 1, 5).round().astype(int)
    rows = [g for g in pick if g in glosses]
    fig, axes = plt.subplots(len(rows), len(frames), figsize=(2.2 * len(frames), 2.4 * len(rows)), squeeze=False)
    edges = layout.edges()
    for r, g in enumerate(rows):
        lab = glosses.index(g)
        idx = np.where(labels == lab)[0]
        for c, f in enumerate(frames):
            ax = axes[r][c]
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(1.6, -1.4)
            if c == 0:
                ax.set_ylabel(g)
            if r == 0:
                ax.set_title(f"frame {f}", fontsize=8)
            if not len(idx):
                continue
            xy, m = coords[idx[0], f, :, :2], mask[idx[0], f]
            pres = m[layout.part_of_joint].astype(bool)
            for a, b in edges:
                if pres[a] and pres[b]:
                    hand = a >= layout.left_slice.start
                    ax.plot(xy[[a, b], 0], xy[[a, b], 1], color="#2a9d8f" if hand else "#333333", lw=1)
            face = range(layout.face_slice.start, layout.face_slice.stop)
            fx = [i for i in face if pres[i]]
            ax.scatter(xy[fx, 0], xy[fx, 1], s=1, color="#888888")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pct(v):
    return f"{100 * v:.1f}%"


def write_report(out, cfg, results, ref, rec_info, data, smoke):
    rows = [(n, results[n]) for n in cfg["models"]["run"] if n in results]
    has2 = bool(rows) and all("bt2_top1" in r["metrics"] for _, r in rows)
    key = "bt2_top1" if has2 else "bt_top1"
    ranked = sorted(rows, key=lambda kv: (-kv[1]["metrics"][key], kv[1]["metrics"]["dtw_mje_all"]))
    best = ranked[0][0] if ranked else None
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["model", "title", "params", "train_hours", "bt_top1", "bt_top5", "bt2_top1", "bt2_top5",
                "dtw_mje_all", "dtw_mje_hands", "fid", "diversity", "right_hand_presence"])
    for n, r in rows:
        m = r["metrics"]
        w.writerow([n, SPECS[n]["title"], r["params"], round(r["train_seconds"] / 3600, 2), m["bt_top1"],
                    m["bt_top5"], m.get("bt2_top1", ""), m.get("bt2_top5", ""), m["dtw_mje_all"],
                    m["dtw_mje_hands"], m["fid"], m["diversity"],
                    m["right_hand_presence"]])
    write_atomic(out / "results" / "comparison.csv", buf.getvalue())
    s = ref["summary"]
    tr, va, te = data["train"], data["validation"], data["test"]
    L = []
    L.append("# BSL (BdSLW60) sign language production: comparison of the five G2 PSL models\n")
    if smoke:
        L.append("> **SMOKE TEST** - tiny subset and 2 epochs. These numbers only show that the pipeline runs.\n")
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Config: `training/config.toml`.\n")
    L.append("## Setup\n")
    L.append(f"- Data: BdSLW60, 60 Bangla signs. Signer-independent split: train {len(tr)} clips "
             f"(signers {sorted(set(tr.signers.tolist()))}), validation {len(va)} "
             f"(signers {sorted(set(va.signers.tolist()))}), test {len(te)} (signers {sorted(set(te.signers.tolist()))}).")
    L.append("- Task: produce the pose sequence of a sign from its gloss (or its English meaning for MiniLM/CLIP). "
             "One sequence is generated for every test clip and compared with that clip.")
    L.append("- Features per frame (same as PSL): 89 joints x 3 (7 upper-body pose, 40 lip/eyebrow, 2 x 21 hand) "
             f"+ 4 detection-mask channels = 271 values; {cfg['data']['seq_len']} frames by nearest-frame resampling. "
             "Left-dominant clips are mirrored to right-dominant in all splits.")
    L.append(f"- Training (identical for all five, PSL diffusion settings): AdamW lr {cfg['train']['lr']}, "
             f"batch {cfg['train']['batch_size']}, {cfg['train']['epochs']} epochs "
             f"(= the {800 * 1026:,} training samples the PSL diffusion run saw), {cfg['train']['warmup_epochs']}-epoch "
             "warm-up + cosine decay, gradient clip 1.0, PSL augmentation. Diffusion: 1000-step cosine DDPM, "
             f"DDIM {cfg['diffusion']['sample_steps']} steps, classifier-free guidance {cfg['diffusion']['guidance']}, "
             f"denoiser predicts {'the clean sequence (x0)' if cfg['diffusion'].get('prediction') == 'x0' else 'the noise (eps)'} "
             "(see below).")
    L.append(f"- Hardware: CPU only (Intel i7-8550U, {cfg['runtime']['threads']} threads).\n")
    L.append("## Metrics\n")
    L.append("- **BT top-1 / top-5 (back-translation accuracy)** - " + ("the PSL evaluator. " if has2 else "the main score. ")
             + "A recognizer trained only on real "
             "BSL training clips (PSL experiment A, BiGRU) reads each generated sequence; the score is how often it "
             "recognises the intended sign. Higher is better.")
    if has2:
        L.append(f"- **Final BT top-1 / top-5** - the same test with a stronger recognizer, chosen on the validation "
                 f"signers only (ensemble of a BiGRU and a Transformer on hand-shape, hand-position and velocity features, "
                 f"trained with simulated hand-tracking dropout; 78.1% validation top-1 against "
                 f"{pct(rec_info['best_val_top1'])} for the PSL BiGRU), then retrained on the training + validation "
                 f"signers ({', '.join(cfg['final_recognizer']['train_splits'])}). It never saw the test signers. "
                 "Models are ranked by this score.")
    L.append("- **DTW-MJE** - mean joint error after dynamic time warping against the real test clip, in shoulder "
             "widths (x/y). All joints, and hands only. Lower is better.")
    L.append("- **FID** - Frechet distance between generated and real test clips in the recognizer's feature space. "
             "Lower is better.")
    L.append("- **Diversity** - mean distance between two generated sequences of the same sign. 0 means the model "
             "always produces the same sequence. Real test clips are the reference.\n")
    L.append("## Results (test set: 3 unseen signers)\n")
    c2 = " Final BT top-1 | Final BT top-5 |" if has2 else ""
    L.append(f"| Model | Params | Train time |{c2} BT top-1 | BT top-5 | DTW-MJE all | DTW-MJE hands | FID | Diversity |")
    L.append("|---|---|---|" + ("---|---|" if has2 else "") + "---|---|---|---|---|---|")
    for n, r in ranked:
        m = r["metrics"]
        mark = " **(best)**" if n == best else ""
        v2 = f" {pct(m['bt2_top1'])} | {pct(m['bt2_top5'])} |" if has2 else ""
        L.append(f"| {SPECS[n]['title']}{mark} | {r['params'] / 1e6:.2f} M | {r['train_seconds'] / 3600:.2f} h |{v2} "
                 f"{pct(m['bt_top1'])} | {pct(m['bt_top5'])} | {m['dtw_mje_all']:.3f} | {m['dtw_mje_hands']:.3f} | "
                 f"{m['fid']:.2f} | {m['diversity']:.3f} |")
    r2 = (f" {pct(s['final_recognizer_test_top1'])} | {pct(s['final_recognizer_test_top5'])} |"
          if has2 and "final_recognizer_test_top1" in s else (" | |" if has2 else ""))
    L.append(f"| *Real test clips (reference)* | | |{r2} {pct(s['recognizer_test_top1'])} | {pct(s['recognizer_test_top5'])} | "
             f"{s['dtw_mje_all']:.3f}* | {s['dtw_mje_hands']:.3f}* | {s['fid']:.2f}** | {s['diversity']:.3f} |")
    L.append("")
    L.append("\\* DTW-MJE between each test clip and a real training clip of the same sign by another signer. "
             "\\*\\* FID between real validation and real test clips (different signers). Chance level: 1.7% top-1, 8.3% top-5.\n")
    L.append(f"The recognizer's best validation top-1 was {pct(rec_info['best_val_top1'])} (epoch {rec_info['best_epoch']}).\n")
    if best:
        L.append(f"**Best model on BSL: {SPECS[best]['title']}**, ranked by "
                 f"{'final ' if has2 else ''}back-translation top-1 (ties broken by DTW-MJE).\n")
    psl = out.parent / "outputs_psl_recipe" / "results" / "gcdm.json"
    if cfg["diffusion"].get("prediction") == "x0" and psl.exists():
        pm = json.loads(psl.read_text(encoding="utf-8"))["metrics"]
        L.append("### GCDM with the unchanged PSL diffusion recipe (noise prediction)\n")
        L.append(f"Trained first exactly as in PSL: BT top-1 {pct(pm['bt_top1'])}, top-5 {pct(pm['bt_top5'])} "
                 f"(chance 1.7% / 8.3%), DTW-MJE {pm['dtw_mje_all']:.3f}, FID {pm['fid']:.2f}. The PSL denoiser is "
                 "128 wide but each frame has 271 values, so it cannot output the 271-value noise it is asked to "
                 "predict: the noise-prediction loss stayed at about 0.54 even at the last timestep, where a working "
                 "model scores close to 0; the sign label had no effect on its output; and 69% of generated "
                 "coordinates were more than 5 standard deviations out (the sampler clips at 6). The PSL run itself shows the same failure (the nearest real video "
                 "was the same sign for 0.1% of its samples, chance level for 1026 signs). The three diffusion models "
                 "above therefore predict the clean sequence instead (x0 prediction, as in MDM, Tevet et al., "
                 "ICLR 2023); everything else, including the denoiser, is unchanged. Files: "
                 "`training/outputs_psl_recipe/`.\n")
    L.append("## Models and source papers\n")
    for n, _ in rows:
        L.append(f"- **{SPECS[n]['title']}** - {SPECS[n]['paper']}.")
    L.append("")
    L.append("## Notes and limitations\n")
    L.append("- These are adaptations, not exact reproductions: BdSLW60 is word level, so each model is conditioned on "
             "a single sign. GCDM's gloss-sequence encoder reduces to a gloss embedding; GNN-LSTM and the SignLLM-style "
             "Transformer are deterministic (one output per sign).")
    L.append("- GNN-LSTM and the SignLLM-style Transformer produce exactly one sequence per sign (diversity 0), so "
             "all test clips of a sign get the same output and their back-translation score is in effect the share "
             "of the 60 signs whose single sequence is recognised. A clean, average sequence is easy to recognise, "
             "so a high score here shows the sign is right, not that the model captures how different people sign.")
    L.append("- MiniLM and CLIP are frozen text encoders. The test signs are the same 60 signs seen in training (only "
             "the signers are new), so text conditioning cannot show its main advantage, which is producing unseen words.")
    L.append("- Back-translation accuracy depends on the recognizer, which itself reads real test clips at the "
             "accuracy shown in the reference row. A generator that produces clean, typical signing can score above "
             "that row, so BT above it does not mean the generated signing is better than real signing.")
    L.append("- Numbers are from one training run per model (seed 0); small differences between models may not be "
             "significant.")
    L.append("- These BSL results are not comparable with numbers in the original papers, which use other datasets "
             "(PHOENIX14T, How2Sign, Prompt2Sign) and other metrics.\n")
    L.append("## Sample figures\n")
    L.append("![real](figures/real_test.png)\n")
    for n, _ in ranked:
        L.append(f"![{n}](figures/{n}.png)\n")
    write_atomic(out / "reports" / "comparison_report.md", "\n".join(L))
    return best


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfg = load_config()
    smoke = args.smoke
    out = cfg["paths"]["smoke_output" if smoke else "output"]
    if smoke:
        sm = cfg["smoke"]
        cfg["train"]["epochs"] = sm["epochs"]
        cfg["recognizer"]["epochs"] = sm["recognizer_epochs"]
        cfg["recognizer"]["warmup_epochs"] = 1
        cfg["train"]["warmup_epochs"] = 1
        cfg["train"]["val_every"] = 1
        cfg["diffusion"]["sample_steps"] = sm["sample_steps"]
    if args.only:
        cfg["models"]["run"] = [m for m in args.only.split(",") if m]
    for n in cfg["models"]["run"]:
        if n not in SPECS:
            raise SystemExit(f"unknown model {n}; choose from {list(SPECS)}")
    for d in ("checkpoints", "results", "generated", "logs", "reports/figures"):
        (out / d).mkdir(parents=True, exist_ok=True)
    log = Logger(out / "logs" / "run_all.log")
    if not acquire_lock(out / "run.lock"):
        log("=== another run_all is already running for this output folder - exiting (code 3)")
        sys.exit(3)
    global GUARD
    rt = cfg["runtime"]
    GUARD = MemoryGuard(log, rt.get("memory_pause_gb", 1.0), rt.get("memory_resume_gb", 1.5))
    keep_awake()
    torch.set_num_threads(rt["threads"])
    torch.manual_seed(rt["seed"])
    ram, commit = free_memory_gb()
    log(f"=== run_all {'(smoke)' if smoke else ''} models={cfg['models']['run']} torch threads={torch.get_num_threads()} "
        f"free RAM {ram:.1f} GB, free commit {commit:.1f} GB")
    GUARD.check(force=True)

    layout = Layout(cfg["features"])
    build_cache(cfg, layout, log)
    data = load_splits(cfg)
    if smoke:
        sm = cfg["smoke"]
        data = {"train": data["train"].subset(sm["train_samples"]),
                "validation": data["validation"].subset(sm["val_samples"]),
                "test": data["test"].subset(sm["test_samples"])}
    glosses, english = load_meanings(cfg)
    num_classes = len(glosses)
    log(f"  data: train {len(data['train'])}, validation {len(data['validation'])}, test {len(data['test'])}, "
        f"{num_classes} signs")
    text = text_embeddings(cfg, english, log)

    mean, std = compute_stats(data["train"].items, layout)
    enc = Encoder(layout, mean, std, cfg["data"]["seq_len"])
    aug = Augmenter(cfg["augment"], layout)

    log("--- recognizer (back-translation evaluator)")
    recognizer, rec_info = train_recognizer(out / "checkpoints" / "recognizer", data, enc, aug, cfg, log, num_classes)
    ref = real_reference(data, enc, recognizer, cfg, log)
    pick = cfg["evaluation"]["figure_glosses"]
    draw_figure(out / "reports" / "figures" / "real_test.png", "Real test clips (unseen signers)",
                ref["coords"], ref["mask"], data["test"].labels, glosses, layout, pick)

    def write_reference():
        write_atomic(out / "results" / "reference.json", json.dumps(
            {"reference": ref["summary"], "recognizer": {k: v for k, v in rec_info.items() if k != "history"},
             "recognizer_history": rec_info.get("history", [])}, indent=2))

    final_rec = None

    def refresh_final_recognizer():
        """Load the second evaluator as soon as train_final_recognizer.py has finished (checked per model)."""
        nonlocal final_rec
        if final_rec is not None:
            return
        final_rec = load_final_recognizer(cfg, out, layout, num_classes, log)
        if final_rec:
            rk2 = recognize_final(final_rec, ref["coords"], ref["mask"], data["test"].labels)
            ref["summary"]["final_recognizer_test_top1"] = float((rk2 == 0).mean())
            ref["summary"]["final_recognizer_test_top5"] = float((rk2 < 5).mean())
            log(f"  final recognizer on real test clips: top-1 {pct((rk2 == 0).mean())} top-5 {pct((rk2 < 5).mean())}")
            write_reference()

    write_reference()

    results = {}
    for p in (out / "results").glob("*.json"):
        if p.stem in SPECS:
            try:
                results[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                log(f"  WARNING: unreadable {p.name}; that model will be evaluated again")
    def add_final_bt(name):
        res_path, gen_path = out / "results" / f"{name}.json", out / "generated" / f"{name}.npz"
        if final_rec and "bt2_top1" not in results[name]["metrics"] and gen_path.exists():
            coords, mask = enc.decode_all(np.load(gen_path)["x"].astype(np.float32))
            results[name]["metrics"].update(final_bt(final_rec, coords, mask, data["test"].labels, glosses))
            write_atomic(res_path, json.dumps(results[name], indent=2))
            log(f"  [{name}] final-recognizer BT top-1 {pct(results[name]['metrics']['bt2_top1'])} "
                f"top-5 {pct(results[name]['metrics']['bt2_top5'])} (added)")

    for name in cfg["models"]["run"]:
        log(f"--- {name}: {SPECS[name]['title']}")
        res_path = out / "results" / f"{name}.json"
        gen_path = out / "generated" / f"{name}.npz"
        refresh_final_recognizer()
        if name in results and (out / "checkpoints" / name / "final.pt").exists():
            add_final_bt(name)
            log(f"  [{name}] already trained and evaluated - skipping")
            continue
        model = build_generator(name, cfg, layout, num_classes, text)
        diff = GaussianDiffusion(cfg["diffusion"]["timesteps"], cfg["diffusion"].get("prediction", "eps")) if SPECS[name]["kind"] == "diffusion" else None
        log(f"  params: {count_params(model):,}")
        ck = train_generator(name, out / "checkpoints" / name, model, diff, data, enc, aug, cfg, log)
        Xgen = None
        if gen_path.exists():
            try:
                Xgen = np.load(gen_path)["x"].astype(np.float32)
            except Exception as e:
                log(f"  WARNING: unreadable {gen_path.name} ({e}); generating again")
        if Xgen is None:
            t0 = time.time()
            Xgen = generate(name, model, diff, data["test"].labels, enc, cfg, cfg["evaluation"]["seed"], log=log)
            tmp = gen_path.with_name(gen_path.stem + ".tmp.npz")
            with open(tmp, "wb") as fh:
                np.savez(fh, x=Xgen.astype(np.float16), labels=data["test"].labels,
                         sample_id=np.array(data["test"].ids), seconds=time.time() - t0)
            tmp.replace(gen_path)
        refresh_final_recognizer()            # it may have finished while this generator was training
        m = evaluate(name, Xgen, data, enc, recognizer, ref, cfg, glosses, final_rec)
        coords, mask = enc.decode_all(Xgen)
        draw_figure(out / "reports" / "figures" / f"{name}.png", SPECS[name]["title"], coords, mask,
                    data["test"].labels, glosses, layout, pick)
        results[name] = {"model": name, "title": SPECS[name]["title"], "paper": SPECS[name]["paper"],
                         "params": count_params(model), "train_seconds": ck["elapsed"], "metrics": m,
                         "history": ck.get("history", [])}
        write_atomic(res_path, json.dumps(results[name], indent=2))
        log(f"  [{name}] BT top-1 {pct(m['bt_top1'])} top-5 {pct(m['bt_top5'])} DTW-MJE {m['dtw_mje_all']:.3f} "
            f"hands {m['dtw_mje_hands']:.3f} FID {m['fid']:.2f} diversity {m['diversity']:.3f}"
            + (f" | final-recognizer BT top-1 {pct(m['bt2_top1'])} top-5 {pct(m['bt2_top5'])}" if final_rec else ""))

    if final_rec is None and all(n in results for n in cfg["models"]["run"]):
        wait_for_final_recognizer(cfg, out, log)
        refresh_final_recognizer()
    for name in results:
        add_final_bt(name)
    best = write_report(out, cfg, results, ref, rec_info, data, smoke)
    complete = all(n in results for n in cfg["models"]["run"])
    if complete:
        write_atomic(out / "run_complete.json", json.dumps(
            {"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "best_model": best, "models": cfg["models"]["run"]}))
    log(f"=== done. Best model: {best}. Report: {out / 'reports' / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
