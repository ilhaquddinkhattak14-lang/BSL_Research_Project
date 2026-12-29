"""Share of frames with hands marked present after the 5-frame smoothing control (addition to run_averaging_flags.py; no recognizer is used)."""
import ast, json
from pathlib import Path
import numpy as np
from slp.common import Encoder, Layout, compute_stats, load_config, load_splits, write_atomic
cfg = load_config(); out = Path(cfg["paths"]["output"]); L = Layout(cfg["features"])
D = load_splits(cfg); enc = Encoder(L, *compute_stats(D["train"].items, L), cfg["data"]["seq_len"])
src = Path("run_averaging_control.py").read_text(encoding="utf8")  # the smoothing function of the control itself
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "smooth"); exec(ast.get_source_segment(src, fn))
res = {}
for k in ("gcdm", "gcdm_minilm", "gcdm_clip"):
    r = []
    for s in (0, 1, 2):
        X = np.load((out if s == 0 else out.parent / "outputs_seeds" / f"seed{s}") / "generated" / f"{k}.npz")["x"].astype(np.float32)
        q = {}
        for v, Z in (("samples", X), ("smoothed", smooth(X))):
            m = enc.decode_all(Z)[1]; q[v] = {"dominant": float(m[..., 3].mean()), "other": float(m[..., 2].mean())}
        r.append(q)
    res[k] = {"seeds": r} | {v: {h: float(np.mean([q[v][h] for q in r])) for h in ("dominant", "other")} for v in ("samples", "smoothed")}
write_atomic(out / "baselines" / "smoothed_hands.json", json.dumps(res, indent=2))
print({k: {v: res[k][v] for v in ("samples", "smoothed")} for k in res})
