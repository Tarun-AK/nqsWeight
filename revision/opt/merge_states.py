"""Stack the resume states of several single-p runs (same step, same architecture) into one multi-p state.pkl,
so one job continues them all: python merge_states.py OUT DIR1 DIR2 ... (p order = argument order)."""
import os, pickle, sys
import numpy as np
import jax

out, dirs = sys.argv[1], sys.argv[2:]
ss = [pickle.load(open(f"{d}/state.pkl", "rb")) for d in dirs]
assert len({s["step"] for s in ss}) == 1, [s["step"] for s in ss]
cat = lambda *xs: np.concatenate([np.asarray(x) for x in xs], axis=0)
m = dict(params=jax.tree.map(cat, *[s["params"] for s in ss]),
         opt_state=jax.tree.map(cat, *[s["opt_state"] for s in ss]),
         rng=ss[0]["rng"], step=ss[0]["step"],
         loss_hist=[cat(*h) for h in zip(*[s["loss_hist"] for s in ss])],
         best={k: (jax.tree.map(cat, *[s["best"][k] for s in ss]) if k == "params" else cat(*[s["best"][k] for s in ss]))
               for k in ss[0]["best"]})
os.makedirs(out, exist_ok=True)
pickle.dump(m, open(f"{out}/state.pkl", "wb"))
print("merged", len(dirs), "runs at step", m["step"], "->", out, " models:", len(m["best"]["val"]))
