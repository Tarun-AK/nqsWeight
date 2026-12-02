"""Exact fixed-sector (PQV3) probabilities of a split's samples, written as
<root>/<split>/toricopenpqv3/d=2/ps_L=<L>_p=<p>.csv (one probability per line, the format of the existing ps_ files):
training sets for train.py --distill-steps, test sets for new p values. Computed with tn_fixed, the same tensor network
as dataGeneration/obcLoopContractibleV3.py. Before writing, stored test-set probabilities at --check-p are recomputed as
a check. Refuses to overwrite an existing file."""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from tn_fixed import make_log_p_fixed

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/nqsWeight"))
ap.add_argument("--L", type=int, required=True)
ap.add_argument("--ps", required=True, help="comma list of p strings as in the filenames")
ap.add_argument("--split", default="traindata", choices=["traindata", "testdata"])
ap.add_argument("--check-p", default="0.010", help="p whose stored test probabilities are recomputed as a check")
a = ap.parse_args(); L = a.L
f = jax.jit(jax.vmap(make_log_p_fixed(L), in_axes=(0, None)))
group = lambda c: np.array([-3, -1, 1, 3])[(c.reshape(c.shape[0], L * L, 2)[..., 0] == -1).astype(int) * 2
                                          + (c.reshape(c.shape[0], L * L, 2)[..., 1] == -1).astype(int)]
reorder = lambda x: x.reshape(x.shape[0], 2, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * 2)
load = lambda split, p: group(reorder(pd.read_csv(f"{a.root}/{split}/toricopenpqv3/d=2/measurements_L={L}_p={p}.csv",
                              delimiter=" ", header=None).dropna(axis=1, how="all").to_numpy()))
def logp(x, p):
    return np.concatenate([np.asarray(f(jnp.asarray(x[i:i + 10000]), float(p))) for i in range(0, len(x), 10000)])

c = a.check_p
ref = np.log(pd.read_csv(f"{a.root}/testdata/toricopenpqv3/d=2/ps_L={L}_p={c}.csv", header=None).to_numpy().ravel()[:5000])
err = np.abs(logp(load("testdata", c)[:5000], c) - ref).max()
assert err < 1e-10, f"check against stored test probabilities failed at p={c}: {err:.2e}"
for p in a.ps.split(","):
    out = f"{a.root}/{a.split}/toricopenpqv3/d=2/ps_L={L}_p={p}.csv"
    if os.path.exists(out):
        print(f"exists, skipped: {out}"); continue
    lp = logp(load(a.split, p), p)
    assert np.isfinite(lp).all()
    np.savetxt(out, np.exp(lp), fmt="%.17g")
    print(f"p={p}: check at p={c}: max |dlog p| = {err:.1e}; wrote {len(lp)} probabilities to {out}")
