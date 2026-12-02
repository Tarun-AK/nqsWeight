"""Evaluate the retrained appendix models (retrain_old.py checkpoints) on the test sets with exact probabilities.

    python eval_retrained.py <ckpt_dir> <out.json>

For every checkpoint <target>_step<k>.pkl in ckpt_dir: KL of each (p, seed) model = mean over the test samples of
log p - pw * log psi, with pw = 2 for |psi|^2 models and 1 for MPDO (which outputs log-probabilities). Exact log p:
the repetition-code formula for ghz (as in plotter.py prob()), ps_*.csv for isingx and toricpbc.
Writes {"<target>_step<k>": {p: [KL per seed]}}.
"""
import glob, json, os, pickle, re, sys
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp

ROOT = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrain_old import TARGETS, setup


def prob(sigmas, L, p):                              # copied from plotter.py
    size = L + (L % 2)
    minuses = jnp.array(jnp.argwhere(sigmas == -1, size=size, fill_value=jnp.nan))[:, 0]
    l = jnp.nansum(minuses[1::2] - minuses[::2])
    term1 = (p**l) * ((1 - p) ** (L - l)); term2 = (p ** (L - l)) * ((1 - p) ** l)
    return jax.lax.cond(jnp.sum(sigmas == -1) % 2 == 0, lambda _: term1 + term2, lambda _: 0.0, operand=None)


def test_set(t, p):
    letter, delim = ("h", "\t") if "ising" in t["data"] else ("p", " ")
    base = f"{ROOT}/testdata/{t['data']}/d={t['d']}"
    x = pd.read_csv(f"{base}/measurements_L={t['L']}_{letter}={p:.3f}.csv", delimiter=delim, header=None)
    x = jnp.asarray(x.dropna(axis=1, how="all").to_numpy(), dtype=jnp.float64)
    if t["data"] == "ghz":
        logp = np.log(np.asarray(jax.jit(jax.vmap(lambda s: prob(s, t["L"], p)))(x)) + 1e-20)
    else:
        logp = np.log(pd.read_csv(f"{base}/ps_L={t['L']}_{letter}={p:.3f}.csv", delimiter=delim, header=None).to_numpy())[:, 0]
    return x, logp


ckdir, out = sys.argv[1], sys.argv[2]
res = json.load(open(out)) if os.path.exists(out) else {}
for f in sorted(glob.glob(f"{ckdir}/*_step*.pkl")):
    name, step = re.match(r"(.+)_step(\d+)\.pkl", os.path.basename(f)).groups()
    tag = f"{name}_step{step}"
    if tag in res: continue
    t, hi, model = setup(re.sub(r"_part\d+of\d+$", "", name))          # parts of a split run share the target
    pw = 1 if t["model"] == "mpdo" else 2
    ck = pickle.load(open(f, "rb")); S = ck["seeds"]
    logq = jax.jit(jax.vmap(lambda pr, x: model.apply({"params": pr}, x), in_axes=(0, None)))
    out_t = {}
    for i, p in enumerate(ck["ps"]):
        x, logp = test_set(t, p)
        pr = jax.tree.map(lambda a: jnp.asarray(a[S * i:S * i + S]), ck["params"])
        lt = np.concatenate([np.asarray(logq(pr, x[k:k + 10000])) for k in range(0, len(x), 10000)], axis=1)
        out_t[f"{p:.3f}"] = [float(v) for v in np.mean(logp[None, :] - pw * lt, axis=1)]
        print(tag, f"{p:.3f}", "median", round(float(np.median(out_t[f"{p:.3f}"])), 3), flush=True)
    res[tag] = out_t
    json.dump(res, open(out, "w"))
print("saved", out)
