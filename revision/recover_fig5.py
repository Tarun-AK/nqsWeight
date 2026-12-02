"""Recover the per-seed KL behind Fig. 5 (1D repetition-code syndromes, 64 sites, RNN).

Candidate runs: logs/ghz/d=1/<ansatz>_param=<p>_copy=<c>_L=64.mpack for the modLSTM variants below (one file per seed,
NetKet variables in flax msgpack). The model is built as in plotter.py (instantiate_model, "modLSTM" branch):
models.lstm.FastLSTMNet(layers=3, features=dh) on spin-1/2 with a periodic 1D chain. For "modLSTM_oct" the width is
not in the name, so the width whose parameter shapes fit the file is used. KL = mean over the test samples of
log p - 2 log psi, with p the exact syndrome distribution (plotter.py prob()).
Writes $FIG5_OUT (default revision/data/fig5_recovered.json): {ansatz: {p: [KL per seed]}}.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp
import flax
import netket as nk

ROOT = os.environ.get("NQS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from models.lstm import FastLSTMNet as modLSTMNet

L = 64
VARIANTS = {"modLSTM_oct": None, "modLSTM_dh=5_oct": 5, "modLSTM_dh=10_oct": 10, "modLSTM_dh=15_oct": 15,
            "modLSTM_dh=20_oct": 20}
PS = np.round(np.arange(0, 1.0, 0.05), 3)
OUT = os.environ.get("FIG5_OUT", "revision/data/fig5_recovered.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def prob(sigmas, L, p):                              # copied from plotter.py
    size = L + (L % 2)
    minuses = jnp.array(jnp.argwhere(sigmas == -1, size=size, fill_value=jnp.nan))[:, 0]
    result = minuses[1::2] - minuses[::2]
    l = jnp.nansum(result)
    term1 = (p**l) * ((1 - p) ** (L - l))
    term2 = (p ** (L - l)) * ((1 - p) ** l)
    return jax.lax.cond(jnp.sum(sigmas == -1) % 2 == 0, lambda _: term1 + term2, lambda _: 0.0, operand=None)


g = nk.graph.Hypercube(length=L, n_dim=1, pbc=True)
hilbert = nk.hilbert.Spin(s=0.5, N=L)
for ansatz, dh in VARIANTS.items():
    if ansatz in res: continue
    files = sorted(glob.glob(f"logs/ghz/d=1/{ansatz}_param=*_copy=*_L={L}.mpack"))
    if not files: continue
    raw0 = open(files[0], "rb").read()
    model = None
    for w in ([dh] if dh else [5, 10, 15, 20, 25, 30, 40]):         # find the width the saved variables fit
        m = modLSTMNet(layers=3, features=w, hilbert=hilbert, graph=g)
        tmpl = m.init(jax.random.PRNGKey(0), jnp.ones((1, L)))
        try:
            v = flax.serialization.from_bytes(tmpl, raw0)
            if jax.tree_util.tree_all(jax.tree.map(lambda a, b: np.shape(a) == np.shape(b), tmpl, v)):
                model, template, width = m, tmpl, w; break
        except Exception:
            pass
    if model is None:
        print("no width fits", ansatz); continue
    logpsi = jax.jit(lambda v, x: model.apply(v, x))
    out = {}
    for p in PS:
        mf = f"testdata/ghz/d=1/measurements_L={L}_p={p:.3f}.csv"
        if not os.path.exists(mf): continue
        x = pd.read_csv(mf, delimiter=" ", header=None).dropna(axis=1, how="all").to_numpy()
        x = jnp.asarray(x, dtype=jnp.float64)
        logp = np.log(np.asarray(jax.jit(jax.vmap(lambda s: prob(s, L, p)))(x)) + 1e-20)
        kls = []
        for f in sorted(glob.glob(f"logs/ghz/d=1/{ansatz}_param={p:.3f}_copy=*_L={L}.mpack"),
                        key=lambda s: int(re.search(r"copy=(\d+)", s).group(1))):
            v = flax.serialization.from_bytes(template, open(f, "rb").read())
            lt = np.concatenate([np.asarray(logpsi(v, x[k:k + 20000])) for k in range(0, len(x), 20000)])
            kls.append(float(np.mean(logp - 2 * lt)))
        out[f"{p:.3f}"] = kls
        print(ansatz, f"width={width}", f"{p:.3f}", np.round(kls, 3), flush=True)
    res[ansatz] = out
    json.dump(res, open(OUT, "w"))
print("saved", OUT)
