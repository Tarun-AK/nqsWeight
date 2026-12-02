"""Recover the per-seed KL behind Fig. 6 (dephased transverse-field Ising ground state, 32 sites).

Candidate runs: logs/isingx/d=1/<ansatz>_param=<h>_copy=<c>_L=32.mpack (one file per seed, seeds 5-9), for the RNN
variants (left panel, different training lengths) and the MPDO-structured RNN initialized to parity (right panel).
Models are built as in plotter.py: models.lstm.FastLSTMNet(layers=3, features=dh), probability = |psi|^2; and
models.mpdoRnn.MPDO(extra_hidden=dh), which outputs log-probabilities directly. The width is the one whose parameter
shapes fit the file. KL = mean over the 100k test samples of log p - log p_theta, with exact p
(testdata/isingx/d=1/ps_L=32_h=*.csv).
Writes $FIG6_OUT (default revision/data/fig6_recovered.json): {ansatz: {h: [KL per seed]}}.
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
from models.mpdoRnn import MPDO

L = 32
VARIANTS = ["modLSTM", "modLSTM_double", "modLSTM_triple", "modLSTM_oct",
            "MPDO", "MPDO_double", "MPDO_triple", "MPDO_oct", "MPDOoff"]
HS = np.round(np.arange(0.05, 2.0, 0.05), 3)
OUT = os.environ.get("FIG6_OUT", "revision/data/fig6_recovered.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
g = nk.graph.Hypercube(length=L, n_dim=1, pbc=True)
hilbert = nk.hilbert.Spin(s=0.5, N=L)


def build(ansatz, raw):
    """the model whose parameter shapes fit the saved variables, and its exponent (|psi|^2 -> 2, MPDO -> 1)"""
    for w in (5, 10, 15, 20, 25, 30, 40, 0):
        m = MPDO(hilbert=hilbert, extra_hidden=w) if ansatz.startswith("MPDO") else \
            (modLSTMNet(layers=3, features=w, hilbert=hilbert, graph=g) if w else None)
        if m is None: continue
        tmpl = m.init(jax.random.PRNGKey(0), jnp.ones((1, L)))
        try:
            v = flax.serialization.from_bytes(tmpl, raw)
            if jax.tree_util.tree_all(jax.tree.map(lambda a, b: np.shape(a) == np.shape(b), tmpl, v)):
                return m, tmpl, w, (1 if ansatz.startswith("MPDO") else 2)
        except Exception:
            pass
    return None


for ansatz in VARIANTS:
    if ansatz in res: continue
    files = sorted(glob.glob(f"logs/isingx/d=1/{ansatz}_param=*_copy=*_L={L}.mpack"))
    if not files: continue
    b = build(ansatz, open(files[0], "rb").read())
    if b is None:
        print("no width fits", ansatz, flush=True); continue
    model, template, width, pw = b
    logq = jax.jit(lambda v, x: model.apply(v, x))
    out = {}
    for h in HS:
        mf = f"testdata/isingx/d=1/measurements_L={L}_h={h:.3f}.csv"
        if not os.path.exists(mf): continue
        x = jnp.asarray(pd.read_csv(mf, delimiter="\t", header=None).dropna(axis=1, how="all").to_numpy(), dtype=jnp.float64)
        logp = np.log(pd.read_csv(f"testdata/isingx/d=1/ps_L={L}_h={h:.3f}.csv", delimiter="\t", header=None).to_numpy())[:, 0]
        kls = []
        for f in sorted(glob.glob(f"logs/isingx/d=1/{ansatz}_param={h:.3f}_copy=*_L={L}.mpack"),
                        key=lambda s: int(re.search(r"copy=(\d+)", s).group(1))):
            v = flax.serialization.from_bytes(template, open(f, "rb").read())
            lt = np.concatenate([np.asarray(logq(v, x[k:k + 20000])) for k in range(0, len(x), 20000)])
            kls.append(float(np.mean(logp - pw * lt)))
        out[f"{h:.3f}"] = kls
        print(ansatz, f"width={width}", f"{h:.3f}", np.round(kls, 4), flush=True)
    res[ansatz] = out
    json.dump(res, open(OUT, "w"))
print("saved", OUT)
