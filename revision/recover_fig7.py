"""Recover the per-seed KL behind Fig. 7 (toric-code vertex syndromes, 7x7): left, Transformer and RNN; right, the
RNN initialized to the parity distribution (MPDO-structured RNN).

Candidate runs: logs/toricpbc/d=2/<ansatz>_param=<p>_copy=<c>_L=7.mpack, one file per seed, 20 p x 5 seeds.
Models as in plotter.py (instantiate_model): Transformer(num_layers=2, d_model=12, dff=16, heads=2), "Big" variant
(2, 24, 16, 4), autoregressive, probability |psi|^2; modLSTM = models.lstm.FastLSTMNet(layers=3, features=dh),
|psi|^2; MPDO = models.mpdoRnn.MPDO(extra_hidden=dh), log-probabilities directly. Widths are read off the saved
parameter shapes. KL = mean over the 100k test samples of log p - log p_theta, with exact p
(testdata/toricpbc/d=2/ps_L=7_*.csv).
Writes $FIG7_OUT (default revision/data/fig7_recovered.json): {ansatz: {p: [KL per seed]}}.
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
from models.transformer_2025 import Transformer   # the committed version the runs were trained with (the later edit changed the input encoding)

L = 7
N = L * L
VARIANTS = ["Transformer", "Transformer_oct", "Transformer_triple", "TransformerBig_oct",
            "modLSTM", "modLSTM_double", "modLSTM_triple", "modLSTM_oct",
            "MPDO_oct", "MPDO_nl=5_oct", "MPDOBig_oct", "MPDOOff_oct"]
PS = np.round(np.arange(0, 0.2, 0.01), 3)
OUT = os.environ.get("FIG7_OUT", "revision/data/fig7_recovered.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
g = nk.graph.Hypercube(length=N, n_dim=1, pbc=True)
hilbert = nk.hilbert.Spin(s=0.5, N=N)


def candidates(ansatz):
    if ansatz.startswith("Transformer"):
        big = "Big" in ansatz
        yield Transformer(hilbert=hilbert, num_layers=2, num_heads=4 if big else 2, d_model=24 if big else 12,
                          dff=16, autoreg=True), 2
    elif ansatz.startswith("MPDO"):
        for w in (0, 5, 10, 15, 20, 30, 40):
            yield MPDO(hilbert=hilbert, extra_hidden=w), 1
    else:
        for w in (5, 10, 15, 20, 25, 30, 40):
            yield modLSTMNet(layers=3, features=w, hilbert=hilbert, graph=g), 2


def build(ansatz, raw):
    for m, pw in candidates(ansatz):
        tmpl = m.init(jax.random.PRNGKey(0), jnp.ones((1, N)))
        try:
            v = flax.serialization.from_bytes(tmpl, raw)
            if jax.tree_util.tree_all(jax.tree.map(lambda a, b: np.shape(a) == np.shape(b), tmpl, v)):
                return m, tmpl, pw
        except Exception:
            pass
    return None


for ansatz in VARIANTS:
    if ansatz in res: continue
    files = sorted(glob.glob(f"logs/toricpbc/d=2/{ansatz}_param=*_copy=*_L={L}.mpack"))
    if not files: continue
    b = build(ansatz, open(files[0], "rb").read())
    if b is None:
        print("no model fits", ansatz, flush=True); continue
    model, template, pw = b
    logq = jax.jit(lambda v, x: model.apply(v, x))
    out = {}
    for p in PS:
        x = pd.read_csv(f"testdata/toricpbc/d=2/measurements_L={L}_p={p:.3f}.csv", delimiter=" ", header=None)
        x = jnp.asarray(x.dropna(axis=1, how="all").to_numpy(), dtype=jnp.float64)
        logp = np.log(pd.read_csv(f"testdata/toricpbc/d=2/ps_L={L}_p={p:.3f}.csv", delimiter=" ", header=None).to_numpy())[:, 0]
        kls = []
        for f in sorted(glob.glob(f"logs/toricpbc/d=2/{ansatz}_param={p:.3f}_copy=*_L={L}.mpack"),
                        key=lambda s: int(re.search(r"copy=(\d+)", s).group(1))):
            v = flax.serialization.from_bytes(template, open(f, "rb").read())
            lt = np.concatenate([np.asarray(logq(v, x[k:k + 10000])) for k in range(0, len(x), 10000)])
            kls.append(float(np.mean(logp - pw * lt)))
        out[f"{p:.3f}"] = kls
        print(ansatz, f"{p:.3f}", np.round(kls, 3), flush=True)
    res[ansatz] = out
    json.dump(res, open(OUT, "w"))
print("saved", OUT)
