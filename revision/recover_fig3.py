"""Recover the per-seed KL and parity behind Fig. 3 (toric-code vertex syndromes, 7x7, residual CNN with 4, 6, 8 layers).

Saved runs: logs/toricpbc/d=2/ResidualConv2D_nl=<n>_dh=24_dp=0.2_oct_L=7.pkl, n = 1, 2, 3 residual blocks (2n+2 conv
layers = 4, 6, 8). 100 models each, index = 5 * (index of p in 0.00..0.19 step 0.01) + seed, as in plotter.py
(load_state_variables). The model is built exactly as in plotter.py (instantiate_model, ResidualConv2D branch).
KL: mean over the 100k test samples of log p - 2 log psi, with exact log p (testdata/toricpbc/d=2/ps_L=7_*.csv).
Parity: mean of prod_i s_i over 100k samples drawn from the model (plotter.py remote_compute, "parity").
Writes $FIG3_OUT (default revision/data/fig3_recovered.json): {nl: {p: {"kl": [5], "parity": [5]}}}.
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp
import netket as nk

ROOT = os.environ.get("NQS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from models.resnet import ResidualConv2D

L, NC, NS = 7, 5, 100_000
PS = np.round(np.arange(0, 0.2, 0.01), 3)
OUT = os.environ.get("FIG3_OUT", "revision/data/fig3_recovered.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
hilbert = nk.hilbert.Spin(s=0.5, N=L * L)
sampler = nk.sampler.ARDirectSampler(hilbert=hilbert)
for nl in (1, 2, 3):
    if str(nl) in res: continue
    model = ResidualConv2D(layers=nl, features=24, kernel_size=(3, 5), hilbert=hilbert, L=L, W=L, channels=1,
                           use_dropout=True, dropout_rate=0.0)
    params = pickle.load(open(f"logs/toricpbc/d=2/ResidualConv2D_nl={nl}_dh=24_dp=0.2_oct_L={L}.pkl", "rb"))["params"]
    logpsi = jax.jit(jax.vmap(lambda p, x: model.apply({"params": p}, x), in_axes=(0, None)))
    state = nk.vqs.MCState(sampler, model=model, n_samples=NS, seed=0, sampler_seed=0)
    out = {}
    for i, p in enumerate(PS):
        x = pd.read_csv(f"testdata/toricpbc/d=2/measurements_L={L}_p={p:.3f}.csv", delimiter=" ", header=None)
        x = jnp.asarray(x.dropna(axis=1, how="all").to_numpy(), dtype=jnp.float64)
        logp = np.log(pd.read_csv(f"testdata/toricpbc/d=2/ps_L={L}_p={p:.3f}.csv", delimiter=" ", header=None).to_numpy())[:, 0]
        pc = jax.tree.map(lambda a: a[NC * i:NC * i + NC], params)
        lt = np.concatenate([np.asarray(logpsi(pc, x[k:k + 20000])) for k in range(0, len(x), 20000)], axis=1)
        kl = [float(v) for v in np.mean(logp[None, :] - 2 * lt, axis=1)]
        par = []
        for c in range(NC):
            state.variables = {"params": jax.tree.map(lambda a: a[NC * i + c], params)}
            state.reset()
            s = np.asarray(state.samples).reshape(-1, L * L)
            par.append(float(np.mean(np.prod(np.sign(s), axis=-1))))
        out[f"{p:.3f}"] = {"kl": kl, "parity": par}
        print(nl, f"{p:.3f}", "KL", np.round(kl, 3), "parity", np.round(par, 3), flush=True)
    res[str(nl)] = out
    json.dump(res, open(OUT, "w"))
print("saved", OUT)
