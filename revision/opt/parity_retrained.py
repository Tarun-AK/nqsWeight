"""Parity <prod_i s_i> of samples drawn from the retrained 64-site RNNs (Fig. 5), per seed, next to their test KL.
    python parity_retrained.py <ckpt.pkl> <kl.json> <p> [<p> ...]
The true repetition-code syndrome distribution has parity +1 on every configuration; a model that has not learned the
global parity gives ~0."""
import json, os, pickle, sys
import numpy as np
import jax, jax.numpy as jnp
import netket as nk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrain_old import setup
t, hi, model = setup("ghz_lstm")
ck = pickle.load(open(sys.argv[1], "rb")); kl = json.load(open(sys.argv[2]))["ghz_lstm_step400000"]; S = ck["seeds"]
sampler = nk.sampler.ARDirectSampler(hilbert=hi)
vs = nk.vqs.MCState(sampler, model=model, n_samples=10_000, seed=0, sampler_seed=0)
for p in [float(a) for a in sys.argv[3:]]:
    i = [round(q, 3) for q in ck["ps"]].index(round(p, 3)); row = []
    for s in range(S):
        vs.variables = {"params": jax.tree.map(lambda a: jnp.asarray(a[S * i + s]), ck["params"])}
        vs.reset()
        x = np.asarray(vs.samples).reshape(-1, hi.size)
        row.append((round(kl[f"{p:.3f}"][s], 3), round(float(np.mean(np.prod(x, axis=1))), 3)))
    row.sort()
    print(f"p={p:.2f}  (KL, parity) per seed, sorted by KL:", row, flush=True)
