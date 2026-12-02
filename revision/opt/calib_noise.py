"""Scale of SGD's own gradient noise, to calibrate the injected noise of Campaign 4.

For fixed parameters, draws K independent minibatches (with their dropout keys, exactly as a
training step would) and computes, per model and per coordinate, the mean gradient and its
standard deviation across minibatches.  Reports, averaged over models:
  sigma_mb  = RMS over coordinates of the per-coordinate minibatch std   (intrinsic SGD noise)
  grad_rms  = RMS over coordinates of the mean gradient                  (signal)
at initialisation and after --warm plain-SGD steps.  Injected noise std is then chosen as a
multiple of sigma_mb, in the same units as train.py's --noise (added to each gradient coordinate).
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path[:0] = [REPO, HERE]
import numpy as np, pandas as pd, jax, jax.numpy as jnp, netket as nk, optax
from multiTrainer import MultiTrainer
from resnet_sparse import ResidualConv2D

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=6); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--ps", default="0.030,0.060,0.090,0.110,0.150"); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--warm", type=int, default=5000)
ap.add_argument("--K", type=int, default=32); ap.add_argument("--dropout", type=float, default=0.2)
a = ap.parse_args(); L = a.L

def group(c, L):
    pairs = c.reshape(c.shape[0], L * L, 2)
    return np.array([-3, -1, 1, 3])[(pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)]
def reorder(x, L, d=2):
    return x.reshape(x.shape[0], d, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * d)
data = jnp.array([group(reorder(pd.read_csv(f"{REPO}/traindata/toricopenpquv3/d=2/measurements_L={L}_p={p}.csv",
        delimiter=" ", header=None).dropna(axis=1, how="all").to_numpy(), L), L) for p in a.ps.split(",")])
hil = nk.hilbert.Spin(s=1.5, N=L * L)
model = ResidualConv2D(layers=a.layers, features=24, kernel_size=(3, 5), hilbert=hil, L=L, W=L,
                       channels=1, use_dropout=True, dropout_rate=a.dropout)
tr = MultiTrainer(datasets=data, models_per_dataset=a.seeds, model=model, batch_size=128,
                  sample_input=jnp.ones((1, hil.size)), optimizer=optax.sgd(a.lr),
                  out=None, save_freq=10**12, base_key=0)

@jax.jit
def one_grad(params, key):
    sk, dk = jax.random.split(key)
    _, g = tr.loss_and_grad(params, tr.sample_batch(sk), jax.random.split(dk, tr.num_models))
    return jnp.concatenate([x.reshape(x.shape[0], -1) for x in jax.tree_util.tree_leaves(g)], axis=1)

def stats(params, key):
    G = jnp.stack([one_grad(params, k) for k in jax.random.split(key, a.K)])     # [K, M, P]
    sig = jnp.sqrt(jnp.mean(G.var(0, ddof=1), axis=1))                           # per model
    sgn = jnp.sqrt(jnp.mean(G.mean(0) ** 2, axis=1))
    return float(sig.mean()), float(sgn.mean())

out = {"L": L, "layers": a.layers, "lr": a.lr, "K": a.K}
out["sigma_mb_init"], out["grad_rms_init"] = stats(tr.params, jax.random.PRNGKey(1))
rng = jax.random.PRNGKey(0)
for _ in range(a.warm):
    rng, sub = jax.random.split(rng); tr.run_step(sub)
out["sigma_mb_warm"], out["grad_rms_warm"] = stats(tr.params, jax.random.PRNGKey(2))
print("CALIB " + json.dumps({k: (f"{v:.4e}" if isinstance(v, float) else v) for k, v in out.items()}), flush=True)
