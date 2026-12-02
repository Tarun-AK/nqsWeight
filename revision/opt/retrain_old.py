"""Fast retraining of the original appendix runs (Figs. 5-7) with more seeds, as one batched JAX computation.

It does the same computation per model and step as the original trainer (toricTrainer.py: NetKet's QSR driver,
regularizedQSR.py, with no control variate): draw 128 training samples uniformly with replacement, take the gradient
of -2 * mean log psi over the batch (QSR: 2 * conj(0 - mean grad log psi)), and apply AdaBelief(5e-5). Here every
(p, seed) model is trained at once: parameters and optimizer states are stacked on a leading model axis and
vmapped, and lax.scan runs CHUNK steps per GPU call.

    python retrain_old.py verify <target>            # compare with the original QSR driver, same init and batches
    python retrain_old.py train <target> <seeds> <out_dir> [--ckpt 50000,150000,400000] [--base-key 100]

Targets (as in the original runs; widths read off the saved weights):
    ghz_lstm      1D repetition-code syndromes, 64 sites, RNN (FastLSTMNet, 3 layers, width 10), 400k steps   [Fig. 5]
    ising_lstm    dephased TFIM, 32 sites, RNN (width 10), checkpoints 50k, 150k, 400k                       [Fig. 6 left]
    ising_mpdo    dephased TFIM, 32 sites, RNN initialized to parity (MPDO, extra width 10, p=0.5), 400k     [Fig. 6 right]
    toric_lstm    toric-code syndromes, 7x7, RNN (width 10), 400k                                            [Fig. 7 left]
    toric_tf      toric-code syndromes, 7x7, Transformer (2 layers, d_model 24, dff 16, 4 heads), 400k       [Fig. 7 left]
    toric_mpdo    toric-code syndromes, 7x7, RNN initialized to parity (MPDO), 400k                          [Fig. 7 right]
"""
import json, os, pickle, sys, time
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp
import optax
import netket as nk

ROOT = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path.insert(0, ROOT)
from models.lstm import FastLSTMNet
from models.mpdoRnn import MPDO
from models.transformer_2025 import Transformer

BATCH, LR, CHUNK = 128, 5e-5, 1000
TARGETS = {
    "ghz_lstm":   dict(data="ghz", d=1, L=64, ps=np.round(np.arange(0, 1.0, 0.05), 3), model="lstm", steps=400_000),
    "ising_lstm": dict(data="isingx", d=1, L=32, ps=np.round(np.arange(0.05, 2.0, 0.05), 3), model="lstm", steps=400_000),
    "ising_mpdo": dict(data="isingx", d=1, L=32, ps=np.round(np.arange(0.05, 2.0, 0.05), 3), model="mpdo", steps=400_000),
    "toric_lstm": dict(data="toricpbc", d=2, L=7, ps=np.round(np.arange(0, 0.2, 0.01), 3), model="lstm", steps=400_000),
    "toric_tf":   dict(data="toricpbc", d=2, L=7, ps=np.round(np.arange(0, 0.2, 0.01), 3), model="tf", steps=400_000),
    "toric_mpdo": dict(data="toricpbc", d=2, L=7, ps=np.round(np.arange(0, 0.2, 0.01), 3), model="mpdo", steps=400_000),
}


def setup(name):
    t = TARGETS[name]
    g = nk.graph.Hypercube(length=t["L"], n_dim=t["d"], pbc=True)
    hi = nk.hilbert.Spin(s=0.5, N=g.n_nodes)
    if t["model"] == "lstm":
        model = FastLSTMNet(layers=3, features=10, hilbert=hi, graph=g)
    elif t["model"] == "mpdo":
        model = MPDO(hilbert=hi, p=0.5, extra_hidden=10)
    else:
        model = Transformer(hilbert=hi, num_layers=2, num_heads=4, d_model=24, dff=16, autoreg=True)
    return t, hi, model


def load_data(t, p, split="traindata"):
    letter, delim = ("h", "\t") if "ising" in t["data"] else ("p", " ")
    x = pd.read_csv(f"{ROOT}/{split}/{t['data']}/d={t['d']}/measurements_L={t['L']}_{letter}={p:.3f}.csv",
                    delimiter=delim, header=None)
    return x.dropna(axis=1, how="all").to_numpy().astype(np.float64)


def make_step(model, opt):
    def loss(params, x):
        return -2.0 * jnp.mean(model.apply({"params": params}, x))

    def one(params, ost, x):                        # one model, one step: the QSR update
        g = jax.grad(loss)(params, x)
        upd, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, upd), ost

    return jax.vmap(one)


def verify(name, n_steps=300):
    """Train one model with the original QSR driver and with make_step, from the same initial weights and with the
    same batch indices; report the largest parameter difference."""
    sys.path.insert(0, ROOT)
    from regularizedQSR import QSR
    t, hi, model = setup(name)
    x = load_data(t, t["ps"][len(t["ps"]) // 2])
    sampler = nk.sampler.ARDirectSampler(hilbert=hi)
    vs = nk.vqs.MCState(sampler, model=model, n_samples=256, seed=0, sampler_seed=0)
    init = jax.tree.map(jnp.array, vs.parameters)
    drv = QSR(training_data=(x, len(x) * [x.shape[1] * "I"]), training_batch_size=BATCH,
              optimizer=optax.adabelief(LR), variational_state=vs, seed=1)
    drv._rng = np.random.default_rng(123)           # the driver draws its batches from this generator
    replay = np.random.default_rng(123)              # an identical generator replays the same batches below
    idx_log = [np.sort(replay.choice(drv.dataset.size, size=(BATCH,), replace=True)) for _ in range(n_steps)]
    drv.run(n_iter=n_steps, out=None, show_progress=False)
    old = vs.parameters
    opt = optax.adabelief(LR)
    step = make_step(model, opt)
    params = jax.tree.map(lambda a: a[None], init)
    ost = jax.vmap(opt.init)(params)
    xj = jnp.asarray(x)
    for ii in idx_log:
        params, ost = step(params, ost, xj[ii][None])
    diff = max(float(jnp.max(jnp.abs(a[0] - b))) for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(old)))
    scale = max(float(jnp.max(jnp.abs(b))) for b in jax.tree.leaves(old))
    moved = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(init)))
    print(json.dumps(dict(target=name, steps=n_steps, max_param_diff=diff, max_param=scale, max_change_from_init=moved)))


def train(name, seeds, out, ckpts, base_key, part=None):
    t, hi, model = setup(name)
    if part is not None:                                # train only every n-th p, starting at k (split over GPUs)
        k, n = part
        t = dict(t, ps=t["ps"][k::n])
        name = f"{name}_part{k}of{n}"
    os.makedirs(out, exist_ok=True)
    data = np.stack([load_data(t, p) for p in t["ps"]])                 # [P, N, sites]
    P, N = data.shape[:2]
    M = P * seeds
    m2p = np.repeat(np.arange(P), seeds)                                  # model m trains on p index m2p[m]
    keys = jax.random.split(jax.random.PRNGKey(base_key), M)
    params = jax.vmap(lambda k: model.init(k, jnp.asarray(data[0, :1]))["params"])(keys)
    opt = optax.adabelief(LR)
    ost = jax.vmap(opt.init)(params)
    step = make_step(model, opt)
    data = jnp.asarray(data); m2p = jnp.asarray(m2p)

    @jax.jit
    def run_chunk(params, ost, key):
        def body(carry, k):
            params, ost = carry
            idx = jax.random.randint(k, (M, BATCH), 0, N)                 # uniform with replacement, per model
            x = data[m2p[:, None], idx]                                   # [M, BATCH, sites]
            return step(params, ost, x), None
        (params, ost), _ = jax.lax.scan(body, (params, ost), jax.random.split(key, CHUNK))
        return params, ost

    key = jax.random.PRNGKey(base_key + 1)
    done, t0 = 0, time.time()
    for target_step in sorted(ckpts):
        while done < target_step:
            key, sub = jax.random.split(key)
            params, ost = run_chunk(params, ost, sub)
            done += CHUNK
            if done % 10_000 == 0:
                print(f"{name} step {done}  {time.time() - t0:.0f}s", flush=True)
        with open(f"{out}/{name}_step{done}.pkl", "wb") as f:
            pickle.dump(dict(params=jax.device_get(params), ps=t["ps"].tolist(), seeds=seeds, step=done), f)
        print("saved", f"{out}/{name}_step{done}.pkl", flush=True)


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    if mode == "verify":
        verify(name)
    else:
        seeds, out = int(sys.argv[3]), sys.argv[4]
        args = sys.argv[5:]
        ck = [int(s) for s in args[args.index("--ckpt") + 1].split(",")] if "--ckpt" in args else [TARGETS[name]["steps"]]
        bk = int(args[args.index("--base-key") + 1]) if "--base-key" in args else 100
        pt = tuple(int(v) for v in args[args.index("--part") + 1].split("/")) if "--part" in args else None
        train(name, seeds, out, ck, bk + (pt[0] * 1000 if pt else 0), pt)
