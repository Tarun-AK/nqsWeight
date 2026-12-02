"""KL of saved checkpoints on all 100k test samples (rows 0..100k), no step selection.
Usage: python eval100k.py LIST   where each line of LIST is   <run dir> <step> <out json>
For each line: rebuild the run's model from its config.json, load ckpt_step<step>.pkl, and write per-model
  kl = mean_x [log p_exact(x) - log q(x)],  kl_se = std / sqrt(n)   over the test rows.
Self-check: the KL on rows [n_val, n_val + n_eval) (the old report block) must reproduce the kl.jsonl row at that step."""
import json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path[:0] = [REPO, HERE]
import numpy as np, pandas as pd, jax, jax.numpy as jnp, netket as nk
jax.config.update("jax_enable_x64", True)

N, CHUNK = 100_000, 500

def group(c, L):
    pairs = c.reshape(c.shape[0], L * L, 2)
    idx = (pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)
    return np.array([-3, -1, 1, 3])[idx]

def reorder(x, L, d=2):
    return x.reshape(x.shape[0], d, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * d)

_cache = {}
def test_data(root, ds, L, ps):
    key = (root, ds, L, tuple(ps))
    if key not in _cache:
        xs, lps = [], []
        for p in ps:
            raw = pd.read_csv(f"{root}/testdata/{ds}/d=2/measurements_L={L}_p={p}.csv", delimiter=" ", header=None,
                              nrows=N).dropna(axis=1, how="all").to_numpy()
            lp = np.log(pd.read_csv(f"{root}/testdata/{ds}/d=2/ps_L={L}_p={p}.csv", header=None, nrows=N).to_numpy().ravel())
            assert len(raw) == N and len(lp) == N, f"{ds} L={L} p={p}: {len(raw)} samples, {len(lp)} probabilities"
            xs.append(group(reorder(raw, L), L)); lps.append(lp)
        _cache.clear(); _cache[key] = (np.array(xs), np.array(lps))
    return _cache[key]

_models = {}
def model_fn(c):
    key = (c["L"], c["layers"], c.get("dh", 24), c.get("conv", "sparse"))
    if key not in _models:
        conv = key[3]
        if conv == "sparse":
            from resnet_sparse import ResidualConv2D
        elif conv == "im2col":
            from resnet_im2col import ResidualConv2D
        else:
            from models.resnet import ResidualConv2D
        L = c["L"]
        m = ResidualConv2D(layers=c["layers"], features=key[2], kernel_size=(3, 5), hilbert=nk.hilbert.Spin(s=1.5, N=L * L),
                           L=L, W=L, channels=1, use_dropout=True, dropout_rate=0.0)
        _models[key] = jax.jit(lambda params, x: jax.vmap(lambda p, xx: 2.0 * m.apply(p, xx))(params, x))
    return _models[key]

for line in open(sys.argv[1]):
    if not line.strip():
        continue
    run, step, out = line.split(); step = int(step); t0 = time.time()
    if os.path.exists(out):
        print("exists", out, flush=True); continue
    c = json.load(open(f"{run}/config.json"))
    ps, m2d = c["ps_list"], np.asarray(c["model_to_dataset"])
    params = pickle.load(open(f"{run}/ckpt_step{step}.pkl", "rb"))
    x, lp = test_data(c.get("data_root", REPO), c["ds"], c["L"], ps)
    f = model_fn(c)
    lq = np.concatenate([np.asarray(f(params, jnp.asarray(x[m2d, i:i + CHUNK]))) for i in range(0, N, CHUNK)], axis=1)
    d = lp[m2d] - lq                                                    # [M, N]
    kl, se = d.mean(1), d.std(1) / np.sqrt(N)
    a, b = c.get("n_val", 20_000), c.get("n_val", 20_000) + c.get("n_eval", 20_000)
    row = next((json.loads(r) for r in open(f"{run}/kl.jsonl") if json.loads(r)["step"] == step), None)
    check = float(np.abs(d[:, a:b].mean(1) - np.array(row["kl"])).max()) if row else None
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(run=run, step=step, n=N, ps_list=ps, seeds=c["seeds"], kl=kl.round(6).tolist(), kl_se=se.round(6).tolist(),
                   check_vs_kljsonl=check), open(out, "w"))
    print(f"{run} step {step}: median KL {np.median(kl):.4f}  check {check}  {time.time() - t0:.0f}s", flush=True)
