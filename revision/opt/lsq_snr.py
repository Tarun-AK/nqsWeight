"""Local-SQ diagnostic (review point 4): along training trajectories, how well could the training gradient tell
the fixed logical sector from the mixed one?

Appendix G compares training on two locally indistinguishable targets, rho = fixed sector and rho_ref = mixed
sector, on the trajectory that targets rho_ref, through
  h(theta) = tr(rho log q) - tr(rho_ref log q) = 1/2 E_{x ~ fixed}[log q(x) - log q(Lx)]
(L = the logical flip, tn_fixed.logical_flip; the mixed sector is exactly (fixed + flipped fixed) / 2), and bounds
E|d h / d theta_i| for every parameter i (Eq. local_SQ_grad_bound). For every saved checkpoint of a run and every
model (p, seed) this script measures
  h            on n paired fixed-sector test samples (rows the KL evaluation never uses)
  g = grad h   the difference between the two training drifts, with dropout on as in training (x and Lx share
               the dropout masks of a chunk)
  v_i          per-step gradient-noise variance of parameter i: minibatch noise at the run's batch size, measured
               on mixed-sector samples with dropout, plus the injected sigma^2 for --optimizer sgd_noise
  r_i = g_i / sqrt(v_i)   per-parameter signal-to-noise of one training step
and reports the root mean square of r over the parameters that receive gradient (masked conv taps do not),
  r_rms^2 = (1/P) sum_i g_i^2 / v_i,
estimated without bias from G = 8 disjoint groups of samples as (1/P) sum_i sum_{a != b} ghat_a,i ghat_b,i / v_i
/ (G (G-1)), with a jackknife standard error over the groups (which keeps the correlations between parameters). r is unchanged by a diagonal preconditioner (AdaBelief), which rescales drift and noise alike.
Over T steps a per-step signal-to-noise r accumulates to r sqrt(T): the two trajectories separate in parameter i
only if r_i sqrt(T) >~ 1.

Positive control: h_exact, the same h for the exact fixed-sector distribution, i.e. the sector signal there is to
learn. The run can be mixed-sector (the reference trajectory of the proof) or fixed-sector (its partner).

Output: <out>/lsq_snr.json, per checkpoint step, per-model arrays (models restricted to --ps).
"""
import argparse, json, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path[:0] = [REPO, HERE]
import numpy as np, pandas as pd, jax, jax.numpy as jnp, netket as nk
from jax.flatten_util import ravel_pytree
from tn_fixed import make_log_p_fixed, logical_flip

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="training run directory (config.json, ckpt_step*.pkl)")
ap.add_argument("--out", default="", help="directory for lsq_snr.json (default: the run directory)")
ap.add_argument("--data-root", default=REPO)
ap.add_argument("--ps", default="", help="comma list of p (as in the run's ps_list) to analyse; default all")
ap.add_argument("--n", type=int, default=60_000, help="paired fixed-sector samples per p")
ap.add_argument("--row0", type=int, default=40_000, help="first test row used (rows below go to val/report KL)")
ap.add_argument("--chunk", type=int, default=500)
ap.add_argument("--steps", default="auto", help='"auto" = about 12 log-spaced saved checkpoints, "all", or a comma list')
a = ap.parse_args()
jax.config.update("jax_enable_x64", True)
out_dir = a.out or a.run; os.makedirs(out_dir, exist_ok=True)
assert (a.n // a.chunk) % 8 == 0, "the number of chunks n / chunk must be a multiple of 8"

cfg = json.load(open(f"{a.run}/config.json"))
L, PS_run, m2d_run = cfg["L"], cfg["ps_list"], np.asarray(cfg["model_to_dataset"])
PS = a.ps.split(",") if a.ps else PS_run
assert set(PS) <= set(PS_run), f"{sorted(set(PS) - set(PS_run))} not in the run"
sel = np.flatnonzero(np.isin(np.asarray(PS_run)[m2d_run], PS))       # models analysed
m2d = np.array([PS.index(PS_run[d]) for d in m2d_run[sel]])            # their p, indexed into PS
M, B = len(sel), cfg["batch"]
sig_inj = cfg.get("noise", 0.0) if cfg.get("optimizer") == "sgd_noise" else 0.0
conv = cfg.get("conv", "sparse")
if conv == "sparse":
    from resnet_sparse import ResidualConv2D
elif conv == "im2col":
    from resnet_im2col import ResidualConv2D
else:
    from models.resnet import ResidualConv2D
hil = nk.hilbert.Spin(s=1.5, N=L * L)
model = ResidualConv2D(layers=cfg["layers"], features=cfg["dh"], kernel_size=(3, 5), hilbert=hil, L=L, W=L,
                       channels=1, use_dropout=True, dropout_rate=cfg["dropout"])

# --- fixed-sector samples, paired with their logical flips ---------------------------------------------------
def group(c):
    pairs = c.reshape(c.shape[0], L * L, 2)
    return np.array([-3, -1, 1, 3])[(pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)]
reorder = lambda x: x.reshape(x.shape[0], 2, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * 2)
X = []
for p in PS:
    raw = pd.read_csv(f"{a.data_root}/testdata/toricopenpqv3/d=2/measurements_L={L}_p={p}.csv", delimiter=" ",
                      header=None, skiprows=a.row0, nrows=a.n).dropna(axis=1, how="all").to_numpy()
    assert len(raw) == a.n, f"only {len(raw)} test rows past {a.row0} at p={p}"
    X.append(group(reorder(raw)))
X = jnp.asarray(np.stack(X))                                        # [P, n, sites]
XL = logical_flip(X, L)

lp2 = jax.jit(jax.vmap(make_log_p_fixed(L, both=True), in_axes=(0, None)))
h_exact = []                                                         # positive control: exact distribution
for j, p in enumerate(PS):
    hx = []
    for i in range(0, a.n, 5000):
        e, o = lp2(X[j, i:i + 5000], float(p))                       # log p_fixed(x), log p_fixed(Lx) = log p_odd(x)
        hx.append(np.asarray(e - o))
    hx = np.concatenate(hx)                                          # +inf where the other sector is impossible (p = 0)
    h_exact.append(float(0.5 * hx.mean()) if np.isfinite(hx).all() else float("inf"))

# --- per-chunk gradients of all analysed models at once --------------------------------------------------------
def chunk_stats(params, x, xl, key):
    f = lambda prm, xx: 2.0 * jnp.mean(model.apply(prm, xx, rngs={"dropout": key}))
    lx, gx = jax.value_and_grad(f)(params, x)
    ll, gl = jax.value_and_grad(f)(params, xl)
    return ravel_pytree(gx)[0], ravel_pytree(gl)[0], lx, ll
chunk_all = jax.jit(jax.vmap(chunk_stats))

def welford(st, v):
    if st is None:
        return 1, v, jnp.zeros_like(v)
    n, mean, m2 = st
    n += 1; d = v - mean; mean = mean + d / n
    return n, mean, m2 + d * (v - mean)

def measure(params, step):
    K = a.n // a.chunk
    keys = jax.random.split(jax.random.PRNGKey(7_000_000 + step), K)
    G = 8
    gsum = [None] * G; sx = sl_ = None; hs = []
    for k in range(K):
        s = slice(k * a.chunk, (k + 1) * a.chunk)
        gx, gl, lx, ll = chunk_all(params, X[m2d, s], XL[m2d, s], jax.random.split(keys[k], M))
        d = 0.5 * (gx - gl)
        gsum[k % G] = d if gsum[k % G] is None else gsum[k % G] + d      # group g = chunks k = g mod G
        sx, sl_ = welford(sx, gx), welford(sl_, gl)
        hs.append(np.asarray(0.5 * (lx - ll)))
    gg = jnp.stack(gsum) / (K // G)                                    # [G, M, P] group means of g
    s1 = a.chunk * 0.5 * (sx[2] + sl_[2]) / (K - 1)                   # per-sample gradient variance, mixed sector
    v = s1 / B + sig_inj ** 2
    live = v > 0
    w = jnp.where(live, 1.0 / jnp.where(live, v, 1.0), 0.0)
    P = live.sum(1)
    def u_stat(gs):                                                    # unbiased sum_i g_i^2 w_i from groups gs
        n = gs.shape[0]; t = gs.sum(0)
        return jnp.sum((t ** 2 - jnp.sum(gs ** 2, axis=0)) * w, axis=1) / (n * (n - 1))
    cross = u_stat(gg)
    jk = jnp.stack([u_stat(jnp.delete(gg, i, axis=0)) for i in range(G)])   # jackknife over groups
    cross_se = jnp.sqrt((G - 1) / G * jnp.sum((jk - jk.mean(0)) ** 2, axis=0))
    gm = gg.mean(0)
    hs = np.stack(hs)
    return dict(step=step,
                h=hs.mean(0).round(7).tolist(), h_se=(hs.std(0, ddof=1) / np.sqrt(K)).round(7).tolist(),
                r2=np.asarray(cross / P).tolist(), r2_se=np.asarray(cross_se / P).tolist(),
                g_norm2=np.asarray(jnp.sum(gm ** 2, axis=1)).tolist(),
                noise_per_param=np.asarray(jnp.sum(jnp.where(live, v, 0.0), axis=1) / P).tolist(),
                live_params=np.asarray(P).tolist())

avail = sorted(int(f[len("ckpt_step"):-4]) for f in os.listdir(a.run) if f.startswith("ckpt_step") and f[9:-4].isdigit())
if a.steps == "auto":
    steps = sorted({avail[int(round(i))] for i in np.linspace(0, len(avail) - 1, 12)})
elif a.steps == "all":
    steps = avail
else:
    steps = [int(s) for s in a.steps.split(",")]
assert set(steps) <= set(avail), f"no checkpoint for steps {sorted(set(steps) - set(avail))}"
res = dict(run=a.run, ds=cfg["ds"], L=L, layers=cfg["layers"], optimizer=cfg.get("optimizer"), lr=cfg.get("lr"),
           batch=B, sigma_injected=sig_inj, total_steps=cfg["steps"], ps=PS, seeds=cfg["seeds"],
           model_to_dataset=m2d.tolist(), n=a.n, chunk=a.chunk, h_exact=h_exact, checkpoints=[])
t0 = time.time()
for s in steps:
    with open(f"{a.run}/ckpt_step{s}.pkl", "rb") as f:
        params = jax.tree.map(lambda x: jnp.asarray(x)[sel], pickle.load(f))
    r = measure(params, s); res["checkpoints"].append(r)
    r2 = np.asarray(r["r2"]).reshape(len(PS), -1).mean(1)
    print(f"step {s:>7d}  {time.time() - t0:7.0f}s  r_rms/p: "
          + " ".join(f"{np.sqrt(max(x, 0)):.2e}" for x in r2), flush=True)
    json.dump(res, open(f"{out_dir}/lsq_snr.json", "w"))
print("h_exact/p:", " ".join(f"{h:.3f}" for h in h_exact)); print("DONE", flush=True)
