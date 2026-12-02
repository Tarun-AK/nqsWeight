"""Checks of the model-sample machinery on a lattice small enough to enumerate (L=2: 4 sites, 256 states):
  1. sum_x q(x) = 1 and the sampler's frequencies match q
  2. the score-function gradients used for --loss jeffreys / js equal the exact gradients of
     KL(q||p) and of KL(q||m) + (pathwise) from enumeration."""
import itertools, numpy as np, jax, jax.numpy as jnp, netket as nk
jax.config.update("jax_enable_x64", True)
from resnet_sparse import ResidualConv2D
from tn_fixed import make_log_p_fixed
L, p, PEN = 2, 0.05, 10.0
hil = nk.hilbert.Spin(s=1.5, N=L * L)
model = ResidualConv2D(layers=1, features=6, kernel_size=(3, 5), hilbert=hil, L=L, W=L, channels=1, use_dropout=True, dropout_rate=0.0)
params = model.init(jax.random.PRNGKey(3), jnp.ones((1, L * L)))
params = jax.tree.map(lambda x: x + 0.3 * jax.random.normal(jax.random.PRNGKey(x.size), x.shape), params)   # away from init
LOCAL = jnp.asarray(hil.local_states).astype(int)       # value of each output index, as in train.py
X = jnp.asarray(list(itertools.product([-3, -1, 1, 3], repeat=L * L)))
logq = lambda prm, x: 2.0 * model.apply(prm, x)
print("sum_x q(x) =", float(jnp.exp(logq(params, X)).sum()))

def sample_q(prm, key, n):
    def site(x, ik):
        i, k = ik
        logits = 2.0 * model.apply(prm, x, method="conditionals_log_psi")[:, i, :]
        return x.at[:, i].set(LOCAL[jax.random.categorical(k, logits, axis=-1)]), None
    x, _ = jax.lax.scan(site, jnp.full((n, L * L), LOCAL[0]), (jnp.arange(L * L), jax.random.split(key, L * L)))
    return x
n = 400_000
xs = np.asarray(jax.jit(sample_q, static_argnums=2)(params, jax.random.PRNGKey(0), n))
code = (((xs + 3) // 2) * 4 ** np.arange(L * L - 1, -1, -1)).sum(1)
freq = np.bincount(code, minlength=4 ** (L * L)) / n; q = np.exp(np.asarray(logq(params, X)))
z = (freq - q) / np.sqrt(q * (1 - q) / n)
print(f"sampler: max |freq - q| = {np.abs(freq - q).max():.2e}, z-scores: rms {np.sqrt((z**2).mean()):.2f} (expect 1), max |z| {np.abs(z).max():.2f}")

_fix = np.zeros((L, L), bool); _fix[:, 0] = True; _fix[L - 1] = True; FIX = jnp.asarray(_fix.ravel())
_lp = make_log_p_fixed(L)
def lp_soft(x):
    viol = FIX[None] & (x > 0)
    return jax.vmap(_lp, in_axes=(0, None))(jnp.where(viol, x - 4, x), p) - PEN * viol.sum(1)
LP = lp_soft(X); print("sum_x p_soft(x) =", float(jnp.exp(LP).sum()), " (1 + small penalty leak)")
flat = lambda g: jnp.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(g)])
LN2 = np.log(2.0)
# exact objectives by enumeration
def rkl_exact(prm):
    lq = logq(prm, X); return (jnp.exp(lq) * (lq - LP)).sum()
def klqm_exact(prm):
    lq = logq(prm, X); return (jnp.exp(lq) * (lq - (jnp.logaddexp(LP, lq) - LN2))).sum()
# surrogates exactly as in train.py
def rkl_sur(prm, xq):
    lq = logq(prm, xq); d = jax.lax.stop_gradient(lq - lp_soft(xq)); return ((d - d.mean()) * lq).mean()
def klqm_sur(prm, xq):
    lq = logq(prm, xq); f = lq - (jnp.logaddexp(lp_soft(xq), lq) - LN2); fs = jax.lax.stop_gradient(f)
    return ((fs - fs.mean()) * lq).mean() + f.mean()
xq = jnp.asarray(xs)
for name, ex, su in (("reverse KL (jeffreys)", rkl_exact, rkl_sur), ("KL(q||m) (js)", klqm_exact, klqm_sur)):
    ge = flat(jax.grad(ex)(params))
    gs = jnp.stack([flat(jax.grad(su)(params, xq[i:i + 4000])) for i in range(0, n, 4000)])      # 100 batches
    gm, se = gs.mean(0), gs.std(0) / np.sqrt(len(gs))
    zz = (gm - ge) / (se + 1e-300)
    print(f"{name}: |exact grad| = {float(jnp.linalg.norm(ge)):.3f}, |estimate - exact| = {float(jnp.linalg.norm(gm - ge)):.4f}, "
          f"cosine = {float(gm @ ge / jnp.linalg.norm(gm) / jnp.linalg.norm(ge)):.5f}, z rms {float(jnp.sqrt((zz**2).mean())):.2f} (expect 1)")
