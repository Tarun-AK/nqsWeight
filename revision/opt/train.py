"""Campaign trainer for the referee-response numerics.

Training is the reference `multiTrainer.MultiTrainer` loop, unchanged:
    rng, sub = jax.random.split(rng); trainer.run_step(sub)
With --conv original and --optimizer adabelief it reproduces the old runs bit for bit;
--conv im2col (default) is the same model to float64 machine precision, 4-7x faster.

Added around the loop, without touching its RNG stream:
  * test-set KL for every model at log-spaced steps          -> kl.jsonl
  * parameter checkpoints at --ckpt-steps, one file per step -> ckpt_step<N>.pkl
  * a resume state every --state-every steps                 -> state.pkl
  * training loss, averaged per 100 steps                    -> loss.npy
KL is evaluated exactly as the plotter does it: same parameters, dropout off,
KL = <log p_exact - 2 log psi> over the test samples of that model's p.
"""
import argparse, json, os, pickle, sys, time
from functools import partial

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("NQS_ROOT", os.path.expanduser("~/nqsWeight"))
sys.path[:0] = [REPO, HERE]

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import netket as nk
import optax

from multiTrainer import MultiTrainer

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ds", choices=["toricopenpquv3", "toricopenpqv3"], required=True)
ap.add_argument("--L", type=int, required=True)
ap.add_argument("--layers", type=int, required=True)
ap.add_argument("--dh", type=int, default=24)
ap.add_argument("--dropout", type=float, default=0.2)
ap.add_argument("--ps", default="full",
                help='"full" = 0.00..0.19 step 0.01; "fine" = full, plus step 0.005 in 0.03..0.12 '
                     '(29 values); or a comma list of p strings exactly as in the filenames')
ap.add_argument("--data-root", default=REPO, help="directory holding traindata/ and testdata/")
ap.add_argument("--seeds", type=int, default=5, help="models per p-value")
ap.add_argument("--base-key", type=int, default=0)
ap.add_argument("--steps", type=int, default=400_000)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--n-train", type=int, default=0, help="subsample training set to N per p (0 = all)")
ap.add_argument("--extra-train", default="",
                help="root holding more training samples (<root>/traindata/<ds>/d=2/...), appended to the "
                     "default training set before any --n-train subsampling")
ap.add_argument("--optimizer", choices=["adabelief", "sgd", "sgd_noise"], default="adabelief")
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--noise", type=float, default=0.0, help="sgd_noise: std of isotropic Gaussian added to gradients")
ap.add_argument("--conv", choices=["sparse", "im2col", "original"], default="sparse")
ap.add_argument("--n-val", type=int, default=20_000, help="test rows [0, n_val): validation, picks the best step")
ap.add_argument("--n-eval", type=int, default=20_000, help="test rows [n_val, n_val+n_eval): reported KL")
ap.add_argument("--eval-chunk", type=int, default=500)
ap.add_argument("--eval-every", type=int, default=0, help="also evaluate every N steps (0 = only the log-spaced schedule)")
ap.add_argument("--ckpt-steps", default="eval",
                help='"eval" = parameters at every eval step (~40, log-spaced) and the final step; '
                     'or a comma list of steps, "final" allowed')
ap.add_argument("--state-every", type=int, default=20_000)
ap.add_argument("--distill-steps", type=int, default=0,
                help="first N steps minimize MSE(2 log psi, log p_exact) on the training samples "
                     "(needs traindata ps_ files); remaining steps up to --steps are normal NLL")
ap.add_argument("--loss", choices=["nll", "jeffreys", "js"], default="nll",
                help="jeffreys = KL(p||q) + KL(q||p) = NLL + reverse KL; js = Jensen-Shannon. Both evaluate the "
                     "exact fixed-sector probability of configurations sampled from the model (toricopenpqv3 only)")
ap.add_argument("--warm-steps", type=int, default=0,
                help="--loss jeffreys/js: train with plain NLL for the first N steps, then switch (same optimizer "
                     "state). JS has no gradient while model and data do not overlap, so it needs this")
ap.add_argument("--q-batch", type=int, default=128, help="model samples per model per step for --loss jeffreys/js")
ap.add_argument("--viol-penalty", type=float, default=10.0,
                help="nats subtracted from log p per bond a model sample sets that is 0 in every data sample "
                     "(exact log p is -inf there); keeps the model-sample terms finite and graded")
ap.add_argument("--eval-rkl", type=int, default=0,
                help="toricopenpqv3 only: at each eval step draw N samples per model and log the reverse-KL "
                     "estimate and the fraction of wrong-sector samples (0 = off)")
ap.add_argument("--init", default="",
                help="transfer learning: a params pickle of another run (e.g. its ckpt_best.pkl, stacked over its "
                     "models); every model of this run starts from model --init-index of it, with a fresh optimizer")
ap.add_argument("--init-index", type=int, default=0)
a = ap.parse_args()

if a.conv == "sparse":        # im2col, masked taps skipped: bit-identical to im2col, ~8% faster
    from resnet_sparse import ResidualConv2D
elif a.conv == "im2col":
    from resnet_im2col import ResidualConv2D
else:
    from models.resnet import ResidualConv2D

os.makedirs(a.out, exist_ok=True)
L = a.L
if a.ps == "full":
    PS = [f"{p:.3f}" for p in np.arange(0.0, 0.2, 0.01)]
elif a.ps == "fine":
    PS = sorted({f"{p:.3f}" for p in np.arange(0.0, 0.2, 0.01)} |
                {f"{0.03 + 0.005 * i:.3f}" for i in range(19)}, key=float)
else:
    PS = a.ps.split(",")          # verbatim: must match the filenames


# --- data: same loading path as gpuTraining1.py --------------------------------------
def group(c, L):
    pairs = c.reshape(c.shape[0], L * L, 2)
    idx = (pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)
    return np.array([-3, -1, 1, 3])[idx]

def reorder(x, L, d=2):
    return x.reshape(x.shape[0], d, L, L).transpose(0, 2, 3, 1).reshape(x.shape[0], L * L * d)

def samples(split, p, root=None):
    raw = pd.read_csv(f"{root or a.data_root}/{split}/{a.ds}/d=2/measurements_L={L}_p={p}.csv",
                      delimiter=" ", header=None).dropna(axis=1, how="all").to_numpy()
    return group(reorder(raw, L), L)

train = [samples("traindata", p) for p in PS]
if a.extra_train:
    train = [np.concatenate([t, samples("traindata", p, a.extra_train)]) for t, p in zip(train, PS)]
    print(f"training samples per p: {[len(t) for t in train]}", flush=True)
sub_idx = None
if a.n_train:
    sub = np.random.default_rng(12345)
    sub_idx = [sub.choice(len(t), a.n_train, replace=False) for t in train]
    train = [t[i] for t, i in zip(train, sub_idx)]
train = jnp.array(train)

if a.distill_steps:                                # exact log p of every training sample
    train_lp = []
    for i, p in enumerate(PS):
        v = np.log(pd.read_csv(f"{a.data_root}/traindata/{a.ds}/d=2/ps_L={L}_p={p}.csv",
                               header=None).to_numpy().ravel())
        train_lp.append(v if sub_idx is None else v[sub_idx[i]])
    train_lp = jnp.array(train_lp)
    assert train_lp.shape == train.shape[:2], "traindata ps_ must match the training samples"

# Held-out test rows are split once: a validation block that only chooses the step, and a disjoint
# report block whose KL is what goes in the paper. Training data is never touched.
tx, tl = [], []
for p in PS:
    tx.append(samples("testdata", p)[: a.n_val + a.n_eval])
    tl.append(np.log(pd.read_csv(f"{a.data_root}/testdata/{a.ds}/d=2/ps_L={L}_p={p}.csv",
                                 header=None).to_numpy().ravel()[: a.n_val + a.n_eval]))
tx, tl = np.array(tx), np.array(tl)
val_x, val_lp = jnp.array(tx[:, : a.n_val]), jnp.array(tl[:, : a.n_val])
rep_x, rep_lp = jnp.array(tx[:, a.n_val:]), jnp.array(tl[:, a.n_val:])
trn_x = train[:, : a.n_eval]          # rows the models train on, for the generalization gap
del tx, tl


# --- model / trainer ------------------------------------------------------------------
hil = nk.hilbert.Spin(s=1.5, N=L * L)
mk = lambda dp: ResidualConv2D(layers=a.layers, features=a.dh, kernel_size=(3, 5), hilbert=hil,
                               L=L, W=L, channels=1, use_dropout=True, dropout_rate=dp)
model, eval_model = mk(a.dropout), mk(0.0)      # identical parameter trees; eval = dropout off

if a.optimizer == "adabelief":
    opt = optax.adabelief(a.lr)
else:
    opt = optax.sgd(a.lr)


class NoisyTrainer(MultiTrainer):
    """Noisy gradient descent: isotropic N(0, noise^2) added to each model's gradient.
    Batch and dropout keys come from the same splits as the reference; the noise key is
    folded off the step key, so all optimizers see the identical batch sequence."""
    @partial(jax.jit, static_argnums=(0,))
    def step(self, params, opt_state, rng):
        sample_rng, dropout_master_rng = jax.random.split(rng)
        batch = self.sample_batch(sample_rng)
        dropout_keys = jax.random.split(dropout_master_rng, self.num_models)
        loss, grads = self.loss_and_grad(params, batch, dropout_keys)
        nkeys = jax.random.split(jax.random.fold_in(rng, 0xB0B), self.num_models)
        def add(g, k):
            leaves, tree = jax.tree_util.tree_flatten(g)
            ks = jax.random.split(k, len(leaves))
            return jax.tree_util.tree_unflatten(
                tree, [x + a.noise * jax.random.normal(kk, x.shape, x.dtype) for x, kk in zip(leaves, ks)])
        grads = jax.vmap(add)(grads, nkeys)
        updates, new_opt = jax.vmap(self.optimizer.update)(grads, opt_state, params)
        return jax.tree.map(lambda p, u: p + u, params, updates), new_opt, loss


class DataArgTrainer(MultiTrainer):
    """MultiTrainer.step with the training set passed to jit as an argument rather than read from self, where
    jit embeds it as a constant (1M samples = 8 GB constant, which exhausts host memory at compile time).
    Same keys, same indices, same batch: bit-identical to MultiTrainer."""
    def run_step(self, rng):
        self.params, self.opt_state, loss = self._step(self.params, self.opt_state, rng, self.datasets)
        self.step_count += 1
        return loss

    @partial(jax.jit, static_argnums=(0,))
    def _step(self, params, opt_state, rng, data):
        sample_rng, dropout_master_rng = jax.random.split(rng)
        n = data.shape[1]
        idx = jax.vmap(lambda k: jax.random.choice(k, n, (self.batch_size,), replace=True))(
            jax.random.split(sample_rng, self.num_models))
        batch = data[self.model_to_dataset[:, None], idx]
        dropout_keys = jax.random.split(dropout_master_rng, self.num_models)
        loss, grads = self.loss_and_grad(params, batch, dropout_keys)
        updates, new_opt = jax.vmap(self.optimizer.update)(grads, opt_state, params)
        return jax.tree.map(lambda p, u: p + u, params, updates), new_opt, loss


USE_Q = a.loss != "nll" or a.eval_rkl > 0
if USE_Q:
    assert a.ds == "toricopenpqv3", "model-sample terms need the fixed-sector probability"
    from tn_fixed import make_log_p_fixed
    _lp2 = make_log_p_fixed(L, both=True)                       # (log p_fixed, log p_other-sector)
    LN2, PV = np.log(2.0), jnp.asarray([float(p) for p in PS])
    LOCAL = jnp.asarray(hil.local_states, dtype=train.dtype)    # value of each output index: NetKet orders [3, 1, -1, -3]
    _fix = np.zeros((L, L), bool); _fix[:, 0] = True; _fix[L - 1] = True
    FIX = jnp.asarray(_fix.ravel())                             # sites whose i=0 bond is 0 in every data sample

    def log_p_soft(x, p):
        """x [n, sites] -> (log p_fixed, log p_other). A set bond that the data never sets (exact log p = -inf)
        is cleared and charged --viol-penalty nats instead."""
        viol = FIX[None] & (x > 0)                              # value index >= 2  <=>  i=0 bond set
        e, o = jax.vmap(_lp2, in_axes=(0, None))(jnp.where(viol, x - 4, x), p)
        pen = a.viol_penalty * viol.sum(1)
        return e - pen, o - pen

    def sample_q(params, key, n):
        """n configurations drawn from one model, dropout off: one forward pass per site."""
        def site(x, ik):
            i, k = ik
            logits = 2.0 * eval_model.apply(params, x, method="conditionals_log_psi")[:, i, :]
            return x.at[:, i].set(LOCAL[jax.random.categorical(k, logits, axis=-1)]), None
        x, _ = jax.lax.scan(site, jnp.full((n, L * L), LOCAL[0]),
                            (jnp.arange(L * L), jax.random.split(key, L * L)))
        return x


class DivTrainer(DataArgTrainer):
    """NLL plus terms on configurations sampled from the model, whose exact fixed-sector probability comes from
    tn_fixed. The data batch and dropout keys are split from the step key exactly as in MultiTrainer; the key
    for the model samples is folded off it.
        jeffreys : KL(p||q) + KL(q||p) = NLL + E_q[log q - log p]          (up to the constant entropy of p)
        js       : (KL(p||m) + KL(q||m)) / 2,  m = (p + q) / 2
    Expectations over q use the score-function gradient with the batch mean as baseline. On model samples q is
    the dropout-off network; on data it is the usual dropout network. The value returned for the loss history
    is the estimate of the objective itself (jeffreys: NLL + reverse KL; js: the JS divergence)."""
    def run_step(self, rng):
        step = self._step if self.step_count < a.warm_steps else self._div_step     # warm-up = DataArgTrainer's NLL step
        self.params, self.opt_state, loss = step(self.params, self.opt_state, rng, self.datasets)
        self.step_count += 1
        return loss

    def _loss(self, params, xb, drng, xq, p):
        lq_d = 2.0 * self.apply_fn(params, xb, rngs={"dropout": drng})
        lq_s = 2.0 * eval_model.apply(params, xq)
        lp_s = log_p_soft(xq, p)[0]
        if a.loss == "jeffreys":
            d = jax.lax.stop_gradient(lq_s - lp_s)
            return -lq_d.mean() + ((d - d.mean()) * lq_s).mean(), -lq_d.mean() + d.mean()
        lp_d = log_p_soft(xb, p)[0]
        ka = (lp_d - (jnp.logaddexp(lp_d, lq_d) - LN2)).mean()            # KL(p||m), differentiable through q
        f = lq_s - (jnp.logaddexp(lp_s, lq_s) - LN2)                      # log q/m on model samples
        fs = jax.lax.stop_gradient(f)
        return 0.5 * (ka + ((fs - fs.mean()) * lq_s).mean() + f.mean()), 0.5 * (ka + fs.mean())

    @partial(jax.jit, static_argnums=(0,))
    def _div_step(self, params, opt_state, rng, data):
        sample_rng, dropout_master_rng = jax.random.split(rng)
        n = data.shape[1]
        idx = jax.vmap(lambda k: jax.random.choice(k, n, (self.batch_size,), replace=True))(
            jax.random.split(sample_rng, self.num_models))
        batch = data[self.model_to_dataset[:, None], idx]
        dropout_keys = jax.random.split(dropout_master_rng, self.num_models)
        qkeys = jax.random.split(jax.random.fold_in(rng, 0x5EC), self.num_models)
        xq = jax.vmap(lambda p_, k: sample_q(p_, k, a.q_batch))(params, qkeys)
        (_, val), grads = jax.vmap(jax.value_and_grad(self._loss, has_aux=True))(
            params, batch, dropout_keys, xq, PV[self.model_to_dataset])
        updates, new_opt = jax.vmap(self.optimizer.update)(grads, opt_state, params)
        return jax.tree.map(lambda p, u: p + u, params, updates), new_opt, val


assert a.loss == "nll" or (a.optimizer != "sgd_noise" and not a.distill_steps)
Trainer = NoisyTrainer if a.optimizer == "sgd_noise" else DivTrainer if a.loss != "nll" else DataArgTrainer
tr = Trainer(datasets=train, models_per_dataset=a.seeds, model=model, batch_size=a.batch,
             sample_input=jnp.ones((1, hil.size)), optimizer=opt,
             out=None, save_freq=10**12, base_key=a.base_key)
m2d = np.asarray(tr.model_to_dataset)
if a.init and not os.path.exists(f"{a.out}/state.pkl"):  # transfer: all models start from one saved model
    with open(a.init, "rb") as f:
        src = pickle.load(f)
    one = jax.tree.map(lambda x: jnp.asarray(x)[a.init_index], src)
    init = jax.tree.map(lambda x: jnp.repeat(x[None], tr.num_models, axis=0), one)
    assert jax.tree.structure(init) == jax.tree.structure(tr.params) and all(
        x.shape == y.shape for x, y in zip(jax.tree.leaves(init), jax.tree.leaves(tr.params))), "--init: architecture mismatch"
    tr.params = init
    tr.opt_state = jax.vmap(opt.init)(tr.params)
    print(f"initialised all {tr.num_models} models from model {a.init_index} of {a.init}", flush=True)

if a.distill_steps:
    # Distillation: same sampling, dropout and optimizer as the NLL phase; only the loss differs.
    m2d_j, n_tr = jnp.asarray(m2d), train.shape[1]

    def _mse(params, x, lp, drng):
        return jnp.mean((2.0 * model.apply(params, x, rngs={"dropout": drng}) - lp) ** 2)

    @jax.jit
    def mse_step(params, opt_state, rng):
        srng, drng = jax.random.split(rng)
        idx = jax.vmap(lambda k: jax.random.choice(k, n_tr, (a.batch,), replace=True))(
            jax.random.split(srng, tr.num_models))
        x, lp = train[m2d_j[:, None], idx], train_lp[m2d_j[:, None], idx]
        loss, g = jax.vmap(jax.value_and_grad(_mse))(params, x, lp, jax.random.split(drng, tr.num_models))
        upd, opt_state = jax.vmap(opt.update)(g, opt_state, params)
        return jax.tree.map(lambda p, u: p + u, params, upd), opt_state, loss


@jax.jit
def logp_chunk(params, x):                      # params [M,...], x [M, n, sites]
    return jax.vmap(lambda p, xx: 2.0 * eval_model.apply(p, xx))(params, x)

def logq(params, xs):                             # xs [D, n, sites] -> model log-probs [M, n]
    xm = xs[m2d]
    return np.concatenate([np.asarray(logp_chunk(params, xm[:, i:i + a.eval_chunk]))
                           for i in range(0, xm.shape[1], a.eval_chunk)], axis=1)

if a.eval_rkl:
    @jax.jit
    def q_diag(params, key):
        """per model, from fresh model samples: reverse KL estimate E_q[log q - log p_fixed], and the fraction of
        samples that are more probable in the other logical sector than in the fixed one"""
        def one(p_, k, pv):
            x = sample_q(p_, k, a.eval_rkl)
            e, o = log_p_soft(x, pv)
            return (2.0 * eval_model.apply(p_, x) - e).mean(), (o > e).mean()
        return jax.vmap(one)(params, jax.random.split(key, tr.num_models), PV[tr.model_to_dataset])

def kl_nll(params, xs, lps):                      # per model: KL, its sampling error, NLL
    lq = logq(params, xs)
    d = np.asarray(lps)[m2d] - lq
    return d.mean(1), d.std(1) / np.sqrt(d.shape[1]), -lq.mean(1)


# --- schedule -------------------------------------------------------------------------
eval_steps = sorted({int(s) for s in np.unique(np.round(np.logspace(0, np.log10(a.steps), 40)))} | {a.steps}
                    | (set(range(a.eval_every, a.steps + 1, a.eval_every)) if a.eval_every else set())
                    | ({a.distill_steps} if a.distill_steps else set())
                    | ({a.warm_steps} if a.loss != "nll" and 0 < a.warm_steps < a.steps else set()))
ckpts = set(eval_steps) | {a.steps} if a.ckpt_steps == "eval" else \
        {a.steps if s == "final" else int(s) for s in a.ckpt_steps.split(",")}
cfg = dict(vars(a), ps_list=PS, num_models=tr.num_models, model_to_dataset=m2d.tolist(),
           eval_steps=eval_steps, host=os.uname().nodename, jax=jax.__version__)

rng, step, loss_acc, loss_hist = jax.random.PRNGKey(a.base_key), 0, [], []
M = tr.num_models                                 # best-by-validation, tracked per model
best = dict(val=np.full(M, np.inf), step=np.zeros(M, int), kl=np.full(M, np.nan),
            kl_se=np.full(M, np.nan), params=tr.params)
state_f = f"{a.out}/state.pkl"
if os.path.exists(state_f):                                    # resume, exactly where we left off
    with open(state_f, "rb") as f:
        s = pickle.load(f)
    tr.params, tr.opt_state, rng, step, loss_hist = s["params"], s["opt_state"], s["rng"], s["step"], s["loss_hist"]
    best = s["best"]
    tr.step_count = step
    kf = f"{a.out}/kl.jsonl"                                   # eval rows past the saved state are redone below
    if os.path.exists(kf):
        keep = [r for r in open(kf) if json.loads(r)["step"] <= step]
        open(kf, "w").writelines(keep)
    print(f"resumed at step {step}", flush=True)
if not os.path.exists(f"{a.out}/config.json"):                # also for a state assembled by merge_states.py
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)

t0 = time.time()
while step < a.steps:
    if a.distill_steps and step == a.distill_steps:          # MSE -> NLL: fresh optimizer state
        tr.opt_state = jax.vmap(opt.init)(tr.params)
        print(f"step {step}: distillation done, switching to NLL", flush=True)
    rng, sub = jax.random.split(rng)
    if step < a.distill_steps:
        tr.params, tr.opt_state, l = mse_step(tr.params, tr.opt_state, sub)
        loss_acc.append(l)
    else:
        loss_acc.append(tr.run_step(sub))
    step += 1
    if step % 100 == 0:
        loss_hist.append(np.asarray(jnp.stack(loss_acc).mean(0))); loss_acc = []
    if step in eval_steps:
        kl, se, nll_te = kl_nll(tr.params, rep_x, rep_lp)
        vkl, _, _ = kl_nll(tr.params, val_x, val_lp)
        nll_tr = -logq(tr.params, trn_x).mean(1)
        gap = nll_te - nll_tr                     # > 0 and growing = overfitting
        up = vkl < best["val"]
        best["val"] = np.where(up, vkl, best["val"]); best["step"] = np.where(up, step, best["step"])
        best["kl"] = np.where(up, kl, best["kl"]); best["kl_se"] = np.where(up, se, best["kl_se"])
        best["params"] = jax.tree.map(
            lambda b, c: jnp.where(jnp.asarray(up).reshape((-1,) + (1,) * (c.ndim - 1)), c, b),
            best["params"], tr.params)
        row = {"step": step, "wall_s": round(time.time() - t0, 1),
               "kl": kl.round(6).tolist(), "kl_se": se.round(6).tolist(),
               "val_kl": vkl.round(6).tolist(), "nll_train": nll_tr.round(6).tolist(),
               "nll_test": nll_te.round(6).tolist(), "gap": gap.round(6).tolist()}
        if a.eval_rkl:                                    # key depends only on the step: same on resume
            rk, wr = q_diag(tr.params, jax.random.PRNGKey(10**6 + step))
            row["rkl"], row["wrong"] = np.asarray(rk).round(5).tolist(), np.asarray(wr).round(5).tolist()
        with open(f"{a.out}/kl.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        sh = (len(PS), a.seeds)
        print(f"step {step:>7d}  {time.time()-t0:8.0f}s  KL/p: "
              + " ".join(f"{v:.3f}" for v in kl.reshape(sh).mean(1))
              + f"  | gap mean {gap.mean():+.4f} max {gap.max():+.4f}"
              + ("  | wrong-sector/p: " + " ".join(f"{v:.3f}" for v in np.asarray(wr).reshape(sh).mean(1)) if a.eval_rkl else ""),
              flush=True)
    if step in ckpts:
        with open(f"{a.out}/ckpt_step{step}.pkl", "wb") as f:
            pickle.dump(jax.device_get(tr.params), f)
    if step % a.state_every == 0 or step == a.steps:
        tmp = state_f + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"params": jax.device_get(tr.params), "opt_state": jax.device_get(tr.opt_state),
                         "rng": rng, "step": step, "loss_hist": loss_hist,
                         "best": dict(best, params=jax.device_get(best["params"]))}, f)
        os.replace(tmp, state_f)                                 # atomic: never a half-written state
        np.save(f"{a.out}/loss.npy", np.array(loss_hist))

with open(f"{a.out}/ckpt_best.pkl", "wb") as f:
    pickle.dump(jax.device_get(best["params"]), f)
json.dump({"ps": PS, "seeds": a.seeds, "best_step": best["step"].tolist(), "val_kl": best["val"].round(6).tolist(),
           "kl_at_best": best["kl"].round(6).tolist(), "kl_se_at_best": best["kl_se"].round(6).tolist()},
          open(f"{a.out}/best.json", "w"), indent=1)
open(f"{a.out}/DONE", "w").write(f"{step} steps, {time.time()-t0:.0f}s\n")
print("DONE", flush=True)
