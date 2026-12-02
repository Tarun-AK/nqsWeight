"""Recover the per-copy KL behind the original Fig. 4b (vanilla 3-layer CNN, L = 4, 6, 8).

The saved runs are logs/<target>/d=2/Conv2D_oct_L=<L>.pkl for target = toricopenpqv3 (rho_p, fixed logical) and
toricopenpquv3 (sigma_p, no logical): 200 models each, index = 10 * (index of p in 0.00..0.19 step 0.01) + copy.
The model is NetKet's FastARNNConv2D(layers=3, features=20, kernel_size=(L//2, L//2)) on the grouped spin-3/2 Hilbert
space, exactly as in plotter.py (instantiate_model, "Conv2D" branch). Each model is evaluated on all 100k test samples
with exact log-probabilities (testdata/<target>/d=2/ps_*.csv): KL = mean(log p - 2 log psi).
Writes revision/data/fig4b_recovered.json: {target: {L: {p: [KL per copy]}}}.
Run from the repo root with the project venv:  .venv/bin/python revision/recover_fig4b.py
"""
import json, os, pickle, sys
import numpy as np
import jax, jax.numpy as jnp
import netket as nk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import pandas as pd

# copied verbatim from plotter.py (importing plotter.py starts a ray cluster)
def reorder_serialization(new_array, L, d=2):
    N_samples, N = new_array.shape
    arr = new_array.reshape(N_samples, d, L, L)
    arr = arr.transpose(0, 2, 3, 1)
    return arr.reshape(N_samples, L * L * d)

def group(configs, L):
    num_samples = configs.shape[0]
    pairs = configs.reshape(num_samples, L * L, 2)
    idx = (pairs[..., 0] == -1).astype(int) * 2 + (pairs[..., 1] == -1).astype(int)
    mapping = np.array([-3, -1, 1, 3])
    return mapping[idx]

def load_measurements_and_logps(ansatz, data_dir, HType, L, d, p, data_mode="train"):

    if "ToricCoherent" in HType:
        filename = f"{data_mode}data/toriccoherent/L{L}.pkl"
        with open(filename, "rb") as f:
            etaDict = pickle.load(f)
        logPs = []
        measurements = []
        for i in range(len(etaDict[p])):
            measurement, logP = (
                compute_syndromes(etaDict[p][i]["sample"], etaDict[p][i]["logp"])
                if HType == "ToricCoherent"
                else (etaDict[p][i]["sample"].flatten(), etaDict[p][i]["logp"])
            )
            measurements.append(measurement)
            logPs.append(logP)
        return np.array(measurements), np.log(2) * np.array(logPs)[:, 0, 0]
    letter = "h" if "Ising" in HType else "p"
    delim = "\t" if "Ising" in HType else " "
    pname = f"{int(p)}" if "ToricCoherent" in HType else f"{p:.3f}"
    measurements = pd.read_csv(
        f"{data_mode}data/{HType.lower()}/d={d}/measurements_L={L}_{letter}={pname}.csv",
        delimiter=delim,
        header=None,
    )
    measurements = measurements.dropna(axis=1, how="all").to_numpy()
    if "PQ" in HType:
        measurements = reorder_serialization(measurements, L)
        if "Ungrouped" not in ansatz:
            measurements = group(measurements, L)
    if HType == "GHZ":
        logPs = np.log(prob(measurements, L, p) + 1e-20)
    else:
        ps = pd.read_csv(
            f"{data_mode}data/{HType.lower()}/d={d}/ps_L={L}_{letter}={pname}.csv",
            delimiter=delim,
            header=None,
        )
        ps = ps.to_numpy()
        logPs = np.log(ps)[:, 0]
        if HType == "ToricPBCRef":
            logPs = logPs - np.log(2)
    return measurements, logPs


PS = np.round(np.arange(0, 0.2, 0.01), 3)
OUT = os.path.join(ROOT, os.environ.get("FIG4B_OUT", "revision/data/fig4b_recovered.json"))
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for H in ("ToricOpenPQV3", "ToricOpenPQUV3"):
    for L in (4, 6, 8):
        if str(L) in res.get(H, {}): continue
        hilbert = nk.hilbert.Spin(s=1.5, N=L ** 2)
        model = nk.models.FastARNNConv2D(layers=3, features=20, kernel_size=(L // 2, L // 2), hilbert=hilbert)
        params = pickle.load(open(f"logs/{H.lower()}/d=2/Conv2D_oct_L={L}.pkl", "rb"))["params"]
        logpsi10 = jax.jit(jax.vmap(lambda p, x: model.apply({"params": p}, x), in_axes=(0, None)))
        out = {}
        for i, p in enumerate(PS):
            x, logp = load_measurements_and_logps("Conv2D_oct", None, H, L, 2, p, data_mode="test")
            x = jnp.asarray(x, dtype=jnp.float64)
            pc = jax.tree.map(lambda a: a[10 * i:10 * i + 10], params)       # the 10 copies at this p, in one call
            lt = np.concatenate([np.asarray(logpsi10(pc, x[k:k + 20000])) for k in range(0, len(x), 20000)], axis=1)
            kls = [float(v) for v in np.mean(logp[None, :] - 2 * lt, axis=1)]
            out[f"{p:.3f}"] = kls
            print(H, L, f"{p:.3f}", np.round(kls, 3), flush=True)
        res.setdefault(H, {})[str(L)] = out
        json.dump(res, open(OUT, "w"))
print("saved", OUT)
