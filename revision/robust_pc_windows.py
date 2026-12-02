"""Sanity check: is the best-fit p_c of the depth collapse robust to the fitted p window?
Collapse (as in plot_collapse_profiles.py):  log(KL/N) + a*alpha*log(depth) = P(x1, u),  x1 = (p - p_c) depth^(a/nu),
u = log(depth^a / L),  N = 2L^2 - 2L + 1.  P: Chebyshev degree I in x1 times degree J in u (J = 0 at L = 10 alone, 2 for
L = 6-10), weighted linear least squares, weights 1/sigma with sigma the bootstrap s.e. of log median KL.
Windows: p in [PMIN, PMAX] for every PMIN in PMINS and PMAX in PMAXS (every data p value). Results are appended to
the pickle; windows already in it are skipped.
Degree I chosen per window by BIC = chi2_min + (#coefficients + #free exponents + 1) ln(n), I in DEGS.
Best p_c from the chi2 profile on PCS (other exponents re-fitted at each p_c). Error bar: 16-84% of the best p_c over
NBOOT seed resamples (direct Nelder-Mead from the best fit, p_c clipped to the scan range).
Fits (only those that pin p_c): L = 10 with nu = 1.5, alpha = 1.1 fixed; L = 6-10 with nu = 1.5 fixed; L = 6-10 with
nu = 1.5, alpha = 1.1 fixed.  Depth sets: layers 3-7 at L = 10 (3 and 7 exist only for p = 0.040-0.085) and layers 4-6
everywhere.  Data: Campaign 1 (15 seeds) + Campaign 1w at L = 10 (50 seeds in 0.040-0.085); final step, 100k test samples."""
import glob, json, os, itertools, pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data/eval100k")
OUT = os.path.join(HERE, "../images/revision_c1/collapse_pc_windows.png")
NU, AL = 1.5, 1.1
PCS = np.round(np.arange(0.03, 0.1501, 0.0025), 4)
PMINS = (0.0, 0.01, 0.02, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055, 0.06)   # every data p up to 0.06
PMAXS = (0.085, 0.09, 0.095, 0.10, 0.105, 0.11, 0.115, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19)  # every data p from 0.085
DEGS = range(3, 9)
NBOOT = 40
lin = lambda lo, hi, n: np.linspace(lo, hi, n)
FITS = {  # name: (Ls, J, to (s = a/nu, t = a*alpha, a), seed grids)
    "L10_nu_al": ((10,), 0, lambda v: (v[0] / NU, v[0] * AL, v[0]), [lin(0.05, 3, 60)]),
    "L6-10_nu": ((6, 8, 10), 2, lambda v: (v[0] / NU, v[0] * v[1], v[0]), [lin(0.05, 3, 15), lin(0, 5, 13)]),
    "L6-10_nu_al": ((6, 8, 10), 2, lambda v: (v[0] / NU, v[0] * AL, v[0]), [lin(0.05, 3, 60)]),
}
DEPTHS = {"3-7": lambda L: (3, 4, 5, 6, 7) if L == 10 else (4, 5, 6), "4-6": lambda L: (4, 5, 6)}


def load(L, l):
    fs = [f for s in ("c1", "c1_s1", "c1_s2") for f in glob.glob(f"{D}/{s}/pquv3_L{L}_l{l}/kl_step400000.json")]
    if L == 10:
        fs += glob.glob(f"{D}/c1w/pquv3_L10_l{l}_k*/kl_step400000.json")
    out = defaultdict(list)
    for f in fs:
        r = json.load(open(f)); k = np.array(r["kl"]).reshape(len(r["ps_list"]), r["seeds"])
        for p, row in zip(r["ps_list"], k):
            out[float(p)].extend(row)
    return out


_ROWS = None
def rows():
    """every (L, depth, p) point: log(median KL / N), weight, raw per-seed KLs"""
    global _ROWS
    if _ROWS is None:
        rng = np.random.default_rng(1); _ROWS = []
        for L in (6, 8, 10):
            for l in DEPTHS["3-7"](L):
                for p, v in sorted(load(L, l).items()):
                    v = np.array(v)
                    w = 1 / np.std([np.log(np.median(rng.choice(v, len(v)))) for _ in range(400)])
                    _ROWS.append((L, l, p, np.log(np.median(v)) - np.log(2 * L * L - 2 * L + 1), w, v))
    return _ROWS


def chi2(pts, I, J, pc, s, t, a, lk=None):
    L, d, p, W = pts["L"], pts["d"], pts["p"], pts["W"]
    lk = pts["lk"] if lk is None else lk
    x = (p - pc) * d ** s
    xs = 2 * (x - x.min()) / (x.max() - x.min() + 1e-300) - 1
    T = np.polynomial.chebyshev.chebvander(xs, I)
    if J:
        u = a * np.log(d) - np.log(L); us = (u - u.mean()) / (u.std() + 1e-12)
        T = np.concatenate([T * (us ** j)[:, None] for j in range(J + 1)], 1)
    y = lk + t * np.log(d)
    c, *_ = np.linalg.lstsq(T * W[:, None], y * W, rcond=None)
    return float((((T @ c - y) * W) ** 2).sum())


def task(args):
    fit, dset, pmin, pmax = args
    Ls, J, sta, grids = FITS[fit]
    sel = [r for r in rows() if r[0] in Ls and r[1] in DEPTHS[dset](r[0]) and pmin - 1e-9 <= r[2] <= pmax + 1e-9]
    pts = {k: np.array([r[i] for r in sel], float) for i, k in enumerate(("L", "d", "p", "lk", "W"))}
    n, nfree = len(sel), len(grids)
    best = None
    for I in DEGS:
        k = (I + 1) * (J + 1) + nfree + 1
        if k > n - 5:
            continue
        prof, prev = [], None
        for pc in PCS:
            f = lambda v: chi2(pts, I, J, pc, *sta(v))
            x0 = min(list(itertools.product(*grids)) + ([prev] if prev is not None else []), key=f)
            r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
            prof.append((r.fun, *r.x)); prev = tuple(r.x)
        prof = np.array(prof); i = int(np.argmin(prof[:, 0]))
        bic = prof[i, 0] + k * np.log(n)
        if best is None or bic < best["bic"]:
            best = dict(bic=bic, I=I, pc=PCS[i], v=prof[i, 1:], chi2=prof[i, 0], dof=n - k, prof=prof[:, 0])
    # seed bootstrap at the chosen degree
    rng = np.random.default_rng(0); bpc = []
    for _ in range(NBOOT):
        lk = np.array([np.log(np.median(rng.choice(r[5], len(r[5])))) - np.log(2 * r[0] ** 2 - 2 * r[0] + 1) for r in sel])
        clip = lambda q: min(max(q, PCS[0]), PCS[-1])
        f = lambda v: chi2(pts, best["I"], J, clip(v[0]), *sta(v[1:]), lk=lk)
        r = minimize(f, [best["pc"], *best["v"]], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
        bpc.append(clip(r.x[0]))
    best.update(fit=fit, dset=dset, pmin=pmin, pmax=pmax, n=n, lo=np.percentile(bpc, 16), hi=np.percentile(bpc, 84))
    print(f"{fit:12s} {dset} [{pmin:.3f}, {pmax:.3f}] n={n:3d} I={best['I']} p_c={best['pc']:.4f} "
          f"[{best['lo']:.4f}, {best['hi']:.4f}] chi2/dof={best['chi2'] / best['dof']:.2f}", flush=True)
    return best


if __name__ == "__main__":
    PK = os.path.join(HERE, "data/collapse_pc_windows.pkl")
    done = pickle.load(open(PK, "rb")) if os.path.exists(PK) else []          # windows already fitted are skipped
    have = {(r["fit"], r["dset"], r["pmin"], r["pmax"]) for r in done}
    jobs = [(f, d, a, b) for f in FITS for d in DEPTHS for a in PMINS for b in PMAXS if (f, d, a, b) not in have]
    print(f"{len(have)} windows done, {len(jobs)} to fit", flush=True)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(task, jobs))
    pickle.dump(done + res, open(PK, "wb"))
    print("saved")
