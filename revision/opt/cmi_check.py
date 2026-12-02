"""Checks cmi_surface.log_marg against brute force (explicit sum over every closed loop configuration c).
1. random s and random edge masks at L = 3, 4: log p(s_R) agrees; empty mask gives 0.
2. L = 3: exact CMI by enumerating all 2^13 s, brute force vs contraction; I = 0 at p -> 0 for the strip.
3. full log p on stored test samples (local L = 4, 6, 8) agrees with the stored ps_ files."""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmi_surface import log_marg, load, geometries, edge_regions, masks, A, B, C


def incidence(L):
    nh, nv = (L - 1) ** 2, L * L
    eh = lambda xe, y: (xe - 1) * (L - 1) + y                 # h[xe, y], xe = 1..L-1
    ev = lambda x, ye: nh + x * L + ye
    M = np.zeros((L * (L - 1), nh + nv), np.uint8)
    for x in range(L):
        for y in range(L - 1):
            k = x * (L - 1) + y
            if x >= 1: M[k, eh(x, y)] = 1
            if x <= L - 2: M[k, eh(x + 1, y)] = 1
            M[k, ev(x, y)] = 1; M[k, ev(x, y + 1)] = 1
    return M


def kernel_gf2(M):
    M = M.copy() % 2; rows, cols = M.shape; piv = []; r = 0
    for c in range(cols):
        k = next((i for i in range(r, rows) if M[i, c]), None)
        if k is None: continue
        M[[r, k]] = M[[k, r]]
        for i in range(rows):
            if i != r and M[i, c]: M[i] ^= M[r]
        piv.append(c); r += 1
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(cols, np.uint8); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = M[i, f]
        basis.append(v)
    return np.array(basis)


def closed_configs(L):
    K = kernel_gf2(incidence(L))
    coeff = np.array(list(itertools.product([0, 1], repeat=len(K))), np.uint8)
    cs = (coeff @ K) % 2
    assert not ((incidence(L) @ cs.T) % 2).any()
    return cs


def brute_log_marg(s, m, cs, p, L):
    d = (s[:, None, :] != cs[None]) & m[None, None, :]          # mismatches inside R
    k = d.sum(-1); n = m.sum()
    w = (p ** k) * ((1 - p) ** (n - k))
    return np.log(w.sum(1)) - (L * L - L + 1) * np.log(2.0)


def split(s, L):
    nh = (L - 1) ** 2
    return s[:, :nh].reshape(-1, L - 1, L - 1).astype(bool), s[:, nh:].reshape(-1, L, L).astype(bool)


rng = np.random.default_rng(0)
for L in (3, 4):
    cs = closed_configs(L); E = cs.shape[1]
    assert len(cs) == 2 ** (L * L - L + 1)
    s = rng.integers(0, 2, (300, E)).astype(np.uint8)
    sh, sv = split(s, L)
    worst = 0.0
    for p in (0.01, 0.07, 0.11, 0.19):
        for t in range(6):
            m = rng.random(E) < (0.0 if t == 0 else 1.0 if t == 1 else rng.random())
            mh, mv = m[:(L - 1) ** 2].reshape(L - 1, L - 1), m[(L - 1) ** 2:].reshape(L, L)
            a = log_marg(sh, sv, mh, mv, p); b = brute_log_marg(s, m, cs, p, L)
            if t == 0: assert np.abs(a).max() < 1e-12, "empty mask must give log 1"
            worst = max(worst, np.abs(a - b).max())
    print(f"1. L={L}: {len(cs)} closed configs, max |log_marg - brute| over random s and masks = {worst:.2e}")

L = 3
cs = closed_configs(L); E = cs.shape[1]
allS = np.array(list(itertools.product([0, 1], repeat=E)), np.uint8)
sh, sv = split(allS, L)
rh, rv = edge_regions(geometries(L)["strip"]["lab"])
reg = np.concatenate([rh.ravel(), rv.ravel()])
for p in (1e-9, 0.05, 0.11, 0.3):
    full_b = brute_log_marg(allS, np.ones(E, bool), cs, p, L); w = np.exp(full_b)
    I_b = sum(sg * (w * brute_log_marg(allS, np.isin(reg, keep), cs, p, L)).sum()
              for sg, keep in ((1, [A, B, C]), (1, [B]), (-1, [A, B]), (-1, [B, C])))
    I_c = sum(sg * (w * log_marg(sh, sv, *masks(rh, rv, keep), p)).sum()
              for sg, keep in ((1, [A, B, C]), (1, [B]), (-1, [A, B]), (-1, [B, C])))
    print(f"2. L=3 strip p={p:g}: sum p = {w.sum():.12f}  I brute {I_b:.3e}  I contraction {I_c:.3e}")

R = os.environ.get("NQS_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))   # repository root
for L in (4, 6, 8):
    for p in ("0.050", "0.100"):
        if not os.path.exists(f"{R}/testdata/toricopenpquv3/d=2/ps_L={L}_p={p}.csv"): continue
        sh, sv, lp = load(R, L, p, 2000)
        full = log_marg(sh, sv, np.ones((L - 1, L - 1), bool), np.ones((L, L), bool), float(p))
        print(f"3. L={L} p={p}: max |log p - stored| = {np.abs(full - lp).max():.2e}")
