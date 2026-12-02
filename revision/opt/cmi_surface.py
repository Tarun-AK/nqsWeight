"""Exact conditional mutual information I(A:C|B) of the mixed-sector surface-code distribution (toricopenpquv3),
estimated on the 100k stored test samples at one (L, p):

    I(A:C|B) = E_{s~p} [ log p(s_ABC) + log p(s_B) - log p(s_AB) - log p(s_BC) ]

Lattice (same as dataGeneration/obcLoopNoLogicalV3.py and tn_fixed.py): vertex grid of L columns (x = 0..L-1) by
L-1 rows (y = 0..L-2). Left/right smooth (boundary horizontals fixed to 0, not measured), top/bottom rough (dangling
verticals measured). Measured edges, 2L^2 - 2L + 1 of them:
  h[x, y]  horizontal between vertex columns x-1 and x, x = 1..L-1, y = 0..L-2
  v[x, ye] vertical in column x, ye = 0..L-1 (ye = 0 top dangling, ye = L-1 bottom dangling, else between rows ye-1, ye)
p(s) = 2^-(L^2-L+1) sum_{c closed} prod_e w(s_e, c_e), w = 1-p if s_e = c_e else p. The marginal on an edge set R is the
same sum with w -> 1 on every edge outside R (summing an edge's observed bit gives 1 for either c). Contracted exactly,
vertex by vertex; the state is the c values of the L-1 horizontal legs plus the current vertical leg, sums are all
positive (no cancellation).

Regions come from a vertex labelling A/B/C. Edge rule: an edge touching an A vertex is in A (B if its other end is C,
which only happens with an empty B ring), else an edge touching a B vertex is in B, else C (dangling edges follow their
vertex). With greedy_c (strip_std only) a B-C edge goes to C instead, so A and C are mirror images. Either way no vertex
touches both an A edge and a C edge (asserted), which makes I = 0 at p = 0 exactly.
Geometries (default run: strip and the annulus variants; strip_std only with --geoms strip_std):
  strip_std : the standard strip. A = vertex column 0, C = vertex column L-1 (the two smooth edges), B = the L-2 columns
            between, so only B grows with L: r = 2, 4, 6, 8 at L = 4, 6, 8, 10. A and C have 2L-1 edges each.
  strip   : A = vertex columns 0-1 (at the left smooth edge), B = next r columns, C = the remaining r columns;
            r = (L-2)/2, i.e. r = 1, 2, 3, 4 at L = 4, 6, 8, 10. A, B, C run top to bottom.
  annulus : A = the 2x1 vertex block at the centre (7 edges: its internal edge and the 6 leaving it), B = vertices at
            Chebyshev distance 1..r from the block, C = the rest. Variants ann_r{r} with C width c = (L-2)/2 - r >= 1.

Usage: python cmi_surface.py L P OUT_JSON [--root ROOT] [--n N] [--geoms strip_std]
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

A, B, C = 0, 1, 2


def load(root, L, p, n):
    raw = pd.read_csv(f"{root}/testdata/toricopenpquv3/d=2/measurements_L={L}_p={p}.csv", delimiter=" ",
                      header=None, nrows=n).dropna(axis=1, how="all").to_numpy()
    lp = np.log(pd.read_csv(f"{root}/testdata/toricopenpquv3/d=2/ps_L={L}_p={p}.csv", header=None,
                            nrows=n).to_numpy().ravel())
    r = raw.reshape(len(raw), 2, L, L) == -1                # same slot layout as eval100k.group/reorder
    b0, b1 = r[:, 0], r[:, 1]                               # [N, vi, vj]: i=0 bond, i=1 bond
    assert not b0[:, :, 0].any() and not b0[:, L - 1].any(), "slots fixed to 0 are set"
    return b0[:, :L - 1, 1:], b1, lp                        # sh [N, x_edge-1, y], sv [N, x, ye], stored log p


def log_marg(sh, sv, mh, mv, p):
    """log p(s_R) for the edge set R given by masks mh [L-1, L-1] (h[x_edge-1, y]) and mv [L, L]; returns [N]."""
    N, L = sv.shape[0], sv.shape[1]
    Ly, D = L - 1, 2 ** (L - 1)
    q = np.array([1.0 - p, p])
    WH = np.where(mh[None, ..., None], np.stack([q[sh.astype(int)], q[1 - sh.astype(int)]], -1), 1.0)  # [N,L-1,Ly,2]
    WV = np.where(mv[None, ..., None], np.stack([q[sv.astype(int)], q[1 - sv.astype(int)]], -1), 1.0)  # [N,L,L,2]
    psi = np.zeros((N, D)); psi[:, 0] = 1.0
    logs = np.zeros(N)
    for x in range(L):
        if x > 0:                                           # horizontals entering column x (x_edge = x)
            for y in range(Ly):
                t = psi.reshape(N, 2 ** (Ly - 1 - y), 2, 2 ** y)
                t *= WH[:, x - 1, y][:, None, :, None]
        psi = psi[:, :, None] * WV[:, x, 0][:, None, :]     # top dangling vertical, state [N, D, 2]
        for y in range(Ly):                                 # vertex (x, y): v' = v ^ b ^ b'
            t = psi.reshape(N, 2 ** (Ly - 1 - y), 2, 2 ** y, 2)
            se = t[:, :, 0, :, 0] + t[:, :, 1, :, 1]
            so = t[:, :, 0, :, 1] + t[:, :, 1, :, 0]
            w = WV[:, x, y + 1][:, None, None, :]           # south vertical (ye = y+1; bottom dangling at y = Ly-1)
            new = np.empty_like(t)
            new[:, :, 0, :, 0] = se * w[..., 0]
            new[:, :, 1, :, 1] = se * w[..., 1]
            new[:, :, 0, :, 1] = so * w[..., 1]
            new[:, :, 1, :, 0] = so * w[..., 0]
            psi = new.reshape(N, D, 2)
        psi = psi.sum(-1)                                   # bottom dangling edge is free
        m = psi.max(1); psi /= m[:, None]; logs += np.log(m)
    return logs + np.log(psi[:, 0]) - (L * L - L + 1) * np.log(2.0)   # right boundary horizontals forced 0


def edge_regions(lab, greedy_c=False):
    """vertex labels lab [L, L-1] -> edge labels (rh [L-1, L-1], rv [L, L])"""
    L = lab.shape[0]

    def rule(a, b):
        lo, hi = min(a, b), max(a, b)
        if lo == A and hi == C:
            return B
        if greedy_c and lo == B and hi == C:
            return C
        return lo
    rh = np.array([[rule(lab[xe - 1, y], lab[xe, y]) for y in range(L - 1)] for xe in range(1, L)])
    rv = np.array([[lab[x, 0] if ye == 0 else lab[x, L - 2] if ye == L - 1 else rule(lab[x, ye - 1], lab[x, ye])
                    for ye in range(L)] for x in range(L)])
    # check: no vertex touches both an A edge and a C edge
    for x in range(L):
        for y in range(L - 1):
            t = {rv[x, y], rv[x, y + 1]} | ({rh[x - 1, y]} if x > 0 else set()) | ({rh[x, y]} if x < L - 1 else set())
            assert not (A in t and C in t), (x, y)
    return rh, rv


def geometries(L):
    g = {}
    r = (L - 2) // 2
    lab = np.full((L, L - 1), C); lab[:2] = A; lab[2:2 + r] = B
    g["strip"] = dict(lab=lab, r=r, c=L - 2 - r)
    lab = np.full((L, L - 1), B); lab[0] = A; lab[L - 1] = C
    g["strip_std"] = dict(lab=lab, r=L - 2, c=1, greedy_c=True)
    x0, y0 = L // 2 - 1, (L - 2) // 2
    X, Y = np.meshgrid(np.arange(L), np.arange(L - 1), indexing="ij")
    d = np.maximum(np.maximum(x0 - X, X - x0 - 1).clip(0), np.abs(Y - y0))
    for r in range(1, (L - 2) // 2):
        lab = np.where(d == 0, A, np.where(d <= r, B, C))
        g[f"ann_r{r}"] = dict(lab=lab, r=r, c=(L - 2) // 2 - r)
    return g


def masks(rh, rv, keep):
    return np.isin(rh, keep), np.isin(rv, keep)


def run(sh, sv, p, L, batch=10000, names=None):
    geo = {k: v for k, v in geometries(L).items() if (k in names if names else k != "strip_std")}
    full = np.concatenate([log_marg(sh[i:i + batch], sv[i:i + batch], np.ones((L - 1, L - 1), bool),
                                    np.ones((L, L), bool), p) for i in range(0, len(sv), batch)])
    out = {}
    for name, gm in geo.items():
        rh, rv = edge_regions(gm["lab"], gm.get("greedy_c", False))
        terms = {}
        for key, keep in (("AB", [A, B]), ("BC", [B, C]), ("B", [B])):
            mh, mv = masks(rh, rv, keep)
            terms[key] = np.concatenate([log_marg(sh[i:i + batch], sv[i:i + batch], mh, mv, p)
                                         for i in range(0, len(sv), batch)])
        f = full + terms["B"] - terms["AB"] - terms["BC"]
        out[name] = dict(r=gm["r"], c=gm["c"], cmi=float(f.mean()), se=float(f.std(ddof=1) / np.sqrt(len(f))),
                         n_edges={k: int(np.isin(rh, [k]).sum() + np.isin(rv, [k]).sum()) for k in (A, B, C)},
                         mean_log={k: float(v.mean()) for k, v in terms.items()})
    return full, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int); ap.add_argument("P"); ap.add_argument("out")
    ap.add_argument("--root", default=os.path.expanduser("~/nqsWeight"))
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--geoms", default="", help="comma list of geometry names; default = strip and annulus variants")
    a = ap.parse_args()
    t0 = time.time()
    sh, sv, lp = load(a.root, a.L, a.P, a.n)
    full, out = run(sh, sv, float(a.P), a.L, names=[g for g in a.geoms.split(",") if g])
    ok = np.isfinite(lp)
    res = dict(L=a.L, p=float(a.P), n=len(sv), mean_log_p=float(full.mean()),
               check_vs_stored=float(np.abs(full[ok] - lp[ok]).max()), geometries=out, seconds=time.time() - t0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "geometries"}),
          {k: (round(v["cmi"], 5), round(v["se"], 5)) for k, v in out.items()})
