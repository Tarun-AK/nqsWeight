"""Two figures (fixed, hyper), three panels each: chi^2/dof vs the p_c assumed in the fit at L = 10 and at L = 6-10, and the L = 10 collapse at
its best p_c (all p plotted; black curve = fitted F over the fit window).
Fits:  fixed = nu = 1.5, alpha = 1.35 fixed;  hyper_nu1.5 = nu = 1.5, alpha = 2 - 1/nu = 4/3 fixed.  Free: a only.
Run one fit:  python3 plot_collapse_alpha.py hyper_nu1.5  (no argument = all).
Fit range: p = 0.03-0.13 for every fit.
Collapse and chi^2 as in robust_pc_windows.py:  log(KL/N) + a*alpha*log(d) = P(x1, u),  x1 = (p - p_c) d^(a/nu),
u = log(d^a / L), N = 2L^2 - 2L + 1, layers 3-7 at L = 10 and 4-6 at L = 6, 8.  Chebyshev degree I = 4 in x1 (fixed),
degree 2 in u for L = 6-10.  No caps on nu or a.  Results cached in data/collapse_alpha_p0.03-0.13_deg4.pkl
(delete it to refit)."""
import itertools, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.cm import ScalarMappable
import robust_pc_windows as R

NU, AL = 1.5, 1.35
# RAW_LAYERS=1: the depth variable is the number of masked convolutions, 2 l + 2 for l residual blocks (as in the
# paper), instead of the number of blocks l. Separate cache and output files (suffix _raw).
RAW = os.environ.get("RAW_LAYERS") == "1"
DEPTH = (lambda l: 2 * l + 2) if RAW else (lambda l: l)
PCS = np.round(np.arange(0.03, 0.1501, 0.0025), 4)
DEGS = tuple(int(v) for v in os.environ.get("DEGS", "4").split(","))   # fixed Chebyshev degree in x1 (degrees 3-12 give best p_c 0.100-0.110 at L = 10, 0.108-0.120 at L = 6-10)
HERE = os.path.dirname(os.path.abspath(__file__))
PK = os.path.join(HERE, "data/collapse_alpha_p0.03-0.13_deg{}{}.pkl").format("-".join(map(str, DEGS)), "_raw" if RAW else "")
IMG = os.path.join(HERE, "../images/revision_c1/collapse_alpha_{}") + ("_raw" if RAW else "") + ".png"
lin = lambda lo, hi, n: np.linspace(lo, hi, n)
MODES = {  # name: (v -> (s = a/nu, t = a*alpha, a), seed grids, parameter names)
    "fixed": (lambda v: (v[0] / NU, v[0] * AL, v[0]), [lin(0.05, 3, 60)], ("a",)),
    "hyper_nu1.5": (lambda v: (v[0] / NU, v[0] * (2 - 1 / NU), v[0]), [lin(0.05, 3, 60)], ("a",)),
}
WINDOWS = {"fit": (0.03, 0.13)}
DATA = {"L10": ((10,), 0), "L6-10": ((6, 8, 10), 2)}


def points(Ls, pmin, pmax):
    sel = [r for r in R.rows() if r[0] in Ls and r[1] in R.DEPTHS["3-7"](r[0]) and pmin - 1e-9 <= r[2] <= pmax + 1e-9]
    pts = {k: np.array([r[i] for r in sel], float) for i, k in enumerate(("L", "d", "p", "lk", "W"))}
    pts["d"] = DEPTH(pts["d"])
    return pts


def safe(f):
    def g(v):
        with np.errstate(all="ignore"):
            try:
                c = f(v)
            except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
                return 1e30
        return c if np.isfinite(c) else 1e30
    return g


def task(args):
    mode, window, data = args
    sta, grids, _ = MODES[mode]; Ls, J = DATA[data]; pts = points(Ls, *WINDOWS[window])
    n, nfree = len(pts["p"]), len(grids)
    best = None
    for I in DEGS:
        k = (I + 1) * (J + 1) + nfree + 1
        if k > n - 5:
            continue
        prof, prev = [], None
        for pc in PCS:
            f = safe(lambda v: R.chi2(pts, I, J, pc, *sta(v)))
            x0 = min(list(itertools.product(*grids)) + ([prev] if prev is not None else []), key=f)
            r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
            prof.append((r.fun, *r.x)); prev = tuple(r.x)
        prof = np.array(prof); i = int(np.argmin(prof[:, 0])); bic = prof[i, 0] + k * np.log(n)
        if best is None or bic < best["bic"]:
            best = dict(bic=bic, I=I, J=J, prof=prof, dof=n - k, n=n, i=i)
    b = best; v = b["prof"][b["i"], 1:]
    print(f"{mode:5s} {window:4s} {data:5s} n={b['n']} I={b['I']} best p_c={PCS[b['i']]:.4f} params {np.round(v, 3).tolist()} "
          f"chi2/dof={b['prof'][b['i'], 0] / b['dof']:.2f}  (at 0.110: {b['prof'][np.argmin(abs(PCS - 0.11)), 0] / b['dof']:.2f})", flush=True)
    return (mode, window, data), best


def collapse(ax, mode, window, b):
    """L = 10 collapse at the L = 10 best fit; returns (p_c, params)"""
    sta, _, names = MODES[mode]
    pc, v = PCS[b["i"]], b["prof"][b["i"], 1:]; s, t, a = sta(v)
    pts = points((10,), *WINDOWS[window])
    x = (pts["p"] - pc) * pts["d"] ** s; lo, hi = x.min(), x.max()
    T = np.polynomial.chebyshev.chebvander(2 * (x - lo) / (hi - lo) - 1, b["I"])
    c, *_ = np.linalg.lstsq(T * pts["W"][:, None], (pts["lk"] + t * np.log(pts["d"])) * pts["W"], rcond=None)
    xx = np.linspace(lo, hi, 300)
    F = np.exp(np.polynomial.chebyshev.chebvander(2 * (xx - lo) / (hi - lo) - 1, b["I"]) @ c)
    N = 2 * 10 ** 2 - 2 * 10 + 1
    cmap, norm = plt.cm.viridis, BoundaryNorm(np.arange(2.5, 8.5), plt.cm.viridis.N)
    for l in (3, 4, 5, 6, 7):
        dat = R.load(10, l); p = np.array(sorted(dat)); k = np.array([np.median(dat[q]) for q in p])
        ax.scatter((p - pc) * DEPTH(l) ** s, k * DEPTH(l) ** t, color=cmap(norm(l)), edgecolor="black", linewidth=0.45 * K, s=10 * K ** 2,
                   zorder=3)
    ax.plot(xx, N * F, color="black", lw=0.9 * K, zorder=4)   # drawn over the markers so the fitted F stays visible
    return cmap, norm, pc, dict(zip(names, v))


if __name__ == "__main__":
    run = sys.argv[1:] or list(MODES)
    res = pickle.load(open(PK, "rb")) if os.path.exists(PK) else {}
    jobs = [(m, w, d) for m in run for w in WINDOWS for d in DATA if (m, w, d) not in res]
    if jobs:
        with ProcessPoolExecutor(8) as ex:
            res.update(dict(ex.map(task, jobs)))
        pickle.dump(res, open(PK, "wb"))
    plt.style.use(os.path.expanduser("~/plotStyle.mplstyle"))
    # drawn K times larger than it prints and scaled down in the tex, like plot_slides.py and the older appendix
    # figures, so the fonts are the large-design Computer Modern of ~/plotStyle.mplstyle. Sizes below are print inches.
    K = 2.9
    W, H = 7.0, 1.55                                   # inches
    ML, MB, MT, YL, GAP, CB = 0.52, 0.38, 0.07, 0.36, 0.80, 0.50   # left, bottom, top, y-label offset, axes spacing, colorbar room
    w = (W - ML - 2 * GAP - CB) / 3
    zero = lambda v, _: "0" if abs(v) < 1e-12 else f"${v:g}$"   # math mode gives a true minus sign
    for mode in run:
        for window in ("fit",):
            fig = plt.figure(figsize=(W * K, H * K))
            axs = [fig.add_axes([(ML + k * (w + GAP)) / W, MB / H, w / W, 1 - (MB + MT) / H]) for k in range(3)]
            for ax, (data, lab) in zip(axs[:2], (("L10", "$L = 10$"), ("L6-10", "$L = 6$–$10$"))):
                b = res[(mode, window, data)]; pr = b["prof"]; v = pr[b["i"], 1:]
                ax.scatter(PCS, pr[:, 0] / b["dof"], color=plt.cm.viridis(0.05), edgecolor="black", linewidth=0.45 * K, s=7 * K ** 2, zorder=3)
                ax.axvline(0.1092, color="black", ls=":", lw=0.8 * K)
                ax.set_xlabel(r"$p$"); ax.set_ylabel(r"$\chi^2/\mathrm{dof}$")
                ax.set_xticks([0.04, 0.08, 0.12]); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
                ax.ticklabel_format(axis="y", useOffset=False)
                y = pr[:, 0] / b["dof"]
                if np.ptp(y) < 1e-3 * y.min(): ax.set_ylim(0.9 * y.min(), 1.1 * y.min())   # flat profile
            cmap, norm, pc, par = collapse(axs[2], mode, window, res[(mode, window, "L10")])
            ax = axs[2]
            ax.set_xlabel(r"$(p - p_c)\,N_{\mathrm{layers}}^{a/\nu}$")
            ax.set_ylabel(r"$D_{\mathrm{KL}}\,N_{\mathrm{layers}}^{a\alpha}$")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(zero))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(zero))
            for a_ in axs:
                a_.yaxis.set_label_coords(-YL / w, 0.5)
            cax = fig.add_axes([(ML + 2 * (w + GAP) + w + 0.07) / W, MB / H, 0.07 / W, 1 - (MB + MT) / H])
            cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=(3, 4, 5, 6, 7))
            cb.set_ticklabels([str(DEPTH(l)) for l in (3, 4, 5, 6, 7)])
            cb.set_label(r"$N_{\mathrm{layers}}$", labelpad=2 * K); cb.outline.set_linewidth(0.6 * K)
            cax.tick_params(which="both", direction="out", length=2 * K, width=0.6 * K, labelsize=plt.rcParams["ytick.labelsize"], pad=1.5 * K, right=True, left=False)
            cax.minorticks_off()
            out = IMG.format(mode); fig.savefig(out, dpi=400 / K); fig.savefig(out[:-4] + ".pdf"); plt.close(fig); print(out)
