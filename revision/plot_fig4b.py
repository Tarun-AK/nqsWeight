"""Fig. 4b (bottom panel) remade from the recovered per-copy KLs of the original vanilla 3-layer CNN runs
(data/fig4b_recovered.json, from recover_fig4b.py). Delta S = median over the 10 copies of D_KL(rho_p||rho_theta)
minus the median of D_KL(sigma_p||rho_theta), the convention of the rest of the paper (the published panel used means,
which differ by at most a few hundredths). Error bars: standard error from resampling the seeds of each target. Same print-size styling as the top panel (plot_slides.py, fig4_KL): drawn K times larger with
~/plotStyle.mplstyle fonts, 0.48 \\textwidth wide.
Writes images/revision_c1/slides/fig4_dS_vanilla.{pdf,png}.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robust_se import diff_se

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../images/revision_c1/slides/fig4_dS_vanilla")
plt.style.use(os.path.expanduser("~/plotStyle.mplstyle"))
K = 2.9
W, H = 3.36, 2.35
ML, MB, MR, MT, YL = 0.52, 0.38, 0.07, 0.07, 0.36

d = json.load(open(os.path.join(HERE, "data/fig4b_recovered.json")))
fig = plt.figure(figsize=(W * K, H * K))
ax = fig.add_axes([ML / W, MB / H, 1 - (ML + MR) / W, 1 - (MB + MT) / H])
cols = plt.cm.viridis(np.linspace(0.05, 0.85, 3))
for L, c, mk in zip((4, 6, 8), cols, ("o", "^", "D")):
    ps = sorted(d["ToricOpenPQV3"][str(L)], key=float)
    p = np.array([float(q) for q in ps])
    a = np.array([d["ToricOpenPQUV3"][str(L)][q] for q in ps])      # sigma_p, [P, 10]
    b = np.array([d["ToricOpenPQV3"][str(L)][q] for q in ps])       # rho_p
    ds = np.median(b, 1) - np.median(a, 1)          # median first, then difference, as in the rest of the paper
    ds, se = diff_se(b, a, 1)                         # robust standard errors of the two medians, in quadrature
    ax.errorbar(p, ds, yerr=se, fmt="none", ecolor=c, elinewidth=0.6 * K, capsize=0, zorder=2)
    ax.scatter(p, ds, color=c, marker=mk, edgecolor="black", linewidths=0.45 * K, s=13 * K ** 2, label=f"L={L}", zorder=3)
    print(f"L={L}: median s.e. {np.median(se):.3f}")
ax.axvline(0.109, color="black", ls=":", lw=0.8 * K, label=r"$p_c = 0.109$", zorder=2)
ax.set_xlabel(r"$p_{err}$"); ax.set_ylabel(r"$\Delta S$")
ax.yaxis.set_label_coords(-YL / (W - ML - MR), 0.5)
ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
ax.legend(loc="upper right", handletextpad=0.2, borderpad=0.3, labelspacing=0.25, borderaxespad=0.3, handlelength=1.0,
          framealpha=0.9, edgecolor="0.7", fancybox=False)
fig.savefig(OUT + ".png", dpi=400 / K); fig.savefig(OUT + ".pdf"); plt.close(fig)
print("wrote", OUT)
