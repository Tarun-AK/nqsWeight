"""Fig. 3 remade from the recovered per-seed metrics of the original runs (data/fig3_recovered.json, from
recover_fig3.py): toric-code vertex syndromes on a 7x7 lattice, residual CNN with 4, 6, 8 layers, 5 seeds.
    python3 plot_fig3.py median   -> median over seeds, error bars = robust standard error of the median (robust_se.py)
    python3 plot_fig3.py mean     -> mean over seeds, no error bars (reproduces the published figure)
Same print-size styling as Fig. 4 (plot_slides.py): drawn K times larger with ~/plotStyle.mplstyle fonts, 0.48 textwidth.
Writes images/revision_c1/slides/fig3_{KL,parity}_<rule>.{pdf,png}.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robust_se import median_se

RULE = sys.argv[1] if len(sys.argv) > 1 else "median"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../images/revision_c1/slides/fig3_{}_" + RULE)
plt.style.use(os.path.expanduser("~/plotStyle.mplstyle"))
K, W, H = 2.9, 3.36, 2.35
ML, MB, MR, MT, YL = 0.52, 0.38, 0.07, 0.07, 0.36
d = json.load(open(os.path.join(HERE, "data/fig3_recovered.json")))
ps = [q for q in sorted(d["1"], key=float) if float(q) > 0]          # the published figure starts at p = 0.01
rng = np.random.default_rng(0)
agg = np.median if RULE == "median" else np.mean

for metric, ylabel, loc in (("kl", r"$D_{KL}(p||p_\theta)$", "upper left"),
                            ("parity", r"$\langle \prod_{i} \sigma_i \rangle_{p_\theta}$", "upper right")):
    fig = plt.figure(figsize=(W * K, H * K))
    ax = fig.add_axes([ML / W, MB / H, 1 - (ML + MR) / W, 1 - (MB + MT) / H])
    for nl, c, mk in zip(("1", "2", "3"), plt.cm.viridis(np.linspace(0.05, 0.85, 3)), ("o", "^", "D")):
        p = np.array([float(q) for q in ps]); v = np.array([d[nl][q][metric] for q in ps])     # [P, seeds]
        y = agg(v, 1)
        if RULE == "median":                          # robust standard error of the median (robust_se.py)
            y, se = median_se(v, 1)
            ax.errorbar(p, y, yerr=se, fmt="none", ecolor=c, elinewidth=0.6 * K, capsize=0, zorder=2)
        ax.scatter(p, y, color=c, marker=mk, edgecolor="black", linewidths=0.45 * K, s=13 * K ** 2,
                   label=f"{2 * int(nl) + 2} layers", zorder=3)
    ax.axvline(0.109, color="black", ls=":", lw=0.8 * K, label=r"$p_c = 0.109$", zorder=2)
    ax.set_xlabel(r"$p_{err}$"); ax.set_ylabel(ylabel)
    ax.yaxis.set_label_coords(-YL / (W - ML - MR), 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.legend(loc=loc, handletextpad=0.2, borderpad=0.3, labelspacing=0.25, borderaxespad=0.3, handlelength=1.0,
              framealpha=0.9, edgecolor="0.7", fancybox=False)
    o = OUT.format(metric); fig.savefig(o + ".png", dpi=400 / K); fig.savefig(o + ".pdf"); plt.close(fig)
    print("wrote", o)
