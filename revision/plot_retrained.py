"""Figs. 5-7 from the retrained runs (opt/retrain_old.py, 20 seeds per p, evaluated by opt/eval_retrained.py into
data/retrained_kl.json): median over seeds, error bars = robust standard error of the median (robust_se.py), one colour
and one marker shape per series. Medians above the plotted range are drawn as arrows at the top edge.
    python3 plot_retrained.py fig5 | fig6 | fig7
Writes images/revision_c1/slides/<fig>_<panel>_retrained.{pdf,png}.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from robust_se import median_se

OUT = os.path.join(HERE, "../images/revision_c1/slides/{}_retrained")
plt.style.use(os.path.expanduser("~/plotStyle.mplstyle"))
K, W, H = 2.9, 3.36, 2.35
ML, MB, MR, MT, YL = 0.52, 0.38, 0.07, 0.07, 0.36
KL = r"$D_{KL}(p||p_\theta)$"
D = json.load(open(os.path.join(HERE, "data/retrained_kl.json")))


def series(tag, pmin=None):
    """x and [P, seeds] KL for one retrained run; parts of a split run are merged"""
    parts = [k for k in D if k == tag or (k.startswith(tag.replace("_step", "_part")[:len(tag.split("_step")[0])] + "_part")
                                         and k.endswith("_step" + tag.split("_step")[1]))]
    d = {}
    for k in parts: d.update(D[k])
    keys = sorted((q for q in d if pmin is None or float(q) >= pmin), key=float)
    return np.array([float(q) for q in keys]), np.array([d[q] for q in keys])


def panel(name, ser, xlabel, pc, pclabel, ytop, legend_loc="upper right", ybottom=0.0):
    fig = plt.figure(figsize=(W * K, H * K))
    ax = fig.add_axes([ML / W, MB / H, 1 - (ML + MR) / W, 1 - (MB + MT) / H])
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(ser))) if len(ser) > 1 else [plt.cm.viridis(0.05)]
    for (lab, x, v), c, mk in zip(ser, cols, ("o", "^", "D", "v", "p", "h")):
        y, se = median_se(v, 1)
        off = y > ytop
        ax.errorbar(x[~off], y[~off], yerr=se[~off], fmt="none", ecolor=c, elinewidth=0.6 * K, capsize=0, zorder=2)
        ax.scatter(x[~off], y[~off], color=c, marker=mk, edgecolor="black", linewidths=0.45 * K, s=13 * K ** 2,
                   label=lab, zorder=3)
        ax.scatter(x[off], np.full(off.sum(), ytop), marker=10, color=c, edgecolor="black", linewidths=0.45 * K,
                   s=10 * K ** 2, zorder=4, clip_on=False)
        print(name, lab, "seeds", v.shape[1], "off-scale medians at", x[off].round(3).tolist(),
              "max s.e. on scale", round(float(se[~off].max()), 3))
    ax.axvline(pc, color="black", ls=":", lw=0.8 * K, label=pclabel, zorder=1)
    ax.set_ylim(ybottom, ytop); ax.set_xlabel(xlabel); ax.set_ylabel(KL)
    ax.yaxis.set_label_coords(-YL / (W - ML - MR), 0.5)
    ax.legend(loc=legend_loc, handletextpad=0.2, borderpad=0.3, labelspacing=0.25, borderaxespad=0.3,
              handlelength=1.0, framealpha=0.9, edgecolor="0.7", fancybox=False)
    o = OUT.format(name); fig.savefig(o + ".png", dpi=400 / K); fig.savefig(o + ".pdf"); plt.close(fig)


which = sys.argv[1] if len(sys.argv) > 1 else "fig5"
if which == "fig5":
    panel("fig5_kl", [("RNN, 400k steps", *series("ghz_lstm_step400000"))], r"$p_{err}$", 0.5, r"$p_c = 0.5$", 1.5,
          legend_loc="lower center")
elif which == "fig6":
    panel("fig6_kl", [(lab, *series(f"ising_lstm_step{s}")) for s, lab in ((50000, "50k"), (150000, "150k"), (400000, "400k"))],
          r"$h$", 1.0, r"$h_c = 1$", 0.8, ybottom=-0.03)
    panel("fig6_mpdo", [("RNN (initialized to parity)", *series("ising_mpdo_step400000"))], r"$h$", 1.0, r"$h_c = 1$", 0.8,
          legend_loc="upper left", ybottom=-0.03)
elif which == "fig7":
    panel("fig7_kl", [("Transformer", *series("toric_tf_step400000", 0.01)), ("RNN", *series("toric_lstm_step400000", 0.01))],
          r"$p_{err}$", 0.109, r"$p_c = 0.109$", 2.0, legend_loc="lower right")
    panel("fig7_mpdo", [("RNN (initialized to parity)", *series("toric_mpdo_step400000", 0.01))], r"$p_{err}$", 0.109,
          r"$p_c = 0.109$", 5.0)
