"""Panels for campaign_slides.tex, all with the same size, margins and style so they line up on the slides.
Every panel is a single axes drawn at its printed size in the paper (2.1 x 1.55 in or 2.6 x 1.73 in; the 3-panel height leaves room for the long "/ peak" y-label) at 400 dpi, fixed margins (no tight_layout), bare scatter, medians over seeds.
Writes to images/revision_c1/slides/.

Variable slides (KL, KL / peak, Delta S) for: L (layers 4, 15 seeds), depth (L=10, layers 3-7, 15 seeds + 35 more at p 0.040-0.085), steps (L=8, layers 4,
one 4M-step run, 5 seeds), samples (L=6, layers 4, 5 seeds), batch (same), optimizer (L=6, layers 3, 5 seeds).
Delta S = median KL(fixed) - median KL(mixed). Also: distillation (200k, 400k), Campaign 3b (wrong-sector fraction,
fixed-sector KL at 400k), Campaign 5 (accumulated S, sector preference h of the fixed-sector runs).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "../images/revision_c1/slides")
os.makedirs(OUT, exist_ok=True)
plt.style.use(os.path.expanduser("~/plotStyle.mplstyle"))
SETS = ("c1data", "c1data_s1", "c1data_s2")
KL, KLN, DS = r"$D_{KL}(\sigma_p||\rho_\theta)$", r"$D_{KL}(\sigma_p||\rho_\theta)$ / peak", r"$\Delta S$"   # main-text notation
KLF = r"$D_{KL}(\rho_p||\rho_\theta)$"
PX = r"$p_{err}$"


# Panels are drawn K times larger than they print and scaled down in the tex, the way the older appendix figures
# (e.g. Fig. 7) were made, so the fonts are the large-design Computer Modern of ~/plotStyle.mplstyle (ticks 25pt,
# labels 28pt, legend 20pt), which print at about 8.6, 9.7 and 6.9 pt. Sizes and margins below are print inches.
# Margins are fixed, so all panels of a row have the same axes box and the y-labels line up.
K = 2.9
SMALL, WIDE = (2.1, 1.55), (3.36, 2.35)               # inches: 3-panel rows (0.30\\textwidth) and 1- or 2-image rows (0.48\\textwidth, like the older appendix figures)
ML, MB, MR, MT, YL = 0.52, 0.38, 0.07, 0.07, 0.36    # left, bottom, right, top margins and y-label offset (in)


class Zero(matplotlib.ticker.ScalarFormatter):      # plain ticks with equal decimals, but a bare "0" at the origin
    def __call__(self, v, pos=None):
        return "0" if abs(v) < 1e-12 else super().__call__(v, pos)


def panel(name, series, ylabel, xlabel=PX, offset=0.0, ylim=None, ref=None, logy=False, legend=None, colors=None, size=SMALL, pc=False, yerr=None, ytop=None, inset=None):
    """series: [(label, x, y)]; one colour per series (viridis), legend inside. ref: (label, x, y) drawn as
    hollow black squares (a reference level, e.g. the mixed-sector KL reached by NLL). legend: extra legend kwargs,
    or False for no legend (panels that share a slide with one carrying the same legend)."""
    W, H = size
    fig = plt.figure(figsize=(W * K, H * K))
    ax = fig.add_axes([ML / W, MB / H, 1 - (ML + MR) / W, 1 - (MB + MT) / H])
    cols = colors if colors is not None else plt.cm.viridis(np.linspace(0.05, 0.85, len(series)))
    ms = (10 if size == SMALL else 13) * K ** 2
    MARKERS = ("o", "^", "D", "v", "p", "h")             # one shape per series, on top of one colour per series
    for k, ((lab, x, y), c) in enumerate(zip(series, cols)):
        if yerr is not None:                         # bars in the series colour, drawn under the markers
            xb = np.asarray(x) + (k - (len(series) - 1) / 2) * offset
            e = np.array(yerr[k], dtype=float)
            if ytop is not None:                     # clip bars at the top of the axis and mark them with an arrow
                over = np.asarray(y) + (e[1] if e.ndim == 2 else e) > ytop
                if e.ndim == 2: e[1] = np.where(over, ytop - np.asarray(y), e[1])
                ax.scatter(xb[over], np.full(over.sum(), ytop), marker=10, color=c, s=6 * K ** 2, linewidths=0,
                           zorder=2, clip_on=False)
            ax.errorbar(xb, y, yerr=e, fmt="none", ecolor=c, elinewidth=0.6 * K, capsize=0, zorder=2)
        ax.scatter(np.asarray(x) + (k - (len(series) - 1) / 2) * offset, y, color=c, marker=MARKERS[k % 6], edgecolor="black", linewidths=0.45 * K,
                   s=ms, label=lab, zorder=3)
    if ref:
        ax.scatter(ref[1], ref[2], marker="s", facecolor="white", edgecolor="black", linewidths=0.6 * K, s=ms + 3 * K ** 2,
                   label=ref[0], zorder=3)
    if pc:                                           # main-text style: dotted line at the threshold, in the legend
        ax.axvline(0.109, color="black", ls=":", lw=0.8 * K, label=r"$p_c = 0.109$", zorder=2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.yaxis.set_label_coords(-(YL - 0.0) / (W - ML - MR), 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(Zero())
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(Zero())
    if ylim: ax.set_ylim(*ylim)
    if ytop is not None: ax.set_ylim(top=ytop)
    if legend is not False:
        kw = dict(handletextpad=0.2, borderpad=0.3, labelspacing=0.25, borderaxespad=0.3, handlelength=1.0,
                  framealpha=0.9, edgecolor="0.7", fancybox=False)
        ax.legend(**{**kw, **(legend or {})})
    if inset: inset(ax)                              # callback drawing an inset axes
    fig.savefig(f"{OUT}/{name}.png", dpi=400 / K); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)   # pdf (vector) for the paper, png for the slides


# Every KL on the slides: the checkpoint at the run's final step (no step selection), evaluated on all 100k test
# samples (opt/eval100k.py -> runs/eval100k/<run>/kl_step<step>.json, pulled to data/eval100k/).
CL = {"c1data": "c1", "c1data_s1": "c1_s1", "c1data_s2": "c1_s2", "c1b": "c1b/pquv3_L8_l4_4M",
      "c1b_pqv3": "c1b/pqv3_L8_l4_4M", "c3": "c3/distill_L10_l4"}
def kl100(d, step):                                  # local data dir name -> (p, KL [P, S]) on 100k test samples
    head, _, tail = d.partition("/"); run = CL.get(head, head) + ("/" + tail if tail else "")
    r = json.load(open(f"{D}/eval100k/{run}/kl_step{step}.json"))
    return np.array(r["ps_list"], float), np.array(r["kl"]).reshape(len(r["ps_list"]), r["seeds"])

def best(d):                                         # final step (all these runs: 400k)
    return kl100(d, json.load(open(f"{D}/{d}/config.json"))["steps"])

def med(d):
    p, u = best(d); return p, np.median(u, 1)

def c1(ds, L, l):                                   # Campaign 1, 15 seeds pooled
    xs = [best(f"{s}/{ds}_L{L}_l{l}") for s in SETS]
    return xs[0][0], np.median(np.concatenate([x[1] for x in xs], 1), 1)

def upto(d, T):                                     # the 4M run's checkpoint at step T, median
    p, k = kl100(d, T); return p, np.median(k, 1)

def variable(name, curves, **kl_kw):
    """curves: [(label, p, KL mixed, KL fixed)] -> <name>_KL, <name>_KLnorm, <name>_dS. kl_kw: visual options of _KL."""
    panel(f"{name}_KL", [(l, p, u) for l, p, u, _ in curves], KL, **kl_kw)
    panel(f"{name}_KLnorm", [(l, p, u / u.max()) for l, p, u, _ in curves], KLN, legend=False)   # legend: on _KL only
    panel(f"{name}_dS", [(l, p, v - u) for l, p, u, v in curves], DS, legend=False)


# --- the six variables ------------------------------------------------------------------------------------------
variable("L", [(f"L={L}", *c1("pquv3", L, 4), c1("pqv3", L, 4)[1]) for L in (4, 6, 8, 10)])
# depth: L = 10, layers 3-7. sigma_p KL pools Campaign 1 (15 seeds, all p) and Campaign 1w (35 more seeds, p = 0.040-0.085;
# layers 3 and 7 exist only there). Only layers 4-6 have rho_p runs, so Delta S uses those, both sectors from Campaign 1.
import robust_pc_windows as R
# depths are stored as the number of residual blocks l; the figures label them by the number of masked
# convolutions, 2 l + 2 (one before the blocks, two per block, one after), as in Fig. 3
DL = (3, 4, 5, 6, 7); DC = dict(zip(DL, plt.cm.viridis(np.linspace(0.05, 0.85, len(DL)))))
dep = []
for l in DL:
    dat = R.load(10, l); p = np.array(sorted(dat)); dep.append((l, p, np.array([np.median(dat[q]) for q in p])))
panel("depth_KL", [(f"{2 * l + 2} layers", p, u) for l, p, u in dep], KL, colors=[DC[l] for l in DL])
panel("depth_KLnorm", [(f"{2 * l + 2} layers", p, u / u.max()) for l, p, u in dep], KLN, legend=False, colors=[DC[l] for l in DL])
dsd = [(f"{2 * l + 2} layers", *c1("pquv3", 10, l), c1("pqv3", 10, l)[1]) for l in (4, 5, 6)]
panel("depth_dS", [(lab, p, v - u) for lab, p, u, v in dsd], DS, legend=False, colors=[DC[l] for l in (4, 5, 6)])
variable("steps", [(lab, *upto("c1b", T), upto("c1b_pqv3", T)[1])
                   for lab, T in (("120k", 119814), ("386k", 385797), ("1.24M", 1242251), ("4M", 4000000))])
N = (("10k", "n10000"), ("30k", "n30000"), ("100k", None), ("300k", "n300000"), ("1M", "n1000000"))
variable("samples", [(lab, *med(f"c2/{d}" if d else "c1data/pquv3_L6_l4"), med(f"c2_pqv3/{d}" if d else "c1data/pqv3_L6_l4")[1])
                     for lab, d in N],
         ylim=(0, 2.4), legend=dict(loc="upper right", ncol=2, columnspacing=0.8))   # headroom keeps the legend off the 10k points
variable("batch", [(f"batch {b}", *med("c1data/pquv3_L6_l4" if b == 128 else f"c2/batch{b}"),
                    med("c1data/pqv3_L6_l4" if b == 128 else f"c2_pqv3/batch{b}")[1]) for b in (32, 64, 128, 256, 512)],
         ylim=(0, 0.7), legend=dict(loc="upper right"))   # headroom keeps the legend off the data
variable("optimizer", [(lab, *med(f"c4/{o}"), med(f"c4_pqv3/{o}")[1])
                       for o, lab in (("adabelief", "AdaBelief"), ("sgd", "SGD"), ("sgd_noise", "SGD + noise"))])

# --- distillation: KL at the given step (no best-step selection) ----------------------------------------------------
def at(d, T):                                        # checkpoint nearest step T (the 400k run saved 206431, not 200k)
    st = np.array(json.load(open(f"{D}/{d}/config.json"))["eval_steps"]); T = int(st[np.argmin(np.abs(st - T))])
    p, k = kl100(d, T); return p, np.median(k, 1)
pd_, pn = (np.array(json.load(open(f"{D}/{d}/config.json"))["ps_list"], float) for d in ("c3", "c1data/pquv3_L10_l4")); ix = [int(np.argmin(np.abs(pn - x))) for x in pd_]
for T, mse in ((200_000, "MSE"), (400_000, r"MSE $\to$ NLL")):
    panel(f"distill_{T // 1000}k", [("NLL only", pd_, at("c1data/pquv3_L10_l4", T)[1][ix]), (mse, pd_, at("c3", T)[1])], KL,
          legend=None if T == 200_000 else False, size=WIDE)

# --- Campaign 3b ------------------------------------------------------------------------------------------------------
LOSS = (("nll", "NLL"), ("jeffreys", "Jeffreys"), ("jeffreys_warm", r"NLL $\to$ Jeffreys"), ("js_warm", r"NLL $\to$ JS"))
wr, kl = [], []
for r, lab in LOSS:
    cfg = json.load(open(f"{D}/closs/{r}/config.json")); P, S = len(cfg["ps_list"]), cfg["seeds"]
    p = np.array(cfg["ps_list"], float); last = [json.loads(x) for x in open(f"{D}/closs/{r}/kl.jsonl")][-1]
    wr.append((lab, np.repeat(p, S), np.array(last["wrong"])))
    kl.append((lab, p, np.median(np.array(last["kl"]).reshape(P, S), 1)))
panel("loss_wrong", wr, "wrong sector", offset=0.0012, ylim=(-0.02, 0.6), size=WIDE)
panel("loss_KL", kl, KLF, size=WIDE)
# Representability test (an existence question, so the best seed): minimum over seeds of the fixed-sector KL at 400k
# for each loss, against the minimum over seeds of the mixed-sector KL that NLL reaches with the same architecture
# (Campaign 1, L=6, layers 4, base key 0: also 5 seeds). Their difference is that loss's Delta S.
pm, um = best("c1data/pquv3_L6_l4")
pl = np.array(json.load(open(f"{D}/closs/nll/config.json"))["ps_list"], float)
ref = um.min(1)[[int(np.argmin(np.abs(pm - x))) for x in pl]]
def kl_at(r, step=None):                            # [P, S] fixed-sector KL at a step (default: the final one, 400k)
    return kl100(f"closs/{r}", step or 400000)[1]
# MSE distillation on the fixed sector (closs/mse: 200k steps of MSE on the exact log p, then 200k of NLL), shown at the
# end of the MSE phase and at the end of training, when its run has been pulled
REP = list(LOSS) + ([("mse@200000", "MSE (200k)"), ("mse", r"MSE $\to$ NLL")] if os.path.exists(f"{D}/closs/mse/DONE") else [])
mins, gaps = [], []
for r, lab in REP:
    run, _, step = r.partition("@")
    k = kl_at(run, int(step) if step else None).min(1)
    mins.append((lab, pl, k)); gaps.append((lab, pl, k - ref))
panel("loss_KLfixed_min", mins, KLF, ref=(r"$\sigma_p$, NLL", pl, ref),
      logy=True, ylim=(0.07, 400), legend=dict(loc="upper center", ncol=2, columnspacing=0.8), size=WIDE)
panel("loss_dS_min", gaps, r"$\Delta S$", ylim=(0, 5.2), legend=False, size=WIDE)
print("best-seed fixed KL:", {l: np.round(k, 3).tolist() for l, _, k in mins}, " reference:", np.round(ref, 3).tolist())

# --- transfer chain: fixed sector, each p initialised from the best model of the previous p (runs/ctl/p<p>), over
# from-scratch NLL on the fixed sector (Campaign 1, same 5-seed run whose p=0 model started the chain); medians
# chain stages continued 400k -> 650k (runs/ctl_long/{n100k,n100k_b}, same data and settings), final step 650k
cc = [kl100(f"ctl_long/{r}", 650000) for r in ("n100k", "n100k_b")]
pc = np.concatenate([c[0] for c in cc]); kc = np.concatenate([np.median(c[1], 1) for c in cc]); o = np.argsort(pc); pc, kc = pc[o], kc[o]
pb, kb = med("c1data/pqv3_L6_l4"); sel = pb <= pc.max() + 1e-9 if len(pc) else pb <= 0.05
pm, km = med("c1data/pquv3_L6_l4"); selm = pm <= pb[sel].max() + 1e-9                # mixed sector, same run family
panel("ctl_KL", [("NLL from scratch", pb[sel], kb[sel]), ("transfer chain, 650k", pc, kc)], r"$D_{KL}$", ylim=(0, None),
      ref=(r"$\sigma_p$, NLL", pm[selm], km[selm]), legend=dict(loc="center left"), size=WIDE)
print("transfer chain:", dict(zip(pc.round(3).tolist(), kc.round(3).tolist())))

# --- Campaign 5 -------------------------------------------------------------------------------------------------------
def accumulated(label):
    r = json.load(open(f"{D}/c5/lsq/{label}/lsq_snr.json"))
    st = np.array([c["step"] for c in r["checkpoints"]], float); r2 = np.array([c["r2"] for c in r["checkpoints"]])
    w = np.diff(np.concatenate([[0], (st[1:] + st[:-1]) / 2, [r["total_steps"]]]))
    S = np.sqrt(np.clip((w[:, None] * r2).sum(0), 0, None)).reshape(len(r["ps"]), -1)
    return np.array(r["ps"], float), np.median(S, 1)
def h_end(label):
    r = json.load(open(f"{D}/c5/lsq/{label}/lsq_snr.json"))
    return np.array(r["ps"], float), np.median(np.array(r["checkpoints"][-1]["h"]).reshape(len(r["ps"]), -1), 1)
panel("lsq_S", [(f"L={L}", *accumulated(f"adab_L{L}_l4_mixed")) for L in (4, 6, 8, 10)], r"SNR", size=WIDE)
panel("lsq_h", [(f"L={L}", *h_end(f"adab_L{L}_l4_fixed")) for L in (4, 6, 8, 10)], r"$h$ (nats)", legend=False, size=WIDE)
# --- main-text Fig. 4: the depth sweep at L = 10, every seed of both sectors pooled: Campaign 1 (15 seeds, all p),
# Campaign 1w (sigma_p only, +35 at p = 0.040-0.085, layers 3-7) and Campaign 1x (layers 4-6, +15 for rho_p at all p and
# for sigma_p outside 0.040-0.085). So layers 4-6 have 30 seeds per sector at every p (50 for sigma_p in the window).
import glob
from collections import defaultdict
def pooled(sec, l):
    fs = [f"{D}/eval100k/{s}/{sec}_L10_l{l}/kl_step400000.json" for s in ("c1", "c1_s1", "c1_s2")]
    fs += glob.glob(f"{D}/eval100k/c1w/{sec}_L10_l{l}_k*/kl_step400000.json")
    fs += glob.glob(f"{D}/eval100k/c1x/{sec}_L10_l{l}_k*/kl_step400000.json")
    out = defaultdict(list)
    for fn in fs:
        if os.path.exists(fn):
            r = json.load(open(fn)); k = np.array(r["kl"]).reshape(len(r["ps_list"]), r["seeds"])
            for q, row in zip(r["ps_list"], k): out[float(q)].extend(row)
    return out
F4 = {l: pooled("pquv3", l) for l in DL}
F4f = {l: pooled("pqv3", l) for l in (4, 5, 6)}
f4 = [(f"{2 * l + 2} layers", np.array(sorted(F4[l])), np.array([np.median(F4[l][q]) for q in sorted(F4[l])])) for l in DL]
from robust_se import median_se                    # robust standard error of each median (robust_se.py)
f4e = [np.array([median_se(F4[l][q])[1] for q in sorted(F4[l])]) for l in DL]
panel("fig4_KL", f4, KL, colors=[DC[l] for l in DL], size=WIDE, pc=True, legend=dict(loc="upper right"), yerr=f4e)
print("Fig. 4 top: median s.e. per depth", {l: round(float(np.median(e)), 3) for l, e in zip(DL, f4e)})
f4d = []
for l in (4, 5, 6):
    ps = np.array(sorted(set(F4[l]) & set(F4f[l])))
    f4d.append((f"{2 * l + 2} layers", ps, np.array([np.median(F4f[l][q]) - np.median(F4[l][q]) for q in ps])))
panel("fig4_dS", f4d, DS, colors=[DC[l] for l in (4, 5, 6)], size=WIDE, pc=True, legend=dict(loc="upper right"))
print("Fig. 4 seeds:", {l: (min(map(len, F4[l].values())), max(map(len, F4[l].values()))) for l in DL},
      "rho_p:", {l: (min(map(len, F4f[l].values())), max(map(len, F4f[l].values()))) for l in (4, 5, 6)})

# --- exact CMI I(A:C|B) of sigma_p at L = 10, concentric (annulus) partition with r = 2 (opt/cmi_surface.py, 100k samples)
import glob
cm = {}
for fn in glob.glob(f"{D}/cmi/L10_p*.json"):
    if not fn.endswith("_std.json"):
        r = json.load(open(fn)); cm[r["p"]] = r["geometries"]["ann_r2"]["cmi"]
pcm = np.array(sorted(cm))
# Fig. 4a with the CMI of sigma_p at L = 10 (concentric partition, buffer widths r = 1, 2, 3: ann_r1..3). Two variants.
def cmi_curves():
    G = {float(os.path.basename(f)[5:10]): json.load(open(f))["geometries"] for f in glob.glob(f"{D}/cmi/L10_p*.json")
         if "_std" not in f}
    x = np.array(sorted(G))
    return x, {r: np.array([G[q][f"ann_r{r}"]["cmi"] for q in x]) for r in (1, 2, 3)}

def cmi_inset(ax):                                   # inset: CMI against p_err, one red line per r
    ia = ax.inset_axes([0.715, 0.575, 0.265, 0.395])
    fs = 6.6 * K
    x, Y = cmi_curves()
    for r, c in zip((1, 2, 3), ("#67000d", "#cb181d", "#fc9272")):
        ia.plot(x, Y[r], color=c, lw=0.75 * K, label=f"$r={r}$")
    ia.axvline(0.109, color="black", ls=":", lw=0.5 * K, zorder=1)
    ia.legend(loc="upper right", fontsize=0.8 * fs, handletextpad=0.25, borderpad=0.1, labelspacing=0.1,
              borderaxespad=0.25, handlelength=0.9, frameon=False)
    ia.set_xlim(0, 0.19); ia.set_ylim(0, 0.6); ia.set_xticks((0, 0.1)); ia.set_yticks((0, 0.25, 0.5))
    ia.xaxis.set_major_formatter(Zero()); ia.yaxis.set_major_formatter(Zero())
    ia.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(0.05)); ia.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ia.set_xlabel(PX, fontsize=fs, labelpad=0.2 * K); ia.set_ylabel(r"$I(A:C|B)$", fontsize=fs, labelpad=0.6 * K)
    ia.tick_params(labelsize=0.85 * fs, pad=1.0 * K)
    ia.tick_params(which="both", length=1.3 * K, width=0.3 * K, top=False, right=False)
    ia.tick_params(which="minor", length=0.8 * K)
    for sp in ia.spines.values(): sp.set_linewidth(0.45 * K)
panel("fig4_KL_inset", f4, KL, colors=[DC[l] for l in DL], size=WIDE, pc=True, legend=dict(loc="upper left"), yerr=f4e,
      inset=cmi_inset)

def cmi_line(ax, r=1):                               # overlay: r = 1 CMI as a red line, on the KL axis
    x, Y = cmi_curves()
    ax.plot(x, Y[r], color="red", lw=0.8 * K, label=r"$I(A:C|B)$", zorder=1)
    ax.legend(loc="upper right", handletextpad=0.2, borderpad=0.3, labelspacing=0.25, borderaxespad=0.3,
              handlelength=1.0, framealpha=0.9, edgecolor="0.7", fancybox=False)
panel("fig4_KL_cmi", f4, KL, colors=[DC[l] for l in DL], size=WIDE, pc=True, legend=dict(loc="upper right"), yerr=f4e,
      inset=cmi_line)
panel("cmi_L10", [("L=10", pcm, np.array([cm[q] for q in pcm]))], r"$I(A:C|B)$", legend=False, size=WIDE)

print("saved", len(os.listdir(OUT)), "panels to", OUT)
