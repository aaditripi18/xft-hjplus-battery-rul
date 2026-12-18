"""Figures 1-4 for the manuscript (300 DPI PNG + vector PDF). Reads only results/*.csv|npz. Run from project root:
    python -I paper/make_figures.py
"""
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = "paper/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9,
                     "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "savefig.dpi": 300, "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
GRID = dict(axis="y", color="#e3e3e3", lw=0.5, zorder=0)

OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2",
          verm="#D55E00", purple="#CC79A7", grey="#8C8C8C")
LAB = {"P_XFT-HJ+": "XFT-HJ+ (ours)", "A1_XFT-pooled": "XFT-pooled (ablation)", "B1_QR-src": "QR-src",
       "B2_CQR-src": "CQR-src", "B3_WCQR-src": "WCQR-src", "B4_CQR-recal": "CQR-recal", "B5_DE-ft": "DE-ft",
       "B6_MCD-ft": "MCD-ft", "B7_QR-ft": "QR-ft", "B8_CQR-ft-split": "CQR-ft-split", "B9_CQR-tgt": "CQR-tgt"}
COL = {"P_XFT-HJ+": OI["verm"], "A1_XFT-pooled": OI["orange"], "B1_QR-src": OI["grey"], "B2_CQR-src": "#5f5f5f",
       "B3_WCQR-src": "#b0b0b0", "B4_CQR-recal": OI["blue"], "B5_DE-ft": OI["green"], "B6_MCD-ft": OI["sky"],
       "B7_QR-ft": OI["purple"], "B8_CQR-ft-split": OI["yellow"], "B9_CQR-tgt": OI["black"]}
MK = {"P_XFT-HJ+": "*", "A1_XFT-pooled": "P", "B1_QR-src": "v", "B2_CQR-src": "^", "B3_WCQR-src": "<",
      "B4_CQR-recal": "s", "B5_DE-ft": "D", "B6_MCD-ft": "d", "B7_QR-ft": "X", "B8_CQR-ft-split": "o", "B9_CQR-tgt": "h"}
# Fig. 3 line style and marker size, so curves that meet at k = 10, 16 stay apart
STY = {"P_XFT-HJ+": ("-", 8), "A1_XFT-pooled": ("--", 6), "B4_CQR-recal": (":", 5.5), "B5_DE-ft": ("-.", 5),
       "B7_QR-ft": ((0, (3, 1, 1, 1, 1, 1)), 5), "B8_CQR-ft-split": ((0, (5, 1.5, 1, 1.5)), 4.5)}
FOLDNAME = {"T:NCA:CY45-05_1": "NCA 25/35 °C → NCA 45 °C", "C:NCA->NCM:CY45-05_1": "NCA → NCM 45 °C",
            "C:NCM->NCA:CY45-05_1": "NCM → NCA 45 °C", "L:severson->ma": "Severson → Ma (LFP, cross-lab)"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def read(path):
    with open(path) as f:
        R = list(csv.DictReader(f))
    for r in R:
        for k in ("picp", "mpiw", "is", "rmse", "mae"):
            r[k] = float(r[k])
    return R


# ------------------------------------------------------------------ Figure 1: pipeline
PILL = dict(boxstyle="round,pad=0.25", fc="white", ec="none")
INK = "#262626"


def fig1():
    from matplotlib.patches import Circle
    from matplotlib.path import Path
    W, H0, H1 = 180.0, -12.0, 100.0
    fig = plt.figure(figsize=(7.16, 7.16 * (H1 - H0) / W))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W); ax.set_ylim(H0, H1); ax.set_aspect("equal"); ax.axis("off")
    # four columns on one grid, three rows; every connector is horizontal or vertical
    C = {1: (2, 36), 2: (46, 78), 3: (90, 132), 4: (142, 178)}

    def box(col, y0, y1, title, body, fc, ec, fs=6.7):
        x0, x1 = C[col]
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=2.2",
                                    fc=fc, ec=ec, lw=0.9, zorder=2))
        xc = (x0 + x1) / 2
        if body:
            ax.text(xc, y1 - 3.8, title, ha="center", va="center", fontsize=7.2, weight="bold", color=INK, zorder=3)
            ax.text(xc, y1 - 7.0, body, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.4, zorder=3)
        else:
            ax.text(xc, y1 - 3.8, title, ha="center", va="center", fontsize=7.2, weight="bold", color=INK, zorder=3)

    def route(pts, col=INK, lw=0.9):
        codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)
        ax.add_patch(FancyArrowPatch(path=Path(pts, codes), arrowstyle="-|>,head_length=0.55,head_width=0.28",
                                     mutation_scale=9, lw=lw, color=col, joinstyle="miter", capstyle="butt", zorder=4))

    def tag(x, y, txt, col=INK, fs=6.4):
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=col, bbox=PILL, zorder=5)

    # column headers with step numbers and a hairline rule
    for i, name in ((1, "Data"), (2, "Source pre-training"), (3, "Target adaptation"), (4, "Conformal calibration")):
        x0, x1 = C[i]
        ax.add_patch(Circle((x0 + 2.6, 95.2), 2.6, fc=INK, ec="none", zorder=3))
        ax.text(x0 + 2.6, 95.1, str(i), ha="center", va="center", fontsize=6.4, color="white", weight="bold", zorder=4)
        ax.text(x0 + 7.0, 95.2, name, ha="left", va="center", fontsize=7.2, color=INK, weight="bold")
        ax.plot([x0, x1], [91.2, 91.2], color="#9a9a9a", lw=0.6, solid_capstyle="butt")

    BLUE, BLUE_E = "#dceaf7", "#3b6ea5"
    ORG, ORG_E = "#fde5cc", "#b86e00"
    RED, RED_E = "#f8dcd4", "#c0471d"
    # row 1: source side and the k fine-tuned models
    box(1, 68, 84, "Source cohort", "other temperature,\nchemistry or laboratory", BLUE, BLUE_E)
    box(2, 68, 84, "Source model", "1D-CNN quantile regressor\n$\\tau \\in \\{0.05,\\,0.5,\\,0.95\\}$", BLUE, BLUE_E)
    box(3, 56, 84, "Leave-one-cell-out fine-tuning", "", "#fff4da", ORG_E)
    for y, lab in ((75.2, "$\\hat f_{-1}$ fitted on $c_2,\\dots,c_k$"), (70.6, "$\\hat f_{-2}$ fitted on $c_1,c_3,\\dots,c_k$"),
                   (61.6, "$\\hat f_{-k}$ fitted on $c_1,\\dots,c_{k-1}$")):
        ax.text(111, y, lab, ha="center", va="center", fontsize=6.7, color=INK, zorder=3)
    ax.text(111, 66.6, "$\\vdots$", ha="center", va="center", fontsize=7.5, color=INK, zorder=3)
    # row 2: the k failed cells, out-of-fold scores, jackknife+
    box(1, 31.5, 48, "$k$ failed target cells", "$c_1,\\dots,c_k$: complete\ntrajectories, RUL known", ORG, ORG_E)
    box(3, 31.5, 48, "Out-of-fold scores",
        "$s_{ij}=\\max(\\hat q^{\\,\\mathrm{lo}}_{-i}-y_{ij},\\;y_{ij}-\\hat q^{\\,\\mathrm{hi}}_{-i})$\nfor every window $j$ of cell $c_i$", RED, RED_E)
    box(4, 29, 50, "Cell-level jackknife+",
        "weight $1/((k+1)\\,m_i)$ per score,\nmass $1/(k+1)$ at $+\\infty$,\nweighted $(1-\\alpha)$ quantile", RED, RED_E)
    # row 3: deployment
    box(1, 4.5, 16.5, "New target cell", "in service, RUL unknown", "#ececec", "#6f6f6f")
    box(4, 2, 19, "Prediction for the new cell",
        "interval $[\\hat L(x),\\,\\hat U(x)]$ + point\ncoverage $\\geq 1-2\\alpha$ (Prop. 1)", "#e2f1e0", "#2f7d4f")

    # connectors (each ends exactly on a box edge)
    route([(36, 75), (46, 75)])                                   # source cohort -> source model
    route([(78, 75), (90, 75)])                                   # source model -> LOCO
    tag(84, 78.4, "init.")
    route([(36, 43), (84, 43), (84, 60), (90, 60)], col=ORG_E)    # use 1
    tag(60, 45.9, "use 1: fine-tuning", col=ORG_E)
    route([(36, 35), (90, 35)], col=RED_E)                        # use 2
    tag(60, 32.1, "use 2: calibration", col=RED_E)
    route([(111, 56), (111, 48)])                                 # LOCO -> scores
    route([(132, 39), (142, 39)])                                 # scores -> jackknife+
    route([(132, 75), (160, 75), (160, 50)])                      # LOCO -> jackknife+ (predictions on x)
    tag(146, 78.4, "$\\hat q_{-i}(x),\\ i=1,\\dots,k$")
    route([(160, 29), (160, 19)])                                 # jackknife+ -> prediction
    route([(36, 10.5), (142, 10.5)], col="#6f6f6f")                   # new cell -> prediction
    tag(89, 13.3, "sensor windows $x$ of the in-service cell", col="#555555")

    # Corollary 1 banner
    ax.add_patch(FancyBboxPatch((2, -10.6), 176, 8.2, boxstyle="round,pad=0,rounding_size=2.2", fc="#f3f3f3",
                                ec="#b5b5b5", lw=0.7))
    ax.text(90, -6.5, "Corollary 1: intervals are finite only if $k \\geq \\lceil 1/\\alpha \\rceil - 1$"
            " ($k = 9$ at $\\alpha = 0.10$); for smaller $k$ every interval is $(-\\infty,\\,+\\infty)$.",
            ha="center", va="center", fontsize=6.9, color=INK)
    save(fig, "fig1_pipeline")


# ------------------------------------------------------------------ Figure 2: coverage-sharpness
def fig2(R):
    blocks = sorted({(r["fold"], r["seed"], r["k"]) for r in R})
    g = {(r["fold"], r["seed"], r["k"], r["method"]): r for r in R}
    folds = sorted({b[0] for b in blocks})
    pts = {}
    for m in LAB:
        nw = [g[b + (m,)]["mpiw"] / g[b + ("B4_CQR-recal",)]["mpiw"] for b in blocks]
        nw = np.array([x for x in nw if np.isfinite(x)])
        cov = np.mean([g[b + (m,)]["picp"] for b in blocks])
        worst = min(np.mean([g[b + (m,)]["picp"] for b in blocks if b[0] == f]) for f in folds)
        pts[m] = (nw.mean(), cov, worst)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0), sharex=True)
    for ax, idx, ttl in ((axs[0], 1, "(a) Mean coverage over 40 blocks"), (axs[1], 2, "(b) Worst-shift coverage")):
        ax.axhspan(0.90, 1.02, xmin=0, xmax=1, color="#e3f2e1", zorder=0)
        ax.axhline(0.90, color="#333333", lw=0.8, ls="--")
        ax.text(0.17, 0.905, "nominal 90%", fontsize=6.8, ha="left", va="bottom")
        for m, p in pts.items():
            ax.scatter(p[0], p[idx], s=120 if m == "P_XFT-HJ+" else 42, marker=MK[m], color=COL[m], alpha=0.85,
                       edgecolor="black", linewidth=0.7, zorder=4 if m == "P_XFT-HJ+" else 3, label=LAB[m])
        # the two source-only conformal methods sit almost on top of each other: label them directly
        for m, dx, dy, ha in (("B2_CQR-src", 0.07, 0.07, "left"), ("B3_WCQR-src", 0.08, -0.09, "left")):
            ax.annotate(LAB[m], (pts[m][0], pts[m][idx]), xytext=(pts[m][0] + dx, pts[m][idx] + dy), fontsize=6.4,
                        ha=ha, va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
        ax.set_xlabel("Normalised width (MPIW ÷ CQR-recal MPIW)")
        ax.set_ylabel("PICP")
        ax.set_title(ttl)
        ax.set_xlim(0.15, 1.08); ax.set_ylim(0.1, 1.02)
        ax.grid(**GRID)
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=6.6, markerscale=0.8, columnspacing=1.1,
               handletextpad=0.3, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig2_coverage_sharpness")
    return pts


# ------------------------------------------------------------------ Figure 3: k sweep + chemistry
def fig3(E):
    ks = [3, 5, 10, 16]
    show = ["P_XFT-HJ+", "A1_XFT-pooled", "B4_CQR-recal", "B5_DE-ft", "B7_QR-ft", "B8_CQR-ft-split"]
    g = {(r["fold"], r["seed"], r["k"], r["method"]): r for r in E}
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.6))
    for m in show:
        cov, nw = [], []
        for k in ks:
            bl = sorted({(r["fold"], r["seed"]) for r in E if int(r["k"]) == k})
            c = [g[(f, s, str(k), m)]["picp"] for f, s in bl]
            w = [g[(f, s, str(k), m)]["mpiw"] / g[(f, s, str(k), "B4_CQR-recal")]["mpiw"] for f, s in bl]
            cov.append(np.mean(c))
            nw.append(np.mean(w) if np.all(np.isfinite(w)) else np.nan)
        kw = dict(color=COL[m], marker=MK[m], ms=STY[m][1], lw=1.7 if m == "P_XFT-HJ+" else 1.1, ls=STY[m][0],
                  mec="black", mew=0.5, alpha=0.9, label=LAB[m])
        if m == "P_XFT-HJ+":  # infinite intervals for k < 9: coverage is trivially 1, do not plot it
            cov = [c if k >= 9 else np.nan for c, k in zip(cov, ks)]
        axs[0].plot(ks, cov, **kw)
        axs[1].plot(ks, nw, **kw)
    badge = dict(boxstyle="round,pad=0.25", fc="white", ec="#9e9e9e", lw=0.6)
    for a, top in ((axs[0], 1.05), (axs[1], 1.25)):
        a.axvspan(2.5, 8.9, color="#f0f0f0", zorder=0)
        a.text(5.7, top - 0.012 * (1 if a is axs[0] else 1.6), "Unit-valid interval $\\infty$\n($k$ < 9, Cor. 1)",
               ha="center", va="top", fontsize=6.2, bbox=badge, zorder=6)
        a.set_xticks(ks); a.set_xlabel("$k$ (failed target cells)"); a.grid(**GRID)
    axs[0].axhline(0.9, color="#333333", ls="--", lw=0.8)
    axs[0].set_title("(a) Coverage vs $k$"); axs[0].set_ylabel("PICP")
    axs[1].set_title("(b) Normalised width vs $k$"); axs[1].set_ylabel("MPIW / CQR-recal")
    axs[0].set_ylim(0.6, 1.05); axs[1].set_ylim(0.15, 1.25)
    h, l = axs[0].get_legend_handles_labels()
    # chemistry panel (confirmatory k = 10, 16 blocks)
    chem = ["NCA", "NCM", "LFP"]
    width = 0.36
    vals = {}
    for m in ("P_XFT-HJ+", "B4_CQR-recal"):
        vals[m] = []
        for ch in chem:
            x = [r for r in E if r["tchem"] == ch and r["method"] == m and int(r["k"]) in (10, 16)]
            vals[m].append(np.mean([r["picp"] for r in x]))
    ratio = []
    for ch in chem:
        p = np.mean([r["mpiw"] for r in E if r["tchem"] == ch and r["method"] == "P_XFT-HJ+" and int(r["k"]) in (10, 16)])
        b = np.mean([r["mpiw"] for r in E if r["tchem"] == ch and r["method"] == "B4_CQR-recal" and int(r["k"]) in (10, 16)])
        ratio.append(p / b)
    x = np.arange(3)
    axs[2].bar(x - width / 2, vals["P_XFT-HJ+"], width, color=COL["P_XFT-HJ+"], label="XFT-HJ+ PICP", edgecolor="black", lw=0.4)
    axs[2].bar(x + width / 2, vals["B4_CQR-recal"], width, color=COL["B4_CQR-recal"], label="CQR-recal PICP", edgecolor="black", lw=0.4)
    for i, r in enumerate(ratio):
        top = max(vals["P_XFT-HJ+"][i], vals["B4_CQR-recal"][i])
        axs[2].text(i, top + 0.012, f"width ×{r:.2f}", ha="center", va="bottom", fontsize=6.6)
    axs[2].axhline(0.9, color="#333333", ls="--", lw=0.8)
    axs[2].set_xticks(x, chem); axs[2].set_ylabel("PICP"); axs[2].grid(**GRID)
    axs[2].set_title("(c) Per chemistry, $k \\in \\{10, 16\\}$")
    axs[2].set_ylim(0.6, 1.03); axs[2].set_xlabel("target chemistry")
    h2, l2 = axs[2].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h + h2, l + l2, loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.02))
    save(fig, "fig3_k_and_chemistry")


# ------------------------------------------------------------------ Figure 4: trajectories
def fig4():
    files = {"L:severson->ma": "results/explore_preds_L_severson_ma.npz",
             "C:NCA->NCM:CY45-05_1": "results/explore_preds_C_NCA_NCM_CY45_05_1.npz"}
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.2))
    for ax, (fold, path) in zip(axs, files.items()):
        z = np.load(path)
        u = z["unit"]
        cells = np.unique(u)
        lens = np.array([np.sum(u == c) for c in cells])
        c = cells[np.argsort(lens)[len(lens) // 2]]  # median-length evaluation cell
        m = u == c
        st, y = z["step"][m], z["y"][m]
        # opaque bands (no colour mixing); CQR-recal keeps thin edge lines so its full extent stays visible
        ax.fill_between(st, z["k16_B4_lo"][m], z["k16_B4_hi"][m], color="#d4e5f4", lw=0, zorder=1,
                        label="CQR-recal 90% interval")
        ax.fill_between(st, z["k16_P_lo"][m], z["k16_P_hi"][m], color="#f6c39f", lw=0, alpha=0.9, zorder=2,
                        label="XFT-HJ+ (ours) 90% interval")
        for b in ("lo", "hi"):
            ax.plot(st, z[f"k16_B4_{b}"][m], color=COL["B4_CQR-recal"], lw=0.6, zorder=3)
        ax.plot(st, z["k16_B7_lo"][m], color=COL["B7_QR-ft"], lw=0.9, ls=":", zorder=4, label="QR-ft 5-95% bounds")
        ax.plot(st, z["k16_B7_hi"][m], color=COL["B7_QR-ft"], lw=0.9, ls=":", zorder=4)
        ax.plot(st, z["k16_P_md"][m], color=COL["P_XFT-HJ+"], lw=1.1, zorder=5, label="XFT-HJ+ point")
        ax.plot(st, y, color="black", lw=1.2, ls="--", zorder=6, label="true RUL")
        ax.axhline(0, color="#4d4d4d", lw=0.8, ls=(0, (1, 2)), zorder=3.5, label="end of life (RUL = 0)")
        ax.set_title(("(a) " if ax is axs[0] else "(b) ") + FOLDNAME[fold] + ", $k$ = 16")
        ax.set_xlabel("Cycle"); ax.set_ylabel("RUL (cycles)"); ax.grid(**GRID)
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    h, l = axs[0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    h[l.index("CQR-recal 90% interval")] = Patch(fc="#d4e5f4", ec=COL["B4_CQR-recal"], lw=0.6)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.01))
    save(fig, "fig4_trajectories")


if __name__ == "__main__":
    fig1()
    pts = fig2(read("results/battery_conf_runs.csv"))
    for m, p in pts.items():
        print(f"{m:16s} nMPIW={p[0]:.3f} PICP={p[1]:.3f} worst={p[2]:.3f}")
    if os.path.exists("results/explore_runs.csv"):
        fig3(read("results/explore_runs.csv"))
    if glob.glob("results/explore_preds_*.npz"):
        fig4()
    print("figures:", sorted(os.listdir(OUT)))
