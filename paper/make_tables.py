"""Tables 2-6 of the manuscript, computed from the result files only (nothing typed by hand).
Run from the repository root:  python -I paper/make_tables.py   ->  results/tables/table2.md ... table6.md
Table 1 (cohorts) lists dataset facts; see README.md.
"""
import csv
import json
import os
import re

import numpy as np

R_CONF = "results/battery_conf_runs.csv"
V_CONF = "results/battery_conf_verdict.json"
R_EXP = "results/explore_runs.csv"
T_EXP = "results/explore_timing.csv"
ENV = "results/explore_env.json"
NAME = {"P_XFT-HJ+": "XFT-HJ+ (ours)", "A1_XFT-pooled": "XFT-pooled (ablation)", "B1_QR-src": "QR-src",
        "B2_CQR-src": "CQR-src", "B3_WCQR-src": "WCQR-src", "B4_CQR-recal": "CQR-recal", "B5_DE-ft": "DE-ft",
        "B6_MCD-ft": "MCD-ft", "B7_QR-ft": "QR-ft", "B8_CQR-ft-split": "CQR-ft-split", "B9_CQR-tgt": "CQR-tgt"}
ORDER = ["P_XFT-HJ+", "B1_QR-src", "B2_CQR-src", "B3_WCQR-src", "B4_CQR-recal", "B5_DE-ft", "B6_MCD-ft",
         "B7_QR-ft", "B8_CQR-ft-split", "B9_CQR-tgt", "A1_XFT-pooled"]
FOLDS = ["T:NCA:CY45-05_1", "C:NCA->NCM:CY45-05_1", "C:NCM->NCA:CY45-05_1", "L:severson->ma"]
FOLDNAME = {"T:NCA:CY45-05_1": "NCA (25/35 °C) → NCA 45 °C", "C:NCA->NCM:CY45-05_1": "NCA → NCM 45 °C",
            "C:NCM->NCA:CY45-05_1": "NCM → NCA 45 °C", "L:severson->ma": "Severson (LFP) → Ma (LFP)"}


def read(path):
    with open(path) as f:
        R = list(csv.DictReader(f))
    for r in R:
        for k in ("picp", "mpiw", "is", "rmse", "mae"):
            r[k] = float(r[k])
        r["k"] = int(r["k"])
    return R


def f2(x, d=2):
    return "∞" if not np.isfinite(x) else f"{x:.{d}f}"


def f0(x):
    return "∞" if not np.isfinite(x) else f"{x:,.0f}"


TABLE_MODE = False


def pfmt(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}e{int(e)}" if TABLE_MODE else f"{m} × 10^{int(e)}^"
    return f"{p:.3f}"


# ------------------------------------------------------------------ numbers
RC, V, RE = read(R_CONF), json.load(open(V_CONF)), read(R_EXP)
TIM = list(csv.DictReader(open(T_EXP)))
ENVD = json.load(open(ENV))
gC = {(r["fold"], r["seed"], r["k"], r["method"]): r for r in RC}
gE = {(r["fold"], r["seed"], r["k"], r["method"]): r for r in RE}
blocksC = sorted({(r["fold"], r["seed"], r["k"]) for r in RC})


def agg(g, blocks, m, key):
    return float(np.mean([g[b + (m,)][key] for b in blocks]))


def nwidth(g, blocks, m):
    v = [g[b + (m,)]["mpiw"] / g[b + ("B4_CQR-recal",)]["mpiw"] for b in blocks]
    return float(np.mean(v)) if np.all(np.isfinite(v)) else float("inf")


def worst(g, blocks, m):
    return min(float(np.mean([g[b + (m,)]["picp"] for b in blocks if b[0] == fo])) for fo in FOLDS)


# reproducibility of the confirmatory blocks inside the exploratory rerun
diff = max(abs(gE[(r["fold"], r["seed"], r["k"], r["method"])][key] - r[key])
           for r in RC for key in ("picp", "mpiw", "rmse") if np.isfinite(r[key]))
S = V["summary"]
C1, C2, C3, C4 = V["C1"], V["C2"], V["C3"], V["C4"]
N = dict(
    picp=C1["picp"], worst=min(C1["fold_picp"].values()), ratio=C2["overall_ratio"], g=C2["group_ratio"],
    rmseP=C4["rmse_P"], rmseB4=C4["rmse_B4"], rmsebest=C4["best_rmse_B5_B9"], fp=C3["friedman_p"],
    fchi=C3["friedman_chi2"], ranks=C3["mean_ranks"], wil=C3["wilcoxon"], ci=V["ci95"],
    nwP=nwidth(gC, blocksC, "P_XFT-HJ+"), b4_over_P=S["B4_CQR-recal"]["mpiw"] / S["P_XFT-HJ+"]["mpiw"],
    repro=diff,
)

# ------------------------------------------------------------------ tables
def table_methods():
    global TABLE_MODE
    TABLE_MODE = True
    rows = ["| Method | PICP | Worst-shift PICP | MPIW (cycles) | Norm. width | Interval score | RMSE | MAE | Mean rank | Holm p |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        s = S[m]
        isc = agg(gC, blocksC, m, "is")
        rk = N["ranks"].get(m)
        p = N["wil"].get(m, {}).get("p_holm")
        rows.append(f"| {NAME[m]} | {s['picp']:.3f} | {worst(gC, blocksC, m):.3f} | {f0(s['mpiw'])} | "
                    f"{f2(nwidth(gC, blocksC, m))} | {f0(isc)} | {s['rmse']:.1f} | {s['mae']:.1f} | "
                    f"{'—' if rk is None else f'{rk:.2f}'} | {'—' if p is None else pfmt(p)} |")
    TABLE_MODE = False
    return "\n".join(rows)


def table_folds():
    rows = ["| Shift (fold) | Type | Source cells | Target cells | XFT-HJ+ PICP | CQR-recal PICP | XFT-HJ+ MPIW | CQR-recal MPIW | XFT-HJ+ RMSE | CQR-recal RMSE |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    fl = json.load(open("results/battery_conf_folds.json"))["folds"]
    for fo in FOLDS:
        f = next(x for x in fl if x["name"] == fo)
        bl = [b for b in blocksC if b[0] == fo]
        rows.append(f"| {FOLDNAME[fo]} | {dict(T='condition', C='chemistry', L='laboratory')[f['ftype']]} | "
                    f"{len(f['src'])} | {len(f['tgt'])} | {agg(gC, bl, 'P_XFT-HJ+', 'picp'):.3f} | "
                    f"{agg(gC, bl, 'B4_CQR-recal', 'picp'):.3f} | {f0(agg(gC, bl, 'P_XFT-HJ+', 'mpiw'))} | "
                    f"{f0(agg(gC, bl, 'B4_CQR-recal', 'mpiw'))} | {agg(gC, bl, 'P_XFT-HJ+', 'rmse'):.1f} | "
                    f"{agg(gC, bl, 'B4_CQR-recal', 'rmse'):.1f} |")
    return "\n".join(rows)


SWEEP = ["P_XFT-HJ+", "A1_XFT-pooled", "B4_CQR-recal", "B5_DE-ft", "B6_MCD-ft", "B7_QR-ft", "B8_CQR-ft-split", "B9_CQR-tgt"]


def blocksE(k):
    return sorted({(r["fold"], r["seed"], r["k"]) for r in RE if r["k"] == k})


def table_k():
    rows = ["| Method | k = 3 | k = 5 | k = 10 | k = 16 |", "|---|---|---|---|---|"]
    for m in SWEEP:
        cells = []
        for k in (3, 5, 10, 16):
            b = blocksE(k)
            cells.append(f"{agg(gE, b, m, 'picp'):.3f} / {f2(nwidth(gE, b, m))} / {f0(agg(gE, b, m, 'is'))} / {agg(gE, b, m, 'rmse'):.1f}")
        rows.append(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_chem():
    rows = ["| Chemistry (target) | k | XFT-HJ+ PICP | XFT-HJ+ width ÷ CQR-recal | XFT-HJ+ RMSE | CQR-recal PICP | CQR-recal RMSE | XFT-pooled PICP | XFT-pooled width ÷ CQR-recal |",
            "|---|---|---|---|---|---|---|---|---|"]
    for ch in ("NCA", "NCM", "LFP"):
        for k in (3, 5, 10, 16):
            b = [x for x in blocksE(k) if gE[x + ("P_XFT-HJ+",)]["tchem"] == ch]
            mp = agg(gE, b, "P_XFT-HJ+", "mpiw"); m4 = agg(gE, b, "B4_CQR-recal", "mpiw")
            ma = agg(gE, b, "A1_XFT-pooled", "mpiw")
            rows.append(f"| {ch} | {k} | {agg(gE, b, 'P_XFT-HJ+', 'picp'):.3f} | {f2(mp / m4)} | "
                        f"{agg(gE, b, 'P_XFT-HJ+', 'rmse'):.1f} | {agg(gE, b, 'B4_CQR-recal', 'picp'):.3f} | "
                        f"{agg(gE, b, 'B4_CQR-recal', 'rmse'):.1f} | {agg(gE, b, 'A1_XFT-pooled', 'picp'):.3f} | {f2(ma / m4)} |")
    return "\n".join(rows)


def timing():
    """Median seconds per (fold, seed), separately for the three Zhu shifts and the Severson->Ma shift;
    peak extra resident memory = max over all runs and stages of the method."""
    T = {}
    for r in TIM:
        grp = "ma" if r["fold"].startswith("L:") else "zhu"
        T.setdefault((r["segment"], grp), []).append(float(r["seconds"]))
        T.setdefault((r["segment"], "mem"), []).append(float(r["peak_rss_increase_mib"]))

    def med(seg, grp):
        return float(np.median(T[(seg, grp)])) if (seg, grp) in T else 0.0

    def mem(seg):
        return float(np.max(T[(seg, "mem")])) if (seg, "mem") in T else 0.0

    def segs(m, k):
        if m == "P_XFT-HJ+":
            return [f"P_XFT-HJ+|k{k}|adapt", f"P_XFT-HJ+|k{k}|calib"]
        if m == "A1_XFT-pooled":
            return [f"P_XFT-HJ+|k{k}|adapt", f"A1_XFT-pooled|k{k}|calib"]
        if m in ("B1_QR-src", "B2_CQR-src", "B3_WCQR-src"):
            return [m]
        return [f"{m}|k{k}"]

    def pre(m):
        if m == "B9_CQR-tgt":
            return []
        if m == "B5_DE-ft":
            return ["B5_DE-ft_pretrain"]
        if m == "B6_MCD-ft":
            return ["B6_MCD-ft_pretrain"]
        return ["shared_source_model"]

    rows = ["| Method | Source training, Zhu (s) | Source training, Ma (s) | Adapt + calibrate k = 10, Zhu (s) | k = 10, Ma (s) | k = 16, Zhu (s) | k = 16, Ma (s) | Peak extra memory (MiB) |",
            "|---|---|---|---|---|---|---|---|"]
    out = {}
    for m in ORDER:
        pz = sum(med(x, "zhu") for x in pre(m)); pm = sum(med(x, "ma") for x in pre(m))
        v = {(k, g): sum(med(x, g) for x in segs(m, k)) for k in (10, 16) for g in ("zhu", "ma")}
        mm = max([mem(x) for x in pre(m) + segs(m, 10) + segs(m, 16)] or [0.0])
        out[m] = dict(pre_zhu=pz, pre_ma=pm, v=v, mem=mm)
        rows.append(f"| {NAME[m]} | {pz:.1f} | {pm:.1f} | {v[(10, 'zhu')]:.1f} | {v[(10, 'ma')]:.1f} | "
                    f"{v[(16, 'zhu')]:.1f} | {v[(16, 'ma')]:.1f} | {mm:.0f} |")
    return "\n".join(rows), out


TAB_T, TIMES = timing()
TP = TIMES["P_XFT-HJ+"]
calib16z = float(np.median([float(r["seconds"]) for r in TIM if r["segment"] == "P_XFT-HJ+|k16|calib" and not r["fold"].startswith("L:")]))
calib16m = float(np.median([float(r["seconds"]) for r in TIM if r["segment"] == "P_XFT-HJ+|k16|calib" and r["fold"].startswith("L:")]))
adapt16m = float(np.median([float(r["seconds"]) for r in TIM if r["segment"] == "P_XFT-HJ+|k16|adapt" and r["fold"].startswith("L:")]))
memcal = max(float(r["peak_rss_increase_mib"]) for r in TIM if r["segment"].startswith("P_XFT-HJ+") and r["segment"].endswith("calib"))
memad = max(float(r["peak_rss_increase_mib"]) for r in TIM if r["segment"].startswith("P_XFT-HJ+") and r["segment"].endswith("adapt"))


if __name__ == "__main__":
    os.makedirs("results/tables", exist_ok=True)
    out = {"table2": ("Confirmatory shifts with per-shift results (mean over 5 seeds and k in {10, 16})", table_folds()),
           "table3": ("Confirmatory results over 40 blocks, nominal coverage 0.90", table_methods()),
           "table4": ("Sample efficiency (exploratory): PICP / normalised width / interval score / RMSE", table_k()),
           "table5": ("Per-chemistry results (exploratory)", table_chem()),
           "table6": ("CPU runtime and peak extra memory (exploratory)", TAB_T)}
    for name, (title, md) in out.items():
        with open(f"results/tables/{name}.md", "w", encoding="utf-8") as f:
            f.write(f"# {name.replace('table', 'Table ')}. {title}\n\n{md}\n")
        print("wrote", f"results/tables/{name}.md")
