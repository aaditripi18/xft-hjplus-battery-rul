"""Per-cycle features for the confirmatory battery protocol (gates/GATE_BATTERY_PROTOCOL.md, 2.1-2.3).

Five features per cycle: qd, qc, dq, ce, tc. Output npz arrays:
  X (rows x 5), y (RUL, cycles), unit, step; per unit: unit_cohort, unit_chem, unit_condname, unit_name.
Run from the project root:
  python -I gates/battery/features_conf.py severson      -> data_cache/severson_conf.npz
  python -I gates/battery/features_conf.py all           -> data_cache/battery_conf.npz (severson + zhu + ma)
"""
import argparse
import os

import numpy as np

RAW, OUT = "data_raw", "data_cache"
W_MIN = 20  # window length; cells with fewer kept cycles are excluded


def feats(qd_ah, qc_ah, tc, nominal):
    qd, qc = qd_ah / nominal, qc_ah / nominal
    with np.errstate(divide="ignore", invalid="ignore"):
        ce = np.where(qc_ah > 0, qd_ah / qc_ah, 1.0)
    X = np.stack([qd, qc, qd - qd[0], ce, tc], 1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def eol_rolling(qd_rel, thr=0.80, w=5):
    """Index of the first cycle whose centred 5-cycle rolling median of qd_rel is below thr, else None."""
    n = len(qd_rel)
    h = w // 2
    med = np.array([np.median(qd_rel[max(0, i - h):min(n, i + h + 1)]) for i in range(n)])
    idx = np.where(med < thr)[0]
    return int(idx[0]) if len(idx) else None


# ---------------------------------------------------------------- Severson (source only)
def severson(log):
    import h5py
    files = [("2017-05-12", {0, 1, 2, 3, 4}), ("2017-06-30", {7, 8, 9, 15, 16}), ("2018-04-12", set())]
    units = []
    for name, drop in files:
        with h5py.File(os.path.join(RAW, "battery", f"{name}_batchdata_updated_struct_errorcorrect.mat"), "r") as h:
            b = h["batch"]
            for i in range(b["summary"].shape[0]):
                tag = f"severson {name} cell {i}"
                if i in drop:
                    log.append(f"{tag}: excluded (continued in a later batch)"); continue
                s = h[b["summary"][i, 0]]
                g = {key: np.array(s[key]).ravel() for key in ("cycle", "QDischarge", "QCharge", "chargetime")}
                cl = np.array(h[b["cycle_life"][i, 0]]).ravel()
                if cl.size == 0 or not np.isfinite(cl[0]):
                    log.append(f"{tag}: excluded (cycle_life missing)"); continue
                eol = float(cl[0])
                keep = (g["cycle"] >= 2) & (g["cycle"] <= eol)
                if keep.sum() < W_MIN:
                    log.append(f"{tag}: excluded ({keep.sum()} kept cycles)"); continue
                X = feats(g["QDischarge"][keep], g["QCharge"][keep], g["chargetime"][keep], 1.1)
                units.append(dict(X=X, y=eol - g["cycle"][keep], step=g["cycle"][keep].astype(int),
                                  cohort="severson", chem="LFP", cond=name, name=f"sev-{name}-{i}"))
    return units


# ---------------------------------------------------------------- per-cycle summary from a time series
def cycle_summary(cyc, t, cur, qd_col, qc_col):
    """cyc: cycle number per row; t: time (s); cur: current (sign: + charge); qd_col/qc_col: cumulative
    discharge/charge capacity within the cycle (Ah). Returns per-cycle arrays (cycle, qd, qc, tc)."""
    out = []
    order = np.argsort(cyc, kind="stable")
    cyc, t, cur, qd_col, qc_col = cyc[order], t[order], cur[order], qd_col[order], qc_col[order]
    starts = np.r_[0, np.where(np.diff(cyc) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(cyc)]
    for s, e in zip(starts, ends):
        tt, cc = t[s:e], cur[s:e]
        dt = np.diff(tt, append=tt[-1])
        tc = float(np.sum(dt[cc > 0]))
        out.append((cyc[s], float(np.nanmax(qd_col[s:e])), float(np.nanmax(qc_col[s:e])), tc))
    a = np.array(out, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def finish_unit(cycle, qd_ah, qc_ah, tc, nominal, meta, log, eol_last=False):
    keep = cycle >= 2  # drop the first cycle (2.1)
    cycle, qd_ah, qc_ah, tc = cycle[keep], qd_ah[keep], qc_ah[keep], tc[keep]
    if len(cycle) == 0:
        log.append(f"{meta['name']}: excluded (no cycles)"); return None
    if eol_last:  # amendment B1: Ma tests stop at 80% of nominal; EOL = last recorded cycle
        eol = cycle[-1]
    else:
        e = eol_rolling(qd_ah / nominal)
        if e is None:
            log.append(f"{meta['name']}: excluded (never reaches 0.80 of nominal)"); return None
        eol = cycle[e]
    sel = cycle <= eol
    if sel.sum() < W_MIN:
        log.append(f"{meta['name']}: excluded ({int(sel.sum())} kept cycles)"); return None
    X = feats(qd_ah[sel], qc_ah[sel], tc[sel], nominal)
    return dict(X=X, y=eol - cycle[sel], step=cycle[sel].astype(int), **meta)


# ---------------------------------------------------------------- Zhu et al. 2022
ZHU_SETS = {"Dataset_1_NCA_battery": ("NCA", 3.5), "Dataset_2_NCM_battery": ("NCM", 3.5),
            "Dataset_3_NCM_NCA_battery": ("NCM+NCA", 2.5)}


def _zhu_file(args):
    path, chem, nominal = args
    import pandas as pd
    d = pd.read_csv(path, usecols=["time/s", "<I>/mA", "Q discharge/mA.h", "Q charge/mA.h", "cycle number"])
    a = d.to_numpy(dtype=np.float64)
    t, cur, qd, qc, cyc = a[:, 0], a[:, 1], a[:, 2] / 1000.0, a[:, 3] / 1000.0, a[:, 4]
    c, qd_, qc_, tc = cycle_summary(cyc, t, cur, qd, qc)
    base = os.path.basename(path)[:-4]  # CY45-05_1-#1
    cond = base.rsplit("-#", 1)[0]
    meta = dict(cohort="zhu", chem=chem, cond=f"{chem}:{cond}", name=f"zhu-{chem}-{base}")
    return c, qd_, qc_, tc, nominal, meta


def zhu(log, workers=8):
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    root = os.path.join(RAW, "zhu", "extracted")
    for folder, (chem, nominal) in ZHU_SETS.items():
        p = os.path.join(root, folder)
        if not os.path.isdir(p):
            raise SystemExit(f"missing {p}")
        for f in sorted(os.listdir(p)):
            if f.lower().endswith(".csv"):
                jobs.append((os.path.join(p, f), chem, nominal))
    units = []
    with ProcessPoolExecutor(workers) as ex:
        for c, qd_, qc_, tc, nominal, meta in ex.map(_zhu_file, jobs):
            u = finish_unit(c, qd_, qc_, tc, nominal, meta, log)
            if u is not None:
                units.append(u)
    return units


# ---------------------------------------------------------------- Ma et al. 2022
def _ma_file(path):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import safe_pickle
    obj = safe_pickle.load(path)
    (name, v), = obj.items()
    rows = []
    for cyc in sorted(v["data"]):
        d = v["data"][cyc]
        cur = d["Current (mA)"].to_numpy(dtype=np.float64)
        cap = d["Capacity (mAh)"].to_numpy(dtype=np.float64) / 1000.0
        t = d["Time (s)"].to_numpy(dtype=np.float64)
        if len(cap) == 0:
            continue
        ch, dis = cur > 0, cur < 0
        qc = float(cap[ch].max() - cap[0]) if ch.any() else 0.0
        qd = float(cap.max() - cap[dis].min()) if dis.any() else 0.0
        dt = np.diff(t, append=t[-1])
        rows.append((float(cyc), qd, qc, float(np.sum(dt[ch]))))
    a = np.array(rows, dtype=float)
    meta = dict(cohort="ma", chem="LFP", cond="ma", name=f"ma-{name}")
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], 1.1, meta


def ma(log, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    root = os.path.join(RAW, "ma", "extracted", "our_data")
    jobs = sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith(".pkl"))
    units = []
    with ProcessPoolExecutor(workers) as ex:
        for c, qd_, qc_, tc, nominal, meta in ex.map(_ma_file, jobs):
            u = finish_unit(c, qd_, qc_, tc, nominal, meta, log, eol_last=True)
            if u is not None:
                units.append(u)
    return units


def save(units, path):
    os.makedirs(OUT, exist_ok=True)
    X = np.vstack([u["X"] for u in units]).astype(np.float32)
    np.savez(path, X=X, y=np.concatenate([u["y"] for u in units]).astype(np.float32),
             unit=np.concatenate([np.full(len(u["y"]), i) for i, u in enumerate(units)]),
             step=np.concatenate([u["step"] for u in units]),
             unit_cohort=np.array([u["cohort"] for u in units]), unit_chem=np.array([u["chem"] for u in units]),
             unit_condname=np.array([u["cond"] for u in units]), unit_name=np.array([u["name"] for u in units]))
    from collections import Counter
    print(path, "rows", X.shape, "cells", len(units), dict(Counter((u["cohort"], u["chem"], u["cond"]) for u in units)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["severson", "all"])
    a = ap.parse_args()
    log = []
    if a.what == "severson":
        save(severson(log), os.path.join(OUT, "severson_conf.npz"))
        print("\n".join(log))
    else:
        units = severson(log) + zhu(log) + ma(log)
        save(units, os.path.join(OUT, "battery_conf.npz"))
        with open(os.path.join(OUT, "battery_conf_exclusions.txt"), "w") as f:
            f.write("\n".join(log) + "\n")
        print(f"{len(log)} exclusions written to data_cache/battery_conf_exclusions.txt")
