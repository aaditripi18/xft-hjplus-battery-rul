"""EXPLORATORY extension of the confirmatory battery protocol (secondary analysis, not a gate).

Same folds, seeds, model settings and methods as gates/battery/gate_conf.py (frozen; imported, not edited), with
  - k in {3, 5, 10, 16} (k = 10, 16 also re-checks that the confirmatory numbers reproduce),
  - wall-clock time and peak resident-memory increase per method,
  - saved interval predictions (seed 0) for trajectory figures.
Run from the project root:  python -I gates/battery/explore_ext.py
Outputs: results/explore_runs.csv, results/explore_timing.csv, results/explore_preds_<fold>.npz, results/explore_env.json
"""
import copy
import csv
import json
import math
import os
import platform
import sys
import threading
import time

import numpy as np
import psutil
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gate_conf as C  # noqa: E402

G, H = C.G, C.H
KS = (3, 5, 10, 16)
RES = "results"
PROC = psutil.Process()


class Meter:
    """Wall time and peak RSS increase (MiB) of a code segment; RSS sampled every 10 ms."""

    def __init__(self):
        self.t = {}
        self.m = {}

    def run(self, key, fn):
        base = PROC.memory_info().rss
        peak = [base]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                peak[0] = max(peak[0], PROC.memory_info().rss)
                time.sleep(0.01)
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        stop.set(); th.join()
        peak[0] = max(peak[0], PROC.memory_info().rss)
        self.t[key] = self.t.get(key, 0.0) + dt
        self.m[key] = max(self.m.get(key, 0.0), (peak[0] - base) / 2 ** 20)
        return out


def window_steps(d, units, W, stride):
    """Cycle number at the end of each window, in G.windows order (pad=False)."""
    out = []
    for u in units:
        idx = np.where(d["unit"] == u)[0]
        T = len(idx)
        if T < W:
            continue
        for e in range(T - 1, W - 2, -stride)[::-1]:
            out.append(d["step"][idx[e]])
    return np.array(out)


def run_fold(d, fold, seed, meter, dump=None, cfg=C.CFG):
    src, tgt = np.asarray(fold["src"]), np.asarray(fold["tgt"])
    X = d["X"].copy()
    for side in (src, tgt):
        mu, sd = G.zscore_side(d["X"], d["unit"], side)
        ms = np.isin(d["unit"], side)
        X[ms] = (d["X"][ms] - mu) / sd
    W, st, pad = cfg["window"], cfg["stride"], cfg["pad"]

    def win(units):
        return G.windows(X, d["y"], d["unit"], np.asarray(units), W, st, pad)

    sp = np.random.default_rng(1000 + seed).permutation(src)
    ncal = max(2, int(round(0.2 * len(sp))))
    Xtr, ytr, _ = win(sp[ncal:])
    Xc, yc, _ = win(sp[:ncal])
    ys = float(ytr.max()) if ytr.max() > 0 else 1.0
    m0 = meter.run("shared_source_model", lambda: G.train(Xtr, ytr, cfg["epochs"], seed, ys))

    tp = np.random.default_rng(2000 + seed).permutation(tgt)
    Xe, ye, ue = win(tp[C.N_LAB_MAX:])
    se = window_steps(d, tp[C.N_LAB_MAX:], W, st)
    Xall_t, _, _ = win(tp)
    lo0, md0, hi0 = C.predict3(m0, Xe, ys)

    def b1():
        return C.metrics(lo0, md0, hi0, ye, ue)

    def b2():
        lc, _, hc = C.predict3(m0, Xc, ys)
        q = C.cqr_q(lc, hc, yc)
        return C.metrics(lo0 - q, md0, hi0 + q, ye, ue), lc, hc

    src_rows = {"B1_QR-src": meter.run("B1_QR-src", b1)}
    r2, lc, hc = meter.run("B2_CQR-src", b2)
    src_rows["B2_CQR-src"] = r2

    def b3():
        s_cal = np.maximum(lc - yc, yc - hc)
        clf = C.domain_classifier(C.domain_feats(Xc), C.domain_feats(Xall_t), seed)
        pc, pe = clf(C.domain_feats(Xc)), clf(C.domain_feats(Xe))
        wc = np.clip(pc / (1 - pc + 1e-12), 0.01, 100)
        we = np.clip(pe / (1 - pe + 1e-12), 0.01, 100)
        q = C.weighted_q(s_cal, wc, we)
        return C.metrics(lo0 - q, md0, hi0 + q, ye, ue)
    src_rows["B3_WCQR-src"] = meter.run("B3_WCQR-src", b3)

    F = Xtr.shape[2]
    ens = meter.run("B5_DE-ft_pretrain", lambda: [C.fit_gauss(C.GCNN(F), Xtr, ytr, ys, 100 * seed + j, 1e-3, 256,
                                                               cfg["epochs"]) for j in range(C.N_ENS)])
    mcd = meter.run("B6_MCD-ft_pretrain", lambda: C.fit_gauss(C.GCNN(F, C.P_DROP), Xtr, ytr, ys, 100 * seed + 50,
                                                              1e-3, 256, cfg["epochs"]))
    rows = []
    for k in KS:
        lab = tp[:k]
        half = int(math.ceil(k / 2))
        base = dict(fold=fold["name"], ftype=fold["ftype"], tchem=fold["tchem"], seed=seed, k=k)
        res = dict(src_rows)
        Xl, yl, _ = win(lab)
        keep = {}

        def b4():
            l, _, h = C.predict3(m0, Xl, ys)
            q = C.cqr_q(l, h, yl)
            keep["B4"] = (lo0 - q, md0, hi0 + q)
            return C.metrics(lo0 - q, md0, hi0 + q, ye, ue)
        res["B4_CQR-recal"] = meter.run(f"B4_CQR-recal|k{k}", b4)

        def p_fits():
            LO, MD, HI, S = [], [], [], []
            for j, c in enumerate(lab):
                Xr, yr, _ = win(lab[lab != c])
                Xu, yu, _ = win([c])
                mj = H.finetune(m0, Xr, yr, ys, 10_000 * seed + 100 * k + j)
                l, _, h = C.predict3(mj, Xu, ys)
                S.append(np.maximum(l - yu, yu - h))
                l, md, h = C.predict3(mj, Xe, ys)
                LO.append(l); MD.append(md); HI.append(h)
            return LO, MD, HI, S
        LO, MD, HI, S = meter.run(f"P_XFT-HJ+|k{k}|adapt", p_fits)
        md_bar = np.mean(MD, 0)

        def p_cal():
            L, U = H.hj_plus(LO, HI, S, k)
            keep["P"] = (L, md_bar, U)
            return C.metrics(L, md_bar, U, ye, ue)
        res["P_XFT-HJ+"] = meter.run(f"P_XFT-HJ+|k{k}|calib", p_cal)

        def a1():
            s_all = np.concatenate(S)
            n = len(s_all)
            kk = int(np.ceil((n + 1) * (1 - C.ALPHA)))
            q = np.inf if kk > n else np.sort(s_all)[kk - 1]
            keep["A1"] = (np.mean(LO, 0) - q, md_bar, np.mean(HI, 0) + q)
            return C.metrics(*keep["A1"], ye, ue)
        res["A1_XFT-pooled"] = meter.run(f"A1_XFT-pooled|k{k}|calib", a1)

        def b7():
            mf = H.finetune(m0, Xl, yl, ys, 10_000 * seed + 100 * k + 90)
            keep["B7"] = C.predict3(mf, Xe, ys)
            return C.metrics(*keep["B7"], ye, ue)
        res["B7_QR-ft"] = meter.run(f"B7_QR-ft|k{k}", b7)

        def b8():
            Xa, ya, _ = win(lab[:half]); Xb, yb, _ = win(lab[half:])
            ms_ = H.finetune(m0, Xa, ya, ys, 10_000 * seed + 100 * k + 91)
            l, _, h = C.predict3(ms_, Xb, ys)
            q = C.cqr_q(l, h, yb)
            l, md, h = C.predict3(ms_, Xe, ys)
            return C.metrics(l - q, md, h + q, ye, ue)
        res["B8_CQR-ft-split"] = meter.run(f"B8_CQR-ft-split|k{k}", b8)

        def b9():
            Xa, ya, _ = win(lab[:half]); Xb, yb, _ = win(lab[half:])
            ysa = float(ya.max()) if len(ya) and ya.max() > 0 else 1.0
            mt = G.train(Xa, ya, cfg["epochs"], 10_000 * seed + 100 * k + 92, ysa)
            l, _, h = C.predict3(mt, Xb, ysa)
            q = C.cqr_q(l, h, yb)
            l, md, h = C.predict3(mt, Xe, ysa)
            return C.metrics(l - q, md, h + q, ye, ue)
        res["B9_CQR-tgt"] = meter.run(f"B9_CQR-tgt|k{k}", b9)

        def b5():
            mus, vs = [], []
            for j, e in enumerate(ens):
                ej = C.fit_gauss(copy.deepcopy(e), Xl, yl, ys, 10_000 * seed + 100 * k + 60 + j,
                                 C.FT["lr"], C.FT["batch"], C.FT["epochs"])
                a, b = C.gauss_pred(ej, Xe, ys)
                mus.append(a[0]); vs.append(b[0])
            keep["B5"] = C.mixture_interval(np.array(mus), np.array(vs))
            return C.metrics(*keep["B5"], ye, ue)
        res["B5_DE-ft"] = meter.run(f"B5_DE-ft|k{k}", b5)

        def b6():
            mj = C.fit_gauss(copy.deepcopy(mcd), Xl, yl, ys, 10_000 * seed + 100 * k + 70,
                             C.FT["lr"], C.FT["batch"], C.FT["epochs"])
            torch.manual_seed(10_000 * seed + 100 * k + 71)
            a, b = C.gauss_pred(mj, Xe, ys, passes=C.MC_PASSES)
            return C.metrics(*C.mixture_interval(a, b), ye, ue)
        res["B6_MCD-ft"] = meter.run(f"B6_MCD-ft|k{k}", b6)

        for mth in C.METHODS:
            rows.append({**base, "method": mth, **res[mth]})
        if dump is not None and k in (5, 16):
            for key, (l, m, u) in keep.items():
                dump[f"k{k}_{key}_lo"], dump[f"k{k}_{key}_md"], dump[f"k{k}_{key}_hi"] = l, m, u
    if dump is not None:
        dump.update(y=ye, unit=ue, step=se)
    return rows


def main():
    d = C.load_conf()
    folds, log, groups = C.make_folds(d)
    print("\n".join(log), flush=True)
    os.makedirs(RES, exist_ok=True)
    env = dict(python=platform.python_version(), torch=torch.__version__, threads=torch.get_num_threads(),
               cpu=platform.processor(), logical_cpus=psutil.cpu_count(), physical_cpus=psutil.cpu_count(False),
               ram_gib=round(psutil.virtual_memory().total / 2 ** 30, 1), os=platform.system() + " " + platform.release())
    with open(os.path.join(RES, "explore_env.json"), "w") as f:
        json.dump(env, f, indent=1)
    runs_csv, tim_csv = os.path.join(RES, "explore_runs.csv"), os.path.join(RES, "explore_timing.csv")
    done = set()
    if os.path.exists(runs_csv):
        with open(runs_csv) as f:
            done = {(r["fold"], r["seed"]) for r in csv.DictReader(f)}
    new = not os.path.exists(runs_csv)
    with open(runs_csv, "a", newline="") as fr, open(tim_csv, "a", newline="") as ft:
        wr = csv.DictWriter(fr, fieldnames=C.FIELDS)
        wt = csv.DictWriter(ft, fieldnames=["fold", "seed", "segment", "seconds", "peak_rss_increase_mib"])
        if new:
            wr.writeheader(); wt.writeheader()
        for fold in folds:
            for seed in C.SEEDS:
                if (fold["name"], str(seed)) in done:
                    continue
                meter, dump = Meter(), ({} if seed == 0 else None)
                t0 = time.time()
                rows = run_fold(d, fold, seed, meter, dump)
                for r in rows:
                    wr.writerow(r)
                for key in meter.t:
                    wt.writerow(dict(fold=fold["name"], seed=seed, segment=key, seconds=round(meter.t[key], 4),
                                     peak_rss_increase_mib=round(meter.m[key], 2)))
                fr.flush(); ft.flush()
                if dump is not None:
                    safe = fold["name"].replace(":", "_").replace(">", "").replace("-", "_")
                    np.savez(os.path.join(RES, f"explore_preds_{safe}.npz"), **dump)
                msg = " ".join(f"k{r['k']}:{r['picp']:.2f}/{r['mpiw']:.3g}" for r in rows if r["method"] == "P_XFT-HJ+")
                print(f"{fold['name']} seed{seed} P {msg} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
