"""Build per-step feature tables for the three domains (GATE_G1_G2.md).

Output: data_cache/<domain>.npz with arrays
  X (rows x features, float32), y (rows, float32), unit (rows, int), step (rows, int),
  cond (rows, int); plus unit_cond (units,) and cond_names.
Rows are ordered by unit, then step. Normalisation that the protocol assigns to the
feature stage (C-MAPSS condition-wise, XJTU per-bearing baseline) is applied here;
the battery fold-side z-score is applied later in gate_g1g2.py.
Paths are relative to the project root; run from there.
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

RAW = "data_raw"
OUT = "data_cache"


# ---------------------------------------------------------------- C-MAPSS
class _KMeans:
    """Lloyd k-means, k-means++ init, best of n_init (scikit-learn is blocked on this machine)."""

    def __init__(self, n_clusters, n_init=10, random_state=0, iters=100):
        self.k, self.n_init, self.rs, self.iters = n_clusters, n_init, random_state, iters

    def fit(self, X):
        X = X.astype(np.float64)
        rng = np.random.default_rng(self.rs)
        best = None
        for _ in range(self.n_init):
            C = [X[rng.integers(len(X))]]
            for _ in range(1, self.k):
                d = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), 1)
                C.append(X[rng.choice(len(X), p=d / d.sum())])
            C = np.array(C)
            for _ in range(self.iters):
                lab = (((X[:, None, :] - C[None]) ** 2).sum(-1)).argmin(1)
                newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
                if np.allclose(newC, C):
                    break
                C = newC
            inertia = (((X - C[lab]) ** 2).sum())
            if best is None or inertia < best[0]:
                best = (inertia, C)
        self.cluster_centers_ = best[1]
        return self

    def predict(self, X):
        return (((X[:, None, :] - self.cluster_centers_[None]) ** 2).sum(-1)).argmin(1)


def build_cmapss():
    KMeans = _KMeans

    keep = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]  # sensor numbers kept
    subsets = ["FD001", "FD002", "FD003", "FD004"]
    tabs = []
    for k, s in enumerate(subsets):
        a = np.loadtxt(os.path.join(RAW, "cmapss", "extracted", f"train_{s}.txt"))
        tabs.append((k, a))
    ops = np.vstack([a[:, 2:5] for _, a in tabs])
    km = KMeans(n_clusters=6, n_init=10, random_state=0).fit(ops)
    Xs, ys, units, steps, conds = [], [], [], [], []
    unit_cond, uid = [], 0
    for k, a in tabs:
        cl = km.predict(a[:, 2:5])
        sens = a[:, [4 + j for j in keep]]  # column 5 is sensor 1
        z = np.zeros_like(sens)
        for c in np.unique(cl):
            m = cl == c
            mu, sd = sens[m].mean(0), sens[m].std(0)
            sd[sd < 1e-8] = 1.0
            z[m] = (sens[m] - mu) / sd
        for u in np.unique(a[:, 0]):
            m = a[:, 0] == u
            cyc = a[m, 1]
            T = cyc.max()
            Xs.append(z[m])
            ys.append(np.minimum(T - cyc, 125.0))
            units.append(np.full(m.sum(), uid))
            steps.append(cyc.astype(int))
            conds.append(np.full(m.sum(), k))
            unit_cond.append(k)
            uid += 1
    save("cmapss", Xs, ys, units, steps, conds, unit_cond, subsets)


# ---------------------------------------------------------------- XJTU-SY
def _xjtu_file_feats(path):
    import pandas as pd

    sig = pd.read_csv(path).to_numpy(dtype=np.float64)
    out = []
    for ch in range(2):
        x = sig[:, ch]
        x = x - x.mean()
        rms = np.sqrt(np.mean(x ** 2))
        sd = x.std()
        peak = np.abs(x).max()
        crest = peak / (rms + 1e-12)
        kurt = np.mean(x ** 4) / (sd ** 4 + 1e-12)
        skew = np.mean(x ** 3) / (sd ** 3 + 1e-12)
        spec = np.abs(np.fft.rfft(x)) ** 2
        bands = np.array_split(spec[1:], 8)
        be = [np.log(b.sum() + 1e-12) for b in bands]
        out += [rms, sd, peak, crest, kurt, skew] + be
    return np.array(out, dtype=np.float64)


def build_xjtu(workers):
    root = os.path.join(RAW, "xjtu", "extracted", "XJTU-SY_Bearing_Datasets")
    conds = ["35Hz12kN", "37.5Hz11kN", "40Hz10kN"]
    Xs, ys, units, steps, cs, unit_cond, uid = [], [], [], [], [], [], 0
    with ProcessPoolExecutor(workers) as ex:
        for k, c in enumerate(conds):
            for bdir in sorted(glob.glob(os.path.join(root, c, "Bearing*"))):
                files = glob.glob(os.path.join(bdir, "*.csv"))
                files.sort(key=lambda p: int(os.path.basename(p)[:-4]))
                F = np.array(list(ex.map(_xjtu_file_feats, files, chunksize=8)))
                base = F[: min(10, len(F))]
                mu, sd = base.mean(0), base.std(0)
                sd[sd < 1e-8] = 1.0
                Z = (F - mu) / sd
                T = len(F)
                t = np.arange(1, T + 1)
                Xs.append(Z)
                ys.append((T - t) / T)
                units.append(np.full(T, uid))
                steps.append(t)
                cs.append(np.full(T, k))
                unit_cond.append(k)
                print(f"xjtu {c} {os.path.basename(bdir)} files={T}", flush=True)
                uid += 1
    save("xjtu", Xs, ys, units, steps, cs, unit_cond, conds)


# ---------------------------------------------------------------- battery
def build_battery():
    import h5py

    files = [
        ("2017-05-12", {0, 1, 2, 3, 4}),
        ("2017-06-30", {7, 8, 9, 15, 16}),
        ("2018-04-12", set()),
    ]
    Xs, ys, units, steps, cs, unit_cond, uid = [], [], [], [], [], [], 0
    log = []
    for k, (name, drop) in enumerate(files):
        path = os.path.join(RAW, "battery", f"{name}_batchdata_updated_struct_errorcorrect.mat")
        with h5py.File(path, "r") as h:
            b = h["batch"]
            for i in range(b["summary"].shape[0]):
                if i in drop:
                    log.append(f"{name} cell {i}: dropped (continued test)")
                    continue
                s = h[b["summary"][i, 0]]
                g = {key: np.array(s[key]).ravel() for key in s.keys()}
                q = g["QDischarge"]
                cyc = g["cycle"]
                sel = cyc >= 2
                for key in g:
                    g[key] = g[key][sel]
                # Amendment A1: end of life = dataset's cycle_life field.
                cl = np.array(h[b["cycle_life"][i, 0]]).ravel()
                if cl.size == 0 or not np.isfinite(cl[0]):
                    log.append(f"{name} cell {i}: dropped (cycle_life missing)")
                    continue
                eol_cycle = float(cl[0])
                keep = g["cycle"] <= eol_cycle
                feats = np.stack(
                    [
                        g["QDischarge"][keep],
                        g["IR"][keep],
                        g["Tavg"][keep],
                        g["Tmax"][keep],
                        g["chargetime"][keep],
                        g["QDischarge"][keep] - g["QDischarge"][0],
                    ],
                    1,
                )
                c = g["cycle"][keep]
                Xs.append(feats)
                ys.append(eol_cycle - c)
                units.append(np.full(len(c), uid))
                steps.append(c.astype(int))
                cs.append(np.full(len(c), k))
                unit_cond.append(k)
                uid += 1
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "battery_exclusions.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    save("battery", Xs, ys, units, steps, cs, unit_cond, [f[0] for f in files])


def save(name, Xs, ys, units, steps, conds, unit_cond, cond_names):
    os.makedirs(OUT, exist_ok=True)
    X = np.vstack(Xs).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    np.savez(
        os.path.join(OUT, f"{name}.npz"),
        X=X,
        y=np.concatenate(ys).astype(np.float32),
        unit=np.concatenate(units),
        step=np.concatenate(steps),
        cond=np.concatenate(conds),
        unit_cond=np.array(unit_cond),
        cond_names=np.array(cond_names),
    )
    uc = np.array(unit_cond)
    print(name, "rows", X.shape, "units per condition", [int((uc == k).sum()) for k in range(len(cond_names))], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domains", nargs="+", choices=["cmapss", "xjtu", "battery"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for d in a.domains:
        if d == "cmapss":
            build_cmapss()
        elif d == "xjtu":
            build_xjtu(a.workers)
        else:
            build_battery()
