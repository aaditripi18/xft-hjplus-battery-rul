"""Gates H1/H2: few-failure adaptation with unit-valid conformal intervals.
Protocol: gates/GATE_H1_H2.md (frozen before any run).
Usage: python -I gates/h1h2/gate_h1h2.py selftest | run | verdict
"""
import argparse
import copy
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1g2"))
import gate_g1g2 as G  # noqa: E402

torch.set_num_threads(8)
ALPHA = 0.10
KS = (10, 16)
N_LAB_MAX = 16
FT = dict(lr=3e-4, batch=128, epochs=20)
RES = "results"
FIELDS = ["domain", "fold", "seed", "k", "method", "cov_unit", "width_unit", "cov_pooled",
          "width_pooled", "n_eval_units", "n_eval_windows", "n_inf"]


# ------------------------------------------------------------------ building blocks
def finetune(m0, Xw, yw, yscale, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = copy.deepcopy(m0)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=FT["lr"])
    X, y = torch.from_numpy(Xw), torch.from_numpy(yw / yscale)
    for _ in range(FT["epochs"]):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), FT["batch"]):
            b = perm[i : i + FT["batch"]]
            opt.zero_grad()
            G.pinball(m(X[b]), y[b]).backward()
            opt.step()
    m.eval()
    return m


def wquant_upper(vals_list, w_list, k, alpha=ALPHA, chunk=1024):
    """Row-wise weighted (1-alpha) quantile with an extra point mass 1/(k+1) at +inf.
    vals_list[i]: (n_eval, m_i) values for fold i; w_list[i]: scalar weight per value of fold i."""
    n = vals_list[0].shape[0]
    w = np.concatenate([np.full(v.shape[1], wi) for v, wi in zip(vals_list, w_list)])
    out = np.empty(n)
    target = 1 - alpha
    for s in range(0, n, chunk):
        V = np.concatenate([v[s : s + chunk] for v in vals_list], 1)
        o = np.argsort(V, 1)
        cw = np.cumsum(w[o], 1)
        ok = cw >= target - 1e-12
        has = ok.any(1)
        idx = np.argmax(ok, 1)
        res = np.full(len(V), np.inf)
        rows = np.where(has)[0]
        res[rows] = V[rows, o[rows, idx[rows]]]
        out[s : s + chunk] = res
    return out


def hj_plus(LO, HI, scores, k):
    """Hierarchical jackknife+ interval. LO/HI: lists of (n_eval,) fold predictions;
    scores: list of (m_i,) out-of-fold scores of held-out unit i."""
    w = [1.0 / ((k + 1) * len(s)) for s in scores]
    up = wquant_upper([HI[i][:, None] + scores[i][None, :] for i in range(k)], w, k)
    lo = -wquant_upper([-(LO[i][:, None] - scores[i][None, :]) for i in range(k)], w, k)
    return lo, up


def metrics(L, H, y, u):
    inside = (y >= L) & (y <= H)
    width = H - L
    units = np.unique(u)
    cu = np.mean([inside[u == v].mean() for v in units])
    wu = np.mean([width[u == v].mean() for v in units])
    return dict(cov_unit=float(cu), width_unit=float(wu), cov_pooled=float(inside.mean()),
                width_pooled=float(width.mean()), n_eval_units=len(units), n_eval_windows=len(y),
                n_inf=int(np.sum(~np.isfinite(width))))


# ------------------------------------------------------------------ one fold
def run_fold(domain, d, name, src, tgt, seed, cfg, ks=KS):
    X = d["X"].copy()
    if domain == "battery":
        for side in (src, tgt):
            mu, sd = G.zscore_side(d["X"], d["unit"], side)
            ms = np.isin(d["unit"], side)
            X[ms] = (d["X"][ms] - mu) / sd
    W, st, pad = cfg["window"], cfg["stride"], cfg["pad"]

    def win(units):
        return G.windows(X, d["y"], d["unit"], np.asarray(units), W, st, pad)

    rng = np.random.default_rng(1000 + seed)
    sp = rng.permutation(src)
    ncal = max(2, int(round(0.2 * len(sp))))
    Xtr, ytr, _ = win(sp[ncal:])
    ys = float(ytr.max()) if ytr.max() > 0 else 1.0
    m0 = G.train(Xtr, ytr, cfg["epochs"], seed, ys)

    tp = np.random.default_rng(2000 + seed).permutation(tgt)
    Xe, ye, ue = win(tp[N_LAB_MAX:])
    lo0, hi0 = G.predict(m0, Xe, ys)
    rows = []
    for k in ks:
        lab = tp[:k]
        base = dict(domain=domain, fold=name, seed=seed, k=k)
        # recal
        Xl, yl, _ = win(lab)
        l, h = G.predict(m0, Xl, ys)
        q = G.cqr_q(l, h, yl)
        rows.append({**base, "method": "recal", **metrics(lo0 - q, hi0 + q, ye, ue)})
        # leave-one-unit-out fine-tunes
        LO, HI, S = [], [], []
        for j, u in enumerate(lab):
            Xr, yr, _ = win(lab[lab != u])
            Xu, yu, _ = win([u])
            mj = finetune(m0, Xr, yr, ys, 10_000 * seed + 100 * k + j)
            l, h = G.predict(mj, Xu, ys)
            S.append(np.maximum(l - yu, yu - h))
            l, h = G.predict(mj, Xe, ys)
            LO.append(l); HI.append(h)
        s_all = np.concatenate(S)
        n = len(s_all)
        kk = int(np.ceil((n + 1) * (1 - ALPHA)))
        q = np.inf if kk > n else np.sort(s_all)[kk - 1]
        rows.append({**base, "method": "xft_pooled",
                     **metrics(np.mean(LO, 0) - q, np.mean(HI, 0) + q, ye, ue)})
        L, H = hj_plus(LO, HI, S, k)
        rows.append({**base, "method": "xft_hj+", **metrics(L, H, ye, ue)})
    return rows


# ------------------------------------------------------------------ driver
def run(out_csv, domains=("cmapss", "battery"), seeds=(0, 1, 2)):
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {(r["domain"], r["fold"], r["seed"]) for r in csv.DictReader(f)}
    new = not os.path.exists(out_csv)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for domain in domains:
            d = G.load(domain)
            for name, src, tgt in G.folds(domain, d):
                for seed in seeds:
                    if (domain, name, str(seed)) in done:
                        continue
                    t0 = time.time()
                    rows = run_fold(domain, d, name, src, tgt, seed, G.CFG[domain])
                    for r in rows:
                        wr.writerow(r)
                    f.flush()
                    msg = " ".join(f"k{r['k']}:{r['method']}={r['cov_unit']:.3f}/{r['width_unit']:.3g}" for r in rows)
                    print(f"{domain} {name} seed{seed} {msg} ({time.time()-t0:.0f}s)", flush=True)


def verdict(in_csv, out_json):
    with open(in_csv) as f:
        R = list(csv.DictReader(f))
    out, h1, h2 = {}, True, True
    complete = True
    for dm in ("cmapss", "battery"):
        rr = [r for r in R if r["domain"] == dm]
        n = {m: sum(r["method"] == m for r in rr) for m in ("recal", "xft_pooled", "xft_hj+")}
        complete &= all(v == 18 for v in n.values())

        def mean(m, key):
            return float(np.mean([float(r[key]) for r in rr if r["method"] == m]))
        folds = sorted({r["fold"] for r in rr})
        fold_cov = {fo: float(np.mean([float(r["cov_unit"]) for r in rr
                                        if r["method"] == "xft_hj+" and r["fold"] == fo])) for fo in folds}
        a = dict(n_runs=n,
                 **{f"{m}_{key}": mean(m, key) for m in ("recal", "xft_pooled", "xft_hj+")
                    for key in ("cov_unit", "width_unit", "cov_pooled", "width_pooled")},
                 hj_fold_cov=fold_cov, hj_n_inf=int(sum(int(r["n_inf"]) for r in rr if r["method"] == "xft_hj+")))
        a["h1_ratio"] = a["xft_pooled_width_unit"] / a["recal_width_unit"]
        a["h2_ratio"] = a["xft_hj+_width_unit"] / a["recal_width_unit"]
        a["h1_pass"] = a["h1_ratio"] <= 0.75
        a["h2_cov_pass"] = a["xft_hj+_cov_unit"] >= 0.88
        a["h2_worst_pass"] = min(fold_cov.values()) >= 0.80
        a["h2_width_pass"] = a["h2_ratio"] <= 0.85
        a["h2_pass"] = a["h2_cov_pass"] and a["h2_worst_pass"] and a["h2_width_pass"]
        h1 &= a["h1_pass"]; h2 &= a["h2_pass"]
        out[dm] = a
    res = dict(domains=out, H1_pass=bool(h1), H2_pass=bool(h2), complete=bool(complete))
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


def selftest():
    import tempfile
    ok = True
    # unit check of the weighted quantile: k=10 units, each one score value i (i=1..10)
    k = 10
    vals = [np.full((1, 3), float(i + 1)) for i in range(k)]
    w = [1.0 / ((k + 1) * 3)] * k
    q = wquant_upper(vals, w, k)[0]  # need cum >= 0.9: 9 units give 9/11=0.818, 10 give 0.909 -> 10
    print("wquant check (expect 10):", q); ok &= q == 10.0
    q8 = wquant_upper(vals[:8], [1.0 / (9 * 3)] * 8, 8)[0]
    print("wquant k=8 (expect inf):", q8); ok &= np.isinf(q8)
    # synthetic run: exchangeable units within the target condition
    res = {"recal": [], "xft_pooled": [], "xft_hj+": []}
    for shift in (False, True):
        for seed in (0, 1):
            d = G.synthetic(shift, 70, 300 + seed)
            cfg = dict(window=10, stride=2, epochs=15, pad=False)
            src = np.where(d["unit_cond"] == 0)[0]; tgt = np.where(d["unit_cond"] == 1)[0]
            for r in run_fold("synthetic", d, "B", src, tgt, seed, cfg):
                res[r["method"]].append((shift, r["cov_unit"], r["width_unit"]))
    for m, v in res.items():
        for sh in (False, True):
            c = np.mean([x[1] for x in v if x[0] == sh]); wd = np.mean([x[2] for x in v if x[0] == sh])
            print(f"selftest {m:10s} shift={sh}: cov_unit={c:.3f} width={wd:.1f}")
    hj = [x[1] for x in res["xft_hj+"]]
    ok &= np.mean(hj) >= 0.85 and all(np.isfinite([x[2] for x in res["xft_hj+"]]))
    print("SELFTEST", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "verdict"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "run":
        run(os.path.join(RES, "h1_h2_runs.csv"))
    else:
        verdict(os.path.join(RES, "h1_h2_runs.csv"), os.path.join(RES, "h1_h2_verdict.json"))
