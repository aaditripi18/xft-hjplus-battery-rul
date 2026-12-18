"""Confirmatory battery gates C1-C4. Protocol: gates/GATE_BATTERY_PROTOCOL.md (frozen).
Run from the project root:
  python -I gates/battery/gate_conf.py selftest      # synthetic data + statistics checks
  python -I gates/battery/gate_conf.py dryrun        # software check on the exploratory Severson cohort
  python -I gates/battery/gate_conf.py folds         # print and save the fold list (no model)
  python -I gates/battery/gate_conf.py run           # the single confirmatory run (resumable)
  python -I gates/battery/gate_conf.py verdict
"""
import argparse
import copy
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "g1g2"))
sys.path.insert(0, os.path.join(HERE, "..", "h1h2"))
import gate_g1g2 as G  # noqa: E402
import gate_h1h2 as H  # noqa: E402

torch.set_num_threads(8)
ALPHA = 0.10
Z90 = 1.6448536269514722
KS = (10, 16)
N_LAB_MAX = 16
MIN_TGT, MIN_SRC = 22, 20
SEEDS = (0, 1, 2, 3, 4)
CFG = dict(window=20, stride=5, epochs=30, pad=False)
FT = dict(lr=3e-4, batch=128, epochs=20)
N_ENS, MC_PASSES, P_DROP = 5, 50, 0.1
CACHE, RES = "data_cache", "results"
METHODS = ["P_XFT-HJ+", "B1_QR-src", "B2_CQR-src", "B3_WCQR-src", "B4_CQR-recal", "B5_DE-ft",
           "B6_MCD-ft", "B7_QR-ft", "B8_CQR-ft-split", "B9_CQR-tgt", "A1_XFT-pooled"]
GATED = METHODS[:10]
FIELDS = ["fold", "ftype", "tchem", "seed", "k", "method", "picp", "mpiw", "is", "rmse", "mae",
          "picp_pooled", "mpiw_pooled", "is_pooled", "n_eval_cells", "n_eval_windows", "n_inf"]


# ------------------------------------------------------------------ models
def predict3(m, Xw, ys):
    out = []
    with torch.no_grad():
        for i in range(0, len(Xw), 4096):
            out.append(m(torch.from_numpy(Xw[i:i + 4096])).numpy())
    q = np.sort(np.vstack(out), 1) * ys
    return q[:, 0], q[:, 1], q[:, 2]


class GCNN(nn.Module):
    """Same trunk as the quantile CNN; head gives (mean, log-variance). Optional dropout."""

    def __init__(self, F, p=0.0):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(F, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(32, 64), nn.ReLU(), nn.Dropout(p), nn.Linear(64, 2))

    def forward(self, x):
        o = self.head(self.trunk(x.transpose(1, 2)))
        return o[:, 0], o[:, 1].clamp(-12, 6)


def gnll(mu, lv, y):
    return (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()


def fit_gauss(m, Xw, yw, ys, seed, lr, batch, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    X, y = torch.from_numpy(Xw), torch.from_numpy(yw / ys)
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            mu, lv = m(X[b])
            gnll(mu, lv, y[b]).backward()
            opt.step()
    m.eval()
    return m


def gauss_pred(m, Xw, ys, passes=1):
    """Returns per-pass means and variances, shape (passes, n). passes>1 keeps dropout active."""
    if passes > 1:
        m.train()
    mus, vs = [], []
    with torch.no_grad():
        X = torch.from_numpy(Xw)
        for _ in range(passes):
            a, b = [], []
            for i in range(0, len(X), 4096):
                mu, lv = m(X[i:i + 4096])
                a.append(mu.numpy()); b.append(lv.exp().numpy())
            mus.append(np.concatenate(a) * ys); vs.append(np.concatenate(b) * ys * ys)
    m.eval()
    return np.array(mus), np.array(vs)


def mixture_interval(mus, vs):
    mean = mus.mean(0)
    var = vs.mean(0) + mus.var(0)
    sd = np.sqrt(var)
    return mean - Z90 * sd, mean, mean + Z90 * sd


# ------------------------------------------------------------------ conformal pieces
def cqr_q(lo, hi, y):
    return G.cqr_q(lo, hi, y)


def domain_feats(Xw):
    return np.concatenate([Xw.mean(1), Xw[:, -1, :]], 1).astype(np.float64)


def domain_classifier(F0, F1, seed):
    """Logistic regression (L2 1e-3), LBFGS; returns a function x -> P(target|x)."""
    torch.manual_seed(seed)
    F = np.vstack([F0, F1])
    mu, sd = F.mean(0), F.std(0) + 1e-8
    Xt = torch.tensor((F - mu) / sd)
    yt = torch.tensor(np.r_[np.zeros(len(F0)), np.ones(len(F1))])
    w = torch.zeros(F.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + 1e-3 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w_, b_ = w.detach().numpy(), b.detach().numpy()
    return lambda Fx: 1.0 / (1.0 + np.exp(-(((Fx - mu) / sd) @ w_ + b_)))


def weighted_q(scores, w_cal, w_test, alpha=ALPHA):
    """Tibshirani et al. (2019) weighted quantile with test-point mass at +inf, per test point."""
    o = np.argsort(scores)
    s, cw = scores[o], np.cumsum(w_cal[o])
    W = cw[-1]
    need = (1 - alpha) * (W + w_test)
    idx = np.searchsorted(cw, need - 1e-12, side="left")
    q = np.full(len(w_test), np.inf)
    ok = idx < len(s)
    q[ok] = s[idx[ok]]
    return q


# ------------------------------------------------------------------ metrics
def metrics(L, M, U, y, u):
    inside = (y >= L) & (y <= U)
    width = U - L
    with np.errstate(invalid="ignore"):
        isc = width + (2 / ALPHA) * (L - y) * (y < L) + (2 / ALPHA) * (y - U) * (y > U)
    err = M - y
    cells = np.unique(u)
    per = lambda a: float(np.mean([a[u == c].mean() for c in cells]))  # noqa: E731
    return dict(picp=per(inside.astype(float)), mpiw=per(width), **{"is": per(isc)},
                rmse=float(np.mean([np.sqrt(np.mean(err[u == c] ** 2)) for c in cells])),
                mae=per(np.abs(err)), picp_pooled=float(inside.mean()), mpiw_pooled=float(width.mean()),
                is_pooled=float(isc.mean()), n_eval_cells=len(cells), n_eval_windows=len(y),
                n_inf=int(np.sum(~np.isfinite(width))))


# ------------------------------------------------------------------ one block set (fold, seed)
def run_fold(d, fold, seed, ks=KS, cfg=CFG, n_ens=N_ENS, mc=MC_PASSES):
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
    m0 = G.train(Xtr, ytr, cfg["epochs"], seed, ys)

    tp = np.random.default_rng(2000 + seed).permutation(tgt)
    Xe, ye, ue = win(tp[N_LAB_MAX:])
    Xall_t, _, _ = win(tp)  # unlabelled target windows (covariates only) for B3
    lo0, md0, hi0 = predict3(m0, Xe, ys)

    # source-only baselines (independent of k)
    lc, _, hc = predict3(m0, Xc, ys)
    q_src = cqr_q(lc, hc, yc)
    s_cal = np.maximum(lc - yc, yc - hc)
    clf = domain_classifier(domain_feats(Xc), domain_feats(Xall_t), seed)
    pc, pe = clf(domain_feats(Xc)), clf(domain_feats(Xe))
    wc = np.clip(pc / (1 - pc + 1e-12), 0.01, 100)
    we = np.clip(pe / (1 - pe + 1e-12), 0.01, 100)
    q_w = weighted_q(s_cal, wc, we)
    src_rows = {
        "B1_QR-src": metrics(lo0, md0, hi0, ye, ue),
        "B2_CQR-src": metrics(lo0 - q_src, md0, hi0 + q_src, ye, ue),
        "B3_WCQR-src": metrics(lo0 - q_w, md0, hi0 + q_w, ye, ue),
    }
    # Gaussian source models for B5/B6
    F = Xtr.shape[2]
    ens = [fit_gauss(GCNN(F), Xtr, ytr, ys, 100 * seed + j, 1e-3, 256, cfg["epochs"]) for j in range(n_ens)]
    mcd = fit_gauss(GCNN(F, P_DROP), Xtr, ytr, ys, 100 * seed + 50, 1e-3, 256, cfg["epochs"])

    rows = []
    for k in ks:
        lab = tp[:k]
        half = int(math.ceil(k / 2))
        base = dict(fold=fold["name"], ftype=fold["ftype"], tchem=fold["tchem"], seed=seed, k=k)
        res = dict(src_rows)
        Xl, yl, _ = win(lab)
        # B4 recal
        l, _, h = predict3(m0, Xl, ys)
        q = cqr_q(l, h, yl)
        res["B4_CQR-recal"] = metrics(lo0 - q, md0, hi0 + q, ye, ue)
        # P and A1: leave-one-cell-out fine-tunes
        LO, MD, HI, S = [], [], [], []
        for j, c in enumerate(lab):
            Xr, yr, _ = win(lab[lab != c])
            Xu, yu, _ = win([c])
            mj = H.finetune(m0, Xr, yr, ys, 10_000 * seed + 100 * k + j)
            l, _, h = predict3(mj, Xu, ys)
            S.append(np.maximum(l - yu, yu - h))
            l, md, h = predict3(mj, Xe, ys)
            LO.append(l); MD.append(md); HI.append(h)
        md_bar = np.mean(MD, 0)
        L, U = H.hj_plus(LO, HI, S, k)
        res["P_XFT-HJ+"] = metrics(L, md_bar, U, ye, ue)
        s_all = np.concatenate(S)
        n = len(s_all)
        kk = int(np.ceil((n + 1) * (1 - ALPHA)))
        qp = np.inf if kk > n else np.sort(s_all)[kk - 1]
        res["A1_XFT-pooled"] = metrics(np.mean(LO, 0) - qp, md_bar, np.mean(HI, 0) + qp, ye, ue)
        # B7 QR-ft
        mf = H.finetune(m0, Xl, yl, ys, 10_000 * seed + 100 * k + 90)
        res["B7_QR-ft"] = metrics(*predict3(mf, Xe, ys), ye, ue)
        # B8 CQR-ft-split
        Xa, ya, _ = win(lab[:half]); Xb, yb, _ = win(lab[half:])
        ms_ = H.finetune(m0, Xa, ya, ys, 10_000 * seed + 100 * k + 91)
        l, _, h = predict3(ms_, Xb, ys)
        q = cqr_q(l, h, yb)
        l, md, h = predict3(ms_, Xe, ys)
        res["B8_CQR-ft-split"] = metrics(l - q, md, h + q, ye, ue)
        # B9 CQR-tgt (from scratch on target half)
        ysa = float(ya.max()) if len(ya) and ya.max() > 0 else 1.0
        mt = G.train(Xa, ya, cfg["epochs"], 10_000 * seed + 100 * k + 92, ysa)
        l, _, h = predict3(mt, Xb, ysa)
        q = cqr_q(l, h, yb)
        l, md, h = predict3(mt, Xe, ysa)
        res["B9_CQR-tgt"] = metrics(l - q, md, h + q, ye, ue)
        # B5 DE-ft
        mus, vs = [], []
        for j, e in enumerate(ens):
            ej = fit_gauss(copy.deepcopy(e), Xl, yl, ys, 10_000 * seed + 100 * k + 60 + j,
                           FT["lr"], FT["batch"], FT["epochs"])
            a, b = gauss_pred(ej, Xe, ys)
            mus.append(a[0]); vs.append(b[0])
        res["B5_DE-ft"] = metrics(*mixture_interval(np.array(mus), np.array(vs)), ye, ue)
        # B6 MCD-ft
        mj = fit_gauss(copy.deepcopy(mcd), Xl, yl, ys, 10_000 * seed + 100 * k + 70,
                       FT["lr"], FT["batch"], FT["epochs"])
        torch.manual_seed(10_000 * seed + 100 * k + 71)
        a, b = gauss_pred(mj, Xe, ys, passes=mc)
        res["B6_MCD-ft"] = metrics(*mixture_interval(a, b), ye, ue)
        for mth in METHODS:
            rows.append({**base, "method": mth, **res[mth]})
    return rows


# ------------------------------------------------------------------ folds (section 3)
def make_folds(d):
    cohort, chem, cond = d["unit_cohort"], d["unit_chem"], d["unit_condname"]
    units = np.arange(len(cohort))
    folds, log = [], []

    def add(name, ftype, tchem, src_mask, tgt_mask):
        src, tgt = units[src_mask], units[tgt_mask]
        if len(tgt) < MIN_TGT:
            log.append(f"{name}: target has {len(tgt)} cells < {MIN_TGT}, not eligible"); return
        if len(src) < MIN_SRC:
            log.append(f"{name}: source has {len(src)} cells < {MIN_SRC}, dropped"); return
        folds.append(dict(name=name, ftype=ftype, tchem=tchem, src=src.tolist(), tgt=tgt.tolist()))
        log.append(f"{name}: source {len(src)} cells, target {len(tgt)} cells")

    zhu = cohort == "zhu"
    for ch in ("NCA", "NCM"):
        for c in sorted(set(cond[zhu & (chem == ch)])):
            t = zhu & (chem == ch) & (cond == c)
            add(f"T:{c}", "T", ch, zhu & (chem == ch) & (cond != c), t)
    for ch, other in (("NCM", "NCA"), ("NCA", "NCM")):
        for c in sorted(set(cond[zhu & (chem == ch)])):
            t = zhu & (chem == ch) & (cond == c)
            add(f"C:{other}->{c}", "C", ch, zhu & (chem == other), t)
    add("L:severson->ma", "L", "LFP", cohort == "severson", cohort == "ma")
    groups = {g: sum(f["tchem"] == g for f in folds) for g in ("NCA", "NCM", "LFP")}
    runnable = len(folds) >= 3 and all(v > 0 for v in groups.values())
    log.append(f"folds={len(folds)} per target chemistry={groups} minimum design met={runnable}")
    return folds, log, groups


def load_conf(path=os.path.join(CACHE, "battery_conf.npz")):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ statistics (numpy only)
def wilcoxon_exact_greater(x):
    """One-sided exact Wilcoxon signed-rank p-value for H1: median(x) > 0. Zeros dropped, mid-ranks
    for ties (exact distribution computed on doubled integer ranks)."""
    x = np.asarray(x, float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0, 0.0
    a = np.abs(x)
    order = np.argsort(a)
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r2 = np.round(2 * r).astype(int)
    tplus = int(r2[x > 0].sum())
    tot = int(r2.sum())
    dist = np.zeros(tot + 1)
    dist[0] = 1.0
    for v in r2:
        dist[v:] = dist[v:] + dist[:-v].copy()  # ranks are >= 1, so v > 0
    dist /= dist.sum()
    p = float(dist[tplus:].sum())
    return p, tplus / 2.0


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[idx]))
        adj[idx] = run
    return adj


def gammainc_upper_reg(s, x):
    """Q(s, x) = Gamma(s, x)/Gamma(s): series for x < s+1, continued fraction otherwise."""
    if x <= 0:
        return 1.0
    if x < s + 1:
        term = summ = 1.0 / s
        a = s
        for _ in range(10000):
            a += 1
            term *= x / a
            summ += term
            if abs(term) < abs(summ) * 1e-15:
                break
        return max(0.0, 1.0 - summ * math.exp(-x + s * math.log(x) - math.lgamma(s)))
    b = x + 1 - s
    c, dd = 1e300, 1.0 / b
    h = dd
    for i in range(1, 10000):
        an = -i * (i - s)
        b += 2
        dd = an * dd + b
        dd = 1e-300 if abs(dd) < 1e-300 else dd
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        dd = 1.0 / dd
        de = dd * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(-x + s * math.log(x) - math.lgamma(s)) * h


def chi2_sf(x, df):
    return gammainc_upper_reg(df / 2.0, x / 2.0)


def friedman(M):
    """M: blocks x methods (lower is better). Returns chi2, p, mean ranks (1 = best)."""
    n, k = M.shape
    R = np.zeros_like(M, dtype=float)
    for i in range(n):
        o = np.argsort(M[i], kind="mergesort")
        r = np.empty(k)
        v = M[i][o]
        j = 0
        while j < k:
            e = j
            while e + 1 < k and v[e + 1] == v[j]:
                e += 1
            r[o[j:e + 1]] = (j + e) / 2 + 1
            j = e + 1
        R[i] = r
    Rj = R.sum(0)
    chi2 = 12.0 / (n * k * (k + 1)) * np.sum(Rj ** 2) - 3 * n * (k + 1)
    return float(chi2), chi2_sf(float(chi2), k - 1), (Rj / n)


def boot_ci(groups, stat, n_boot=10000, seed=0):
    """Two-level percentile bootstrap: resample folds, then blocks within each fold.
    groups: list of per-fold arrays of block records; stat: function(list of arrays) -> float."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        samp = [groups[i][rng.integers(len(groups[i]), size=len(groups[i]))] for i in pick]
        vals.append(stat(samp))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ drivers
def run(d, folds, out_csv, seeds=SEEDS, **kw):
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            done = {(r["fold"], r["seed"]) for r in csv.DictReader(f)}
    new = not os.path.exists(out_csv)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for fold in folds:
            for seed in seeds:
                if (fold["name"], str(seed)) in done:
                    continue
                t0 = time.time()
                rows = run_fold(d, fold, seed, **kw)
                for r in rows:
                    wr.writerow(r)
                f.flush()
                msg = " ".join(f"k{r['k']}:{r['method'].split('_')[0]}={r['picp']:.2f}/{r['mpiw']:.3g}"
                               for r in rows if r["method"] in ("P_XFT-HJ+", "B4_CQR-recal"))
                print(f"{fold['name']} seed{seed} {msg} ({time.time() - t0:.0f}s)", flush=True)


def verdict(in_csv, out_json, groups_expected):
    with open(in_csv) as f:
        R = list(csv.DictReader(f))
    for r in R:
        for key in ("picp", "mpiw", "is", "rmse", "mae"):
            r[key] = float(r[key])
    blocks = sorted({(r["fold"], r["seed"], r["k"]) for r in R})
    get = {(r["fold"], r["seed"], r["k"], r["method"]): r for r in R}
    tchem = {r["fold"]: r["tchem"] for r in R}
    complete = all((b + (m,)) in get for b in blocks for m in METHODS)

    def arr(m, key, sel=None):
        return np.array([get[b + (m,)][key] for b in blocks if sel is None or sel(b)])
    out = dict(n_blocks=len(blocks), complete=bool(complete), folds=sorted(tchem))
    summ = {m: {key: float(np.mean(arr(m, key))) for key in ("picp", "mpiw", "is", "rmse", "mae")} for m in METHODS}
    out["summary"] = summ
    # C1
    fold_picp = {fo: float(np.mean(arr("P_XFT-HJ+", "picp", lambda b, fo=fo: b[0] == fo))) for fo in tchem}
    c1 = summ["P_XFT-HJ+"]["picp"] >= 0.88 and min(fold_picp.values()) >= 0.80
    out["C1"] = dict(picp=summ["P_XFT-HJ+"]["picp"], fold_picp=fold_picp, passed=bool(c1))
    # C2
    ratio = {}
    for g in ("NCA", "NCM", "LFP"):
        sel = lambda b, g=g: tchem[b[0]] == g  # noqa: E731
        a, b_ = arr("P_XFT-HJ+", "mpiw", sel), arr("B4_CQR-recal", "mpiw", sel)
        ratio[g] = float(a.mean() / b_.mean()) if len(a) else None
    overall = summ["P_XFT-HJ+"]["mpiw"] / summ["B4_CQR-recal"]["mpiw"]
    present = [v for v in ratio.values() if v is not None]
    c2 = (overall <= 0.85 and sum(v <= 0.85 for v in present) >= 2 and len(present) == 3
          and all(v <= 1.0 for v in present) and all(groups_expected.get(g, 0) > 0 for g in ratio))
    out["C2"] = dict(overall_ratio=overall, group_ratio=ratio, passed=bool(c2))
    # C3
    M = np.array([[get[b + (m,)]["is"] for m in GATED] for b in blocks])
    M = np.where(np.isfinite(M), M, 1e300)
    chi2, pf, ranks = friedman(M)
    lp = np.log(M[:, 0])
    wil = {}
    ps = []
    for j, m in enumerate(GATED[1:], start=1):
        p, t = wilcoxon_exact_greater(np.log(M[:, j]) - lp)
        wil[m] = dict(p=p, T_plus=t, mean_log_ratio_P_over_B=float(np.mean(lp - np.log(M[:, j]))))
        ps.append(p)
    adj = holm(ps)
    for (m, v), a in zip(wil.items(), adj):
        v["p_holm"] = float(a)
    best = int(np.argmin(ranks)) == 0
    c3 = pf < 0.05 and best and all(v["p_holm"] < 0.05 for v in wil.values())
    out["C3"] = dict(friedman_chi2=chi2, friedman_p=pf, mean_ranks=dict(zip(GATED, map(float, ranks))),
                     wilcoxon=wil, passed=bool(c3))
    # fold-level robustness
    fl = {}
    for m in GATED[1:]:
        wins = 0
        for fo in tchem:
            sel = [i for i, b in enumerate(blocks) if b[0] == fo]
            wins += np.mean(lp[sel] - np.log(M[sel, GATED.index(m)])) < 0
        fl[m] = f"{int(wins)}/{len(tchem)}"
    out["fold_level_wins_P"] = fl
    # C4
    best_b = min(summ[m]["rmse"] for m in ("B5_DE-ft", "B6_MCD-ft", "B7_QR-ft", "B8_CQR-ft-split", "B9_CQR-tgt"))
    c4 = summ["P_XFT-HJ+"]["rmse"] <= summ["B4_CQR-recal"]["rmse"] and summ["P_XFT-HJ+"]["rmse"] <= 1.10 * best_b
    out["C4"] = dict(rmse_P=summ["P_XFT-HJ+"]["rmse"], rmse_B4=summ["B4_CQR-recal"]["rmse"],
                     best_rmse_B5_B9=best_b, passed=bool(c4))
    # bootstrap CIs
    idx = {fo: np.array([i for i, b in enumerate(blocks) if b[0] == fo]) for fo in tchem}
    grp = list(idx.values())
    picp = arr("P_XFT-HJ+", "picp"); wp = arr("P_XFT-HJ+", "mpiw"); w4 = arr("B4_CQR-recal", "mpiw")
    ci = {"picp_P": boot_ci(grp, lambda s: float(np.mean(picp[np.concatenate(s)]))),
          "mpiw_ratio_P_B4": boot_ci(grp, lambda s: float(wp[np.concatenate(s)].mean() / w4[np.concatenate(s)].mean()))}
    for j, m in enumerate(GATED[1:], start=1):
        dl = lp - np.log(M[:, j])
        ci[f"log_is_ratio_P_{m}"] = boot_ci(grp, lambda s, dl=dl: float(np.mean(dl[np.concatenate(s)])))
    out["ci95"] = ci
    out["CONFIRMED"] = bool(c1 and c2 and c3 and c4 and complete)
    out["verdict"] = "CONFIRMED" if out["CONFIRMED"] else "NOT CONFIRMED"
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("n_blocks", "complete", "verdict")}, indent=2))
    for c in ("C1", "C2", "C3", "C4"):
        print(c, "PASS" if out[c]["passed"] else "FAIL")
    return out


# ------------------------------------------------------------------ self-test
def selftest():
    ok = True
    # statistics against known values
    p, _ = wilcoxon_exact_greater(np.arange(1, 11, dtype=float))  # all positive, n=10 -> 1/1024
    print("wilcoxon n=10 all positive (expect 0.000977):", round(p, 6)); ok &= abs(p - 1 / 1024) < 1e-9
    p, _ = wilcoxon_exact_greater(np.array([1.0, -2, 3, 4, 5]))  # T+=13 of 15, n=5 -> P(T>=13)=3/32
    print("wilcoxon n=5 T+=13 (expect 0.09375):", round(p, 6)); ok &= abs(p - 3 / 32) < 1e-9
    print("chi2_sf(3.841459,1) (expect 0.05):", round(chi2_sf(3.841459, 1), 6)); ok &= abs(chi2_sf(3.841459, 1) - 0.05) < 1e-5
    print("chi2_sf(16.918978,9) (expect 0.05):", round(chi2_sf(16.918978, 9), 6)); ok &= abs(chi2_sf(16.918978, 9) - 0.05) < 1e-5
    print("chi2_sf(40,9) (expect 7.5985e-6, numerical integration):", chi2_sf(40.0, 9)); ok &= abs(chi2_sf(40.0, 9) - 7.5985e-6) < 1e-9
    a = holm([0.01, 0.04, 0.03]); print("holm (expect .03 .06 .06):", a); ok &= np.allclose(a, [0.03, 0.06, 0.06])
    M = np.array([[1, 2, 3], [1, 3, 2], [1, 2, 3], [2, 1, 3]], float)
    chi2, pf, rk = friedman(M); print("friedman chi2 (expect 4.5):", chi2, rk); ok &= abs(chi2 - 4.5) < 1e-9
    s = np.array([1.0, 2, 3, 4]); q = weighted_q(s, np.ones(4), np.array([1.0, 0.01]))
    print("weighted_q (expect inf, 4):", q); ok &= np.isinf(q[0]) and q[1] == 4.0
    # synthetic end-to-end, small settings
    covP = []
    for seed in (0, 1):
        dd = G.synthetic(True, 40, 700 + seed)
        fold = dict(name="syn", ftype="T", tchem="NCA", src=np.where(dd["unit_cond"] == 0)[0].tolist(),
                    tgt=np.where(dd["unit_cond"] == 1)[0].tolist())
        rows = run_fold(dd, fold, seed, cfg=dict(window=10, stride=2, epochs=10, pad=False), n_ens=2, mc=10)
        for r in rows:
            print(f"selftest seed{seed} k{r['k']} {r['method']:16s} picp={r['picp']:.3f} mpiw={r['mpiw']:.1f} "
                  f"is={r['is']:.1f} rmse={r['rmse']:.1f} inf={r['n_inf']}")
        covP += [r["picp"] for r in rows if r["method"] == "P_XFT-HJ+"]
        ok &= all(r["n_inf"] == 0 for r in rows if r["method"] != "B3_WCQR-src")
        ok &= len(rows) == len(METHODS) * len(KS)
    print("P mean picp (expect >= 0.85):", np.mean(covP)); ok &= np.mean(covP) >= 0.85
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def severson_dry(seeds=(0,)):
    """Software check only, on the exploratory cohort: batch 2017-05-12 + 2017-06-30 -> batch 2018-04-12."""
    d = load_conf(os.path.join(CACHE, "severson_conf.npz"))
    b = d["unit_condname"]
    fold = dict(name="DRY:severson", ftype="dry", tchem="LFP",
                src=np.where(b != "2018-04-12")[0].tolist(), tgt=np.where(b == "2018-04-12")[0].tolist())
    out = os.path.join(RES, "battery_dryrun_severson.csv")
    if os.path.exists(out):
        os.remove(out)
    run(d, [fold], out, seeds=seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "dryrun", "folds", "run", "verdict"])
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif a.cmd == "dryrun":
        severson_dry()
    else:
        d = load_conf()
        folds, log, groups = make_folds(d)
        if a.cmd == "folds":
            os.makedirs(RES, exist_ok=True)
            with open(os.path.join(RES, "battery_conf_folds.json"), "w") as f:
                json.dump(dict(log=log, groups=groups, folds=folds), f, indent=1)
            print("\n".join(log))
        elif a.cmd == "run":
            print("\n".join(log), flush=True)
            run(d, folds, os.path.join(RES, "battery_conf_runs.csv"))
        else:
            verdict(os.path.join(RES, "battery_conf_runs.csv"), os.path.join(RES, "battery_conf_verdict.json"), groups)
