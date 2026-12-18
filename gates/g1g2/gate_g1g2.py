"""Gates G1 and G2 (protocol: gates/GATE_G1_G2.md). Run from the project root.

  python -I gates/g1g2/gate_g1g2.py selftest
  python -I gates/g1g2/gate_g1g2.py run [--domains cmapss xjtu battery] [--seeds 0 1 2]
  python -I gates/g1g2/gate_g1g2.py verdict
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

ALPHA = 0.10
TAUS = (0.05, 0.50, 0.95)
CACHE = "data_cache"
RES = "results"

CFG = {
    "cmapss": dict(window=30, stride=1, epochs=30, pad=False),
    "xjtu": dict(window=10, stride=1, epochs=60, pad=True),
    "battery": dict(window=20, stride=5, epochs=30, pad=False),
}
CMAPSS_DEV = [(0, 1), (1, 0), (0, 2)]  # FD001->FD002, FD002->FD001, FD001->FD003


# ------------------------------------------------------------------ data
def load(domain):
    z = np.load(os.path.join(CACHE, f"{domain}.npz"))
    return {k: z[k] for k in z.files}


def windows(X, y, unit, units, W, stride, pad):
    """Windows ending at every `stride`-th step, counted back from each unit's last step.
    pad=False: units shorter than W are skipped. pad=True: the first row is repeated W-1 times
    on the left so every real step can end a window."""
    xs, ys, us = [], [], []
    for u in units:
        idx = np.where(unit == u)[0]
        Xu, yu = X[idx], y[idx]
        T = len(idx)
        if pad:
            Xp = np.vstack([np.repeat(Xu[:1], W - 1, 0), Xu])
            for e in range(T - 1, -1, -stride)[::-1]:
                xs.append(Xp[e : e + W]); ys.append(yu[e]); us.append(u)
        else:
            if T < W:
                continue
            for e in range(T - 1, W - 2, -stride)[::-1]:
                xs.append(Xu[e - W + 1 : e + 1]); ys.append(yu[e]); us.append(u)
    return (np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(us))


def zscore_side(X, unit, units):
    m = np.isin(unit, units)
    mu, sd = X[m].mean(0), X[m].std(0)
    sd[sd < 1e-8] = 1.0
    return mu, sd


# ------------------------------------------------------------------ model
class CNN(nn.Module):
    def __init__(self, F):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(F, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, len(TAUS)),
        )

    def forward(self, x):  # x: (B, W, F)
        return self.f(x.transpose(1, 2))


def pinball(pred, y):
    taus = torch.tensor(TAUS, dtype=pred.dtype)
    e = y[:, None] - pred
    return torch.maximum(taus * e, (taus - 1) * e).sum(1).mean()


def train(Xw, yw, epochs, seed, yscale):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = CNN(Xw.shape[2])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X = torch.from_numpy(Xw)
    y = torch.from_numpy(yw / yscale)
    n = len(X)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, 256):
            b = perm[i : i + 256]
            opt.zero_grad()
            loss = pinball(m(X[b]), y[b])
            loss.backward()
            opt.step()
    m.eval()
    return m


def predict(m, Xw, yscale):
    out = []
    with torch.no_grad():
        for i in range(0, len(Xw), 4096):
            out.append(m(torch.from_numpy(Xw[i : i + 4096])).numpy())
    q = np.sort(np.vstack(out), 1) * yscale
    return q[:, 0], q[:, 2]


def cqr_q(lo, hi, y):
    s = np.maximum(lo - y, y - hi)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    return np.inf if k > n else np.sort(s)[k - 1]


def score(lo, hi, y, q):
    L, H = lo - q, hi + q
    return float(np.mean((y >= L) & (y <= H))), float(np.mean(H - L))


# ------------------------------------------------------------------ experiments
def folds(domain, d, control=False):
    uc = d["unit_cond"]
    names = list(d["cond_names"])
    units = np.arange(len(uc))
    if control:  # amendment A2: no-shift control, exchangeable random unit split
        yield "control_noshift", units, None
        return
    if domain == "cmapss":
        for s, t in CMAPSS_DEV:
            yield f"{names[s]}->{names[t]}", units[uc == s], units[uc == t]
    else:
        for t in range(len(names)):
            yield f"heldout_{names[t]}", units[uc != t], units[uc == t]


def run_fold(domain, d, name, src, tgt, seed, cfg):
    rng = np.random.default_rng(1000 + seed)
    if tgt is None:  # control: random 2/3 source, 1/3 target
        perm = np.random.default_rng(5000 + seed).permutation(src)
        k = int(round(len(perm) * 2 / 3))
        src, tgt = perm[:k], perm[k:]
    X = d["X"].copy()
    if domain == "battery":  # fold-side z-score from unlabelled rows
        mu, sd = zscore_side(d["X"], d["unit"], src)
        ms = np.isin(d["unit"], src)
        X[ms] = (d["X"][ms] - mu) / sd
        mu, sd = zscore_side(d["X"], d["unit"], tgt)
        mt = np.isin(d["unit"], tgt)
        X[mt] = (d["X"][mt] - mu) / sd
    src = rng.permutation(src)
    ncal = max(2, int(round(0.2 * len(src))))
    s_cal, s_tr = src[:ncal], src[ncal:]
    W, st, pad = cfg["window"], cfg["stride"], cfg["pad"]
    Xtr, ytr, _ = windows(X, d["y"], d["unit"], s_tr, W, st, pad)
    Xc, yc, _ = windows(X, d["y"], d["unit"], s_cal, W, st, pad)
    yscale = float(np.max(ytr)) if np.max(ytr) > 0 else 1.0
    m = train(Xtr, ytr, cfg["epochs"], seed, yscale)
    lo_c, hi_c = predict(m, Xc, yscale)
    q_src = cqr_q(lo_c, hi_c, yc)
    Xt, yt, ut = windows(X, d["y"], d["unit"], tgt, W, st, pad)
    lo_t, hi_t = predict(m, Xt, yscale)

    if domain == "xjtu" and len(tgt) == 5:
        splits = [np.array(c) for c in itertools.combinations(tgt, 2)]
    else:
        perm = rng.permutation(tgt)
        splits = [perm[: len(perm) // 2]]
    rows = []
    for o_cal in splits:
        mc = np.isin(ut, o_cal)
        me = ~mc
        q_or = cqr_q(lo_t[mc], hi_t[mc], yt[mc])
        cs, ws = score(lo_t[me], hi_t[me], yt[me], q_src)
        co, wo = score(lo_t[me], hi_t[me], yt[me], q_or)
        rows.append((cs, ws, co, wo, int(me.sum()), len(np.unique(ut[me]))))
    r = np.array(rows, dtype=float)
    # in-distribution sanity: coverage on the source calibration units themselves is ~0.9 by design
    out = []
    for meth, ci, wi in (("source_only", 0, 1), ("oracle", 2, 3)):
        out.append(dict(domain=domain, heldout=name, seed=seed, method=meth,
                        coverage=r[:, ci].mean(), width=r[:, wi].mean(),
                        n_eval_windows=int(r[:, 4].mean()), n_eval_units=int(r[:, 5].mean()),
                        n_oracle_splits=len(splits), n_train_windows=len(ytr), n_src_cal_windows=len(yc)))
    return out


def run(domains, seeds, out_csv, data_override=None, control=False):
    import csv

    torch.set_num_threads(8)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as f:
            for r in csv.DictReader(f):
                done.add((r["domain"], r["heldout"], int(r["seed"])))
    for domain in domains:
        d = data_override[domain] if data_override else load(domain)
        cfg = data_override["_cfg"][domain] if data_override else CFG[domain]
        for name, src, tgt in folds(domain, d, control):
            for seed in seeds:
                if (domain, name, seed) in done:
                    continue
                t0 = time.time()
                rows = run_fold(domain, d, name, src, tgt, seed, cfg)
                new = not os.path.exists(out_csv)
                with open(out_csv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    if new:
                        w.writeheader()
                    w.writerows(rows)
                print(f"{domain} {name} seed{seed} src_cov={rows[0]['coverage']:.3f} "
                      f"orc_cov={rows[1]['coverage']:.3f} w_src={rows[0]['width']:.3g} "
                      f"w_orc={rows[1]['width']:.3g} ({time.time()-t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ verdict
def verdict(in_csv, out_json):
    import csv

    with open(in_csv) as f:
        allrows = list(csv.DictReader(f))
    rows = [r for r in allrows if r["heldout"] != "control_noshift"]
    ctrl = {}
    for r in allrows:
        if r["heldout"] == "control_noshift":
            ctrl.setdefault((r["domain"], r["method"]), []).append(float(r["coverage"]))
    doms = sorted({r["domain"] for r in rows})
    agg = {}
    for dm in doms:
        R = [r for r in rows if r["domain"] == dm]
        def vals(meth, key):
            return np.array([float(r[key]) for r in R if r["method"] == meth])
        hos = sorted({r["heldout"] for r in R})
        per_ho = {h: float(np.mean([float(r["coverage"]) for r in R
                                    if r["heldout"] == h and r["method"] == "source_only"])) for h in hos}
        per_ho_or = {h: float(np.mean([float(r["coverage"]) for r in R
                                       if r["heldout"] == h and r["method"] == "oracle"])) for h in hos}
        agg[dm] = dict(
            n_runs=int(len(vals("source_only", "coverage"))),
            mean_cov_source=float(vals("source_only", "coverage").mean()),
            worst_cov_source=float(min(per_ho.values())),
            per_heldout_source=per_ho,
            mean_cov_oracle=float(vals("oracle", "coverage").mean()),
            per_heldout_oracle=per_ho_or,
            mean_width_source=float(vals("source_only", "width").mean()),
            mean_width_oracle=float(vals("oracle", "width").mean()),
        )
        agg[dm]["control_noshift_cov_source"] = (float(np.mean(ctrl[(dm, "source_only")]))
                                                 if (dm, "source_only") in ctrl else None)
        agg[dm]["control_noshift_cov_oracle"] = (float(np.mean(ctrl[(dm, "oracle")]))
                                                 if (dm, "oracle") in ctrl else None)
        agg[dm]["width_ratio"] = agg[dm]["mean_width_oracle"] / agg[dm]["mean_width_source"]
        agg[dm]["g1_mean_clause"] = agg[dm]["mean_cov_source"] <= 0.85
        agg[dm]["g1_worst_clause"] = agg[dm]["worst_cov_source"] <= 0.80
    g1 = (sum(a["g1_mean_clause"] for a in agg.values()) >= 2
          and sum(a["g1_worst_clause"] for a in agg.values()) >= 1)
    g2_doms = {dm: (0.88 <= a["mean_cov_oracle"] <= 0.92 and a["width_ratio"] <= 1.5)
               for dm, a in agg.items() if a["g1_mean_clause"]}
    g2 = bool(g2_doms) and all(g2_doms.values())
    res = dict(domains=agg, G1_pass=bool(g1), G2_per_domain=g2_doms, G2_pass=bool(g2) if g1 else None,
               complete=all(a["n_runs"] == 9 for a in agg.values()) and len(agg) == 3)
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ self-test
def synthetic(shift, n_units, seed):
    """Units: y decays linearly; features = noisy function of y. Target condition: feature offset
    (handled by nothing) and 2.5x larger label noise -> source intervals too narrow."""
    rng = np.random.default_rng(seed)
    Xs, ys, us, cs, uc = [], [], [], [], []
    uid = 0
    for cond in (0, 1):
        for _ in range(n_units):
            T = rng.integers(60, 120)
            t = np.arange(T)
            y = (T - 1 - t).astype(float)
            noise = (2.5 if (shift and cond == 1) else 1.0) * 6.0
            h = y + rng.normal(0, noise, T)
            X = np.stack([h / 100, np.sin(h / 30), rng.normal(0, 1, T)], 1)
            Xs.append(X); ys.append(y); us.append(np.full(T, uid)); cs.append(np.full(T, cond))
            uc.append(cond); uid += 1
    return dict(X=np.vstack(Xs).astype(np.float32), y=np.concatenate(ys).astype(np.float32),
                unit=np.concatenate(us), cond=np.concatenate(cs), unit_cond=np.array(uc),
                cond_names=np.array(["A", "B"]))


def selftest():
    import csv
    import tempfile

    ok = True
    for shift in (False, True):
        res = {"source_only": [], "oracle": []}
        for rep in range(3):
            d = synthetic(shift, 80, 100 + rep)
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "r.csv")
                run(["battery"], [0, 1, 2], p, data_override={
                    "battery": d, "_cfg": {"battery": dict(window=10, stride=2, epochs=15, pad=False)}})
                for r in csv.DictReader(open(p)):
                    if r["heldout"] == "heldout_B":
                        res[r["method"]].append(float(r["coverage"]))
        s, o = float(np.mean(res["source_only"])), float(np.mean(res["oracle"]))
        print(f"selftest shift={shift}: source_only={s:.3f} oracle={o:.3f}")
        ok &= 0.87 <= o <= 0.93
        ok &= (0.84 <= s <= 0.94) if not shift else (s < 0.80)
    # CQR unit check: exact quantile index
    yy = np.arange(1, 10, dtype=float)  # n=9: k=ceil(10*0.9)=9 -> 9th smallest score = 9
    ok &= cqr_q(np.zeros(9), np.zeros(9), yy) == 9.0
    ok &= cqr_q(np.zeros(8), np.zeros(8), yy[:8]) == np.inf  # n=8: k=9 > 8 -> infinite
    # window check: unit of length 5, W=3, stride 2 -> windows end at steps 0(pad),2,4
    Xw, yw, _ = windows(np.arange(5, dtype=float)[:, None], np.arange(5, dtype=float),
                        np.zeros(5, int), [0], 3, 2, True)
    ok &= list(yw) == [0.0, 2.0, 4.0] and list(Xw[0, :, 0]) == [0.0, 0.0, 0.0]
    Xw, yw, _ = windows(np.arange(5, dtype=float)[:, None], np.arange(5, dtype=float),
                        np.zeros(5, int), [0], 3, 1, False)
    ok &= list(yw) == [2.0, 3.0, 4.0] and list(Xw[0, :, 0]) == [0.0, 1.0, 2.0]
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run", "verdict"])
    ap.add_argument("--domains", nargs="+", default=["cmapss", "xjtu", "battery"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    if a.cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if a.cmd == "run":
        run(a.domains, a.seeds, os.path.join(RES, "g1_g2_runs.csv"))
        run(a.domains, a.seeds, os.path.join(RES, "g1_g2_runs.csv"), control=True)
    else:
        verdict(os.path.join(RES, "g1_g2_runs.csv"), os.path.join(RES, "g1_g2_verdict.json"))
