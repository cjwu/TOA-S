# suite_sensitivity.py -> out/data/sensitivity_suite.json
# Parameterized high-density runs feeding Fig. 3 (discrete epsilon sweep)
# and Fig. 5 (six-panel sensitivity analysis); originally
# sensitivity_suite.py. Each configuration is one full run from a fresh
# rng(2026): the base config therefore shares its trajectory with the
# Figs. 6-10 experiment (policies consume no randomness).
#
# Latency-aware baseline (R2.5): per-epoch signaling budget of
# floor(T_budget / 35.8 ms) events; three budget variants run alongside.
# Sweep axes (R2.6): membership turnover, traffic load, capacity/spectrum
# availability (K), latency budget, and the TOA-S margin epsilon.

import json
import os

import numpy as np

from toasim import SEED, ANCHOR_MS
from toasim.workloads import HighDensityWorkload
from toasim.metrics import chi_of
from toasim import policies as P

T = 5000
BUDGETS_MS = [100, 500, 1000]


def run_hd(member_churn=0.05, A_high_mean=1000, K=100, eps=0.03,
           eps_global=1.0, lambda_penalty=0.03, tau=-1.0, N=2000):
    rng = np.random.default_rng(SEED)
    wl = HighDensityWorkload(rng, N=N, T=T, K=K,
                             member_churn=member_churn, A_high_mean=A_high_mean)

    la_names = ["LA%d" % b for b in BUDGETS_MS]
    names = ['Greedy', 'GH', 'SP', 'TOA-S'] + la_names
    st = {m: {"prev": None, "prev_set": None, "chi": [], "u": [], "util": []}
          for m in names}
    prev_active_set = None

    for t, active, v in wl.epochs():
        active_now_set = set(active.tolist())

        for m in names:
            s = st[m]
            if m == 'Greedy':
                alloc = P.top_k(v, K, active)
            elif m == 'GH':
                alloc = P.global_hysteresis_arr(v, active, K, s["prev"], eps_global)
            elif m == 'SP':
                alloc = P.switching_penalty_arr(v, active, K, s["prev"], lambda_penalty)
            elif m == 'TOA-S':
                alloc = P.toas_arr(v, active, K, tau, eps, s["prev"])
            else:
                b = int(m[2:])
                alloc = P.latency_aware_arr(v, active, K, s["prev"],
                                            int(b // ANCHOR_MS))
            alloc_set = set(alloc)
            if s["prev_set"] is not None:
                s["chi"].append(chi_of(s["prev_set"], alloc_set,
                                       prev_active_set, active_now_set))
                s["u"].append(float(np.sum(v[list(alloc)])))
                s["util"].append(len(alloc) / K)
            s["prev"], s["prev_set"] = alloc, alloc_set

        prev_active_set = active_now_set

    out = {}
    ug = np.array(st['Greedy']["u"])
    for m in names:
        chi = np.array(st[m]["chi"], dtype=float)
        u = np.array(st[m]["u"])
        td = chi * ANCHOR_MS
        out[m] = {
            "chi_mean": round(float(chi.mean()), 3),
            "cum_churn": int(chi.sum()),
            "u_mean": round(float(u.mean()), 3),
            "u_loss_vs_greedy_pct": round(float(np.mean(ug - u) / np.mean(ug) * 100), 3),
            "util_mean": round(float(np.mean(st[m]["util"])), 4),
            "t_decide_ms_p50_p95_p99": [round(float(np.percentile(td, p)), 1)
                                        for p in (50, 95, 99)],
            "feas_share_by_budget": {"%dms" % b: round(float(np.mean(td <= b)), 4)
                                     for b in BUDGETS_MS},
        }
    return out


CONFIGS = [
    ("base", {}),
    ("churn_0.01", {"member_churn": 0.01}),
    ("churn_0.10", {"member_churn": 0.10}),
    ("load_600", {"A_high_mean": 600}),
    ("load_1400", {"A_high_mean": 1400}),
    ("K_50", {"K": 50}),
    ("K_75", {"K": 75}),
    ("K_200", {"K": 200}),
    ("eps_0.02", {"eps": 0.02}),
    ("eps_0.04", {"eps": 0.04}),
    ("eps_0.05", {"eps": 0.05}),
    ("eps_0.06", {"eps": 0.06}),
]


def run(fig_dir, data_dir):
    results = {}
    for tag, kw in CONFIGS:
        print("  suite: run %s ..." % tag, flush=True)
        results[tag] = {"config": kw, "metrics": run_hd(**kw)}

    out_json = os.path.join(data_dir, "sensitivity_suite.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    base = results["base"]["metrics"]
    return {"file": "sensitivity_suite.json",
            "configs": [c[0] for c in CONFIGS],
            "base_cum_churn": {m: base[m]["cum_churn"] for m in
                               ['Greedy', 'GH', 'SP', 'TOA-S', 'LA100']}}
