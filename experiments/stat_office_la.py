# stat_office_la.py -> latency-aware baseline on the office workload
# (out/data/office_la.json; originally office_la.py)
# Section VI.E text numbers: on the drift-driven office workload the hard
# two-event budget defers reconfigurations that carry real value, so LA100
# separates from TOA-S in utility loss. Reports chi, utility loss vs
# greedy, and utilization for Greedy / TOA-S / LA100 over 20 runs.

import json
import os

import numpy as np

from toasim import SEED, ANCHOR_MS
from toasim.workloads import OfficeTraffic
from toasim.metrics import chi_of
from toasim import policies as P

BUDGET_EVENTS = int(100 // ANCHOR_MS)  # T_budget = 100 ms -> 2 events
NAMES = ['Greedy', 'TOA-S', 'LA100']


def run(fig_dir, data_dir):
    rng = np.random.default_rng(SEED)
    T, K = 5000, 100
    eps = 0.04
    n_runs = 20

    per_run = []
    for r in range(n_runs):
        sim = OfficeTraffic(rng, K=K)
        st = {m: {"prev": set(), "chi": [], "u": [], "util": []} for m in NAMES}
        prev_active_set = set()
        started = False

        for t in range(T):
            active_uids = sim.step(t)
            if not active_uids:
                prev_active_set = set()
                continue
            v_map = sim.v_map(active_uids)
            active_set = set(active_uids)
            sorted_uids = sorted(active_uids, key=lambda u: v_map[u], reverse=True)

            allocs = {
                'Greedy': P.greedy_uid(sorted_uids, K),
                'TOA-S': P.toas_uid(v_map, sorted_uids, K, st['TOA-S']["prev"], eps),
                'LA100': P.latency_aware_uid(v_map, sorted_uids, K,
                                             st['LA100']["prev"], BUDGET_EVENTS),
            }

            for m in NAMES:
                s = st[m]
                if started:
                    Pset = prev_active_set & active_set
                    s["chi"].append(len((s["prev"] ^ allocs[m]) & Pset))
                    s["u"].append(sum(v_map[u] for u in allocs[m]))
                    s["util"].append(len(allocs[m]) / K)
                s["prev"] = allocs[m]
            started = True
            prev_active_set = active_set

        ug = np.array(st['Greedy']["u"])
        run_out = {}
        for m in NAMES:
            u = np.array(st[m]["u"])
            chi = np.array(st[m]["chi"], dtype=float)
            run_out[m] = {
                "chi_mean": float(chi.mean()),
                "u_loss_vs_greedy_pct": float(np.mean(ug - u) / np.mean(ug) * 100),
                "util_mean": float(np.mean(st[m]["util"])),
            }
        per_run.append(run_out)

    agg = {}
    for m in NAMES:
        agg[m] = {k: {"mean": round(float(np.mean([r[m][k] for r in per_run])), 4),
                      "std": round(float(np.std([r[m][k] for r in per_run])), 4)}
                  for k in per_run[0][m]}

    out_json = os.path.join(data_dir, "office_la.json")
    with open(out_json, "w") as f:
        json.dump({"budget_events": BUDGET_EVENTS, "anchor_ms": ANCHOR_MS,
                   "results": agg}, f, indent=2, ensure_ascii=False)

    return {"stat": "office LA", "file": "office_la.json",
            "la_chi": agg['LA100']["chi_mean"]["mean"],
            "la_loss_pct": agg['LA100']["u_loss_vs_greedy_pct"]["mean"],
            "toas_loss_pct": agg['TOA-S']["u_loss_vs_greedy_pct"]["mean"]}
