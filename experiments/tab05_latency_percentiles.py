# tab05_latency_percentiles.py -> paper Table 5
# (out/data/latency_percentiles.json; originally latency_percentiles.py)
# Decision-loop latency percentiles under the Section III.C model
#   T_decide(S_t) = T_ctrl(|C_t|) + chi_t * (T_E2AP + T_RRC),
# with the per-event magnitude anchored at the Berlin V2X unloaded RTT
# median (35.8 ms) and T_ctrl the measured wall-clock of each policy call.
# chi is the P-restricted flip count (Section III churn scope); percentiles
# run over all epochs, zero-churn epochs included. The latency-aware
# baseline satisfies T_decide <= T_budget by construction and is therefore
# reported as such in the table, not measured here.

import json
import os
import time

import numpy as np

from toasim import SEED, ANCHOR_MS
from toasim.workloads import HighDensityWorkload, OfficeTraffic
from toasim.metrics import chi_of
from toasim import policies as P

PCTS = (50, 95, 99)
METHODS = ['Greedy', 'Global Hysteresis', 'Switching Penalty', 'TOA-S']


def pct_summary(t_decide, chi, t_ctrl):
    return {
        "t_decide_ms": {"p%d" % p: round(float(np.percentile(t_decide, p)), 2)
                        for p in PCTS},
        "chi": {"p%d" % p: round(float(np.percentile(chi, p)), 2) for p in PCTS},
        "chi_mean": round(float(np.mean(chi)), 3),
        "t_ctrl_ms_p50": round(float(np.percentile(t_ctrl, 50)), 4),
        "t_ctrl_ms_max": round(float(np.max(t_ctrl)), 4),
    }


def run_high_density():
    rng = np.random.default_rng(SEED)
    N, T, K = 2000, 5000, 100
    eps, eps_global, lambda_penalty, tau = 0.03, 1.0, 0.03, -1.0
    wl = HighDensityWorkload(rng, N=N, T=T, K=K, member_churn=0.05, A_high_mean=1000)

    store = {m: {"prev": None, "prev_set": None,
                 "chi": [], "t_ctrl": [], "t_decide": []} for m in METHODS}
    prev_active_set = None

    for t, active, v in wl.epochs():
        active_now_set = set(active.tolist())
        for name in METHODS:
            st = store[name]
            t0 = time.perf_counter()
            if name == 'Greedy':
                alloc = P.greedy_arr(v, active, K)
            elif name == 'Global Hysteresis':
                alloc = P.global_hysteresis_arr(v, active, K, st["prev"], eps_global)
            elif name == 'Switching Penalty':
                alloc = P.switching_penalty_arr(v, active, K, st["prev"], lambda_penalty)
            else:
                alloc = P.toas_arr(v, active, K, tau, eps, st["prev"])
            t_ctrl_ms = (time.perf_counter() - t0) * 1e3

            alloc_set = set(alloc)
            chi = chi_of(st["prev_set"], alloc_set,
                         prev_active_set if prev_active_set is not None else set(),
                         active_now_set)
            if st["prev_set"] is not None:
                st["chi"].append(chi)
                st["t_ctrl"].append(t_ctrl_ms)
                st["t_decide"].append(t_ctrl_ms + chi * ANCHOR_MS)
            st["prev"], st["prev_set"] = alloc, alloc_set
        prev_active_set = active_now_set

    return {m: pct_summary(np.array(store[m]["t_decide"]),
                           np.array(store[m]["chi"]),
                           np.array(store[m]["t_ctrl"])) for m in METHODS}


def run_office(n_runs=20):
    rng = np.random.default_rng(SEED)
    T, K = 5000, 100
    params = {'Global Hysteresis': 0.005, 'Switching Penalty': 0.01, 'TOA-S': 0.04}

    per_run = {m: [] for m in METHODS}

    for r in range(n_runs):
        sim = OfficeTraffic(rng, K=K)
        store = {m: {"prev": set(), "chi": [], "t_ctrl": [], "t_decide": []}
                 for m in METHODS}
        prev_active_set = set()
        started = {m: False for m in METHODS}

        for t in range(T):
            active_uids = sim.step(t)
            if not active_uids:
                prev_active_set = set()
                continue

            v_map = sim.v_map(active_uids)
            active_set = set(active_uids)

            for name in METHODS:
                st = store[name]
                prev = st["prev"]
                t0 = time.perf_counter()
                if name == 'Greedy':
                    sorted_uids = sorted(active_uids, key=lambda u: v_map[u], reverse=True)
                    curr = P.greedy_uid(sorted_uids, K)
                elif name == 'Global Hysteresis':
                    sorted_uids = sorted(active_uids, key=lambda u: v_map[u], reverse=True)
                    curr = P.global_hysteresis_uid(v_map, sorted_uids, K, prev, params[name])
                elif name == 'Switching Penalty':
                    curr = P.switching_penalty_uid(v_map, active_uids, K, prev, params[name])
                else:
                    sorted_uids = sorted(active_uids, key=lambda u: v_map[u], reverse=True)
                    curr = P.toas_uid(v_map, sorted_uids, K, prev, params[name])
                t_ctrl_ms = (time.perf_counter() - t0) * 1e3

                if started[name]:
                    chi = chi_of(prev, curr, prev_active_set, active_set)
                    st["chi"].append(chi)
                    st["t_ctrl"].append(t_ctrl_ms)
                    st["t_decide"].append(t_ctrl_ms + chi * ANCHOR_MS)
                st["prev"] = curr
                started[name] = True

            prev_active_set = active_set

        for m in METHODS:
            per_run[m].append(pct_summary(np.array(store[m]["t_decide"]),
                                          np.array(store[m]["chi"]),
                                          np.array(store[m]["t_ctrl"])))

    agg = {}
    for m in METHODS:
        agg[m] = {"t_decide_ms": {}, "chi": {}}
        for p in PCTS:
            vals = [s["t_decide_ms"]["p%d" % p] for s in per_run[m]]
            agg[m]["t_decide_ms"]["p%d" % p] = {"mean": round(float(np.mean(vals)), 1),
                                                "std": round(float(np.std(vals)), 1)}
            cv = [s["chi"]["p%d" % p] for s in per_run[m]]
            agg[m]["chi"]["p%d" % p] = round(float(np.mean(cv)), 2)
        agg[m]["chi_mean"] = round(float(np.mean([s["chi_mean"] for s in per_run[m]])), 3)
        agg[m]["t_ctrl_ms_max"] = round(float(np.max([s["t_ctrl_ms_max"] for s in per_run[m]])), 4)
    return agg


def run(fig_dir, data_dir):
    print("  latency: high-density scenario ...", flush=True)
    hd = run_high_density()
    print("  latency: office scenario (20 runs) ...", flush=True)
    of = run_office()

    result = {"anchor_ms_per_event": ANCHOR_MS,
              "model": "T_decide = T_ctrl(measured wall-clock) + chi * anchor; "
                       "chi = P-restricted membership flips",
              "high_density_6_4": hd,
              "office_6_5": of}
    out_json = os.path.join(data_dir, "latency_percentiles.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return {"table": "Table 5", "file": "latency_percentiles.json",
            "hd_chi_mean": {m: hd[m]["chi_mean"] for m in METHODS},
            "office_chi_mean": {m: of[m]["chi_mean"] for m in METHODS}}
