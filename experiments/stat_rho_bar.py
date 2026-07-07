# stat_rho_bar.py -> boundary churn ratio rho_bar (Section VI.E text)
# (out/data/rho_bar_measured.json; originally rho_bar_greedy.py)
# Measures rho_bar under the greedy baseline on both workloads. Greedy
# consumes no randomness, so the trajectories are identical to the ones
# behind the published figures.

import json
import os

import numpy as np

from toasim import SEED
from toasim.workloads import HighDensityWorkload, OfficeTraffic
from toasim.metrics import RhoTracker, boundary_of
from toasim.policies import top_k


def run_high_density():
    rng = np.random.default_rng(SEED)
    N, T, K = 2000, 5000, 100
    wl = HighDensityWorkload(rng, N=N, T=T, K=K, member_churn=0.05, A_high_mean=1000)

    tracker = RhoTracker()
    prev_set, prev_b, prev_active_set = None, None, None

    for t, active, v in wl.epochs():
        active_now_set = set(active.tolist())
        alloc = top_k(v, K, active)
        alloc_set = set(alloc)
        b_now = boundary_of(alloc_set, lambda i: v[i])

        tracker.step(prev_set, alloc_set, prev_b, b_now,
                     prev_active_set if prev_active_set is not None else set(),
                     active_now_set)
        prev_set, prev_b, prev_active_set = alloc_set, b_now, active_now_set

    return {"A0": wl.A0, **tracker.summary()}


def run_office(n_runs=20):
    rng = np.random.default_rng(SEED)
    T, K = 5000, 100

    per_run = []
    for r in range(n_runs):
        sim = OfficeTraffic(rng, K=K)
        tracker = RhoTracker()
        prev_set, prev_b, prev_active_set = None, None, None

        for t in range(T):
            active_uids = sim.step(t)
            if not active_uids:
                # empty-active epochs count as zero churn, as in the original
                if prev_set is not None:
                    tracker.rho_all.append(0.0)
                    tracker.rho_all_raw.append(0.0)
                prev_set, prev_b, prev_active_set = set(), None, set()
                continue

            v_map = sim.v_map(active_uids)
            sorted_uids = sorted(active_uids, key=lambda u: v_map[u], reverse=True)
            alloc_set = set(sorted_uids[:K])
            b_now = sorted_uids[min(K, len(sorted_uids)) - 1]

            tracker.step(prev_set, alloc_set, prev_b, b_now,
                         prev_active_set if prev_active_set is not None else set(),
                         set(active_uids))
            prev_set, prev_b, prev_active_set = alloc_set, b_now, set(active_uids)

        per_run.append(tracker.summary())

    keys = [k for k in per_run[0] if k != "epochs"]
    agg = {k: {"mean": round(float(np.mean([s[k] for s in per_run])), 4),
               "std": round(float(np.std([s[k] for s in per_run])), 4)}
           for k in keys}
    return {"n_runs": n_runs, "per_run_mean_std": agg}


def run(fig_dir, data_dir):
    print("  rho_bar: high-density ...", flush=True)
    hd = run_high_density()
    print("  rho_bar: office (20 runs) ...", flush=True)
    of = run_office()

    result = {"definition": "rho_t = |Delta_t & {b_(t-1), b_t}| / |Delta_t|; "
                            "Delta_t = (S_t sym-diff S_(t-1)) & P "
                            "(P = active in both epochs); rho_bar = mean over "
                            "all epochs (zero-churn epochs count 0)",
              "high_density_6_4": hd,
              "office_6_5": of}
    out_json = os.path.join(data_dir, "rho_bar_measured.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return {"stat": "rho_bar", "file": "rho_bar_measured.json",
            "hd_rho_bar": hd["rho_bar_all_epochs"],
            "office_rho_bar": of["per_run_mean_std"]["rho_bar_all_epochs"]["mean"]}
