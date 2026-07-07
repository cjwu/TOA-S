# fig06_10_high_density.py -> paper Figs. 6-10
# (files 6.4-fig4.png .. 6.4-fig8.png; originally 6.4.py)
# Single high-density run, five policies on one shared trajectory.
# File-name mapping to paper figures:
#   6.4-fig4.png  Fig. 6  churn rate (50-epoch moving average)
#   6.4-fig5.png  Fig. 7  cumulative churn
#   6.4-fig6.png  Fig. 8  cumulative savings vs greedy
#   6.4-fig7.png  Fig. 9  spectrum utilization
#   6.4-fig8.png  Fig. 10 decision-latency proxy (T_ctrl component)

import os

import numpy as np
import matplotlib.pyplot as plt

from toasim import SEED, ANCHOR_MS
from toasim.style import RC_HD, HD_STYLES, HD_LABEL_MAP
from toasim.workloads import HighDensityWorkload
from toasim.metrics import conditional_element_churn, moving_avg
from toasim import policies as P

N, T, K = 2000, 5000, 100
EPS = 0.03
EPS_GLOBAL = 1.0
LAMBDA_PENALTY = 0.03
TAU = -1.0
BUDGET_EVENTS_LA = int(100 // ANCHOR_MS)  # T_budget = 100 ms -> 2 events

METHODS = ['Greedy', 'Global Hysteresis', 'Switching Penalty', 'Latency-Aware', 'TOA-S']


def run(fig_dir, data_dir):
    plt.rcParams.update(RC_HD)
    rng = np.random.default_rng(SEED)
    wl = HighDensityWorkload(rng, N=N, T=T, K=K, member_churn=0.05, A_high_mean=1000)

    results = {m: {'rate': np.zeros(T), 'cum': np.zeros(T), 'util': np.zeros(T),
                   'lat': np.zeros(T), 'prev': None, 'cum_counter': 0}
               for m in METHODS}

    prev_active_set = None
    for t, active, v in wl.epochs():
        active_prev_set = prev_active_set if prev_active_set is not None else set(active.tolist())
        active_now_set = set(active.tolist())

        allocs = {
            'Greedy': P.greedy_arr(v, active, K),
            'Global Hysteresis': P.global_hysteresis_arr(
                v, active, K, results['Global Hysteresis']['prev'], EPS_GLOBAL),
            'Switching Penalty': P.switching_penalty_arr(
                v, active, K, results['Switching Penalty']['prev'], LAMBDA_PENALTY),
            'Latency-Aware': P.latency_aware_arr(
                v, active, K, results['Latency-Aware']['prev'], BUDGET_EVENTS_LA),
            'TOA-S': P.toas_arr(v, active, K, TAU, EPS, results['TOA-S']['prev']),
        }

        u = len(active)
        latency_proxy = {
            'Greedy': u * np.log2(max(u, 1)),
            'Global Hysteresis': u,
            'Switching Penalty': u * np.log2(max(u, 1)),
            'Latency-Aware': u * np.log2(max(u, 1)),
            'TOA-S': u,
        }

        for name, alloc in allocs.items():
            st = results[name]
            churn = conditional_element_churn(alloc, st['prev'], active_now_set, active_prev_set)
            st['rate'][t] = churn
            st['cum_counter'] += churn
            st['cum'][t] = st['cum_counter']
            st['util'][t] = len(alloc) / K
            st['lat'][t] = latency_proxy[name]
            st['prev'] = alloc

        prev_active_set = active_now_set

    # ---------------- plotting ----------------
    ds = 10
    x = np.arange(0, T, ds)

    def label_of(name):
        return HD_LABEL_MAP.get(name, name) if name != 'TOA-S' else rf"TOA-S ($\varepsilon={EPS}$)"

    def line_fig(get_y, ylabel, fname, ylim=None):
        plt.figure(figsize=(10, 6))
        for name in METHODS:
            y = get_y(name)
            if y is None:
                continue
            plt.plot(x, y[::ds], label=label_of(name), **HD_STYLES[name])
        plt.xlabel("Epoch $t$")
        plt.ylabel(ylabel)
        if ylim:
            plt.ylim(*ylim)
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=False)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, fname), dpi=600)
        plt.close('all')

    line_fig(lambda n: moving_avg(results[n]['rate'], 50), "Churn rate", "6.4-fig4.png")
    line_fig(lambda n: results[n]['cum'], "Cumulative Churn", "6.4-fig5.png")

    greedy_cum = results['Greedy']['cum']

    def savings_of(name):
        if name == 'Greedy':
            return None
        s = np.zeros(T)
        mask = greedy_cum > 0
        s[mask] = (greedy_cum[mask] - results[name]['cum'][mask]) / greedy_cum[mask] * 100
        return s

    line_fig(savings_of, "Cumulative Savings (%)", "6.4-fig6.png", ylim=(0, 105))
    line_fig(lambda n: results[n]['util'], "Spectrum Utilization", "6.4-fig7.png",
             ylim=(0.85, 1.02))
    line_fig(lambda n: moving_avg(results[n]['lat'], 50),
             "Decision Latency (normalized ops)", "6.4-fig8.png")

    summary = {name: {"cum_churn": int(results[name]['cum'][-1]),
                      "chi_mean": round(float(results[name]['rate'].mean()), 3),
                      "util_mean": round(float(results[name]['util'].mean()), 4)}
               for name in METHODS}
    return {"figures": "Figs. 6-10", "files": ["6.4-fig4.png", "6.4-fig5.png",
                                               "6.4-fig6.png", "6.4-fig7.png",
                                               "6.4-fig8.png"],
            "summary": summary}
