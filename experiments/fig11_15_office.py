# fig11_15_office.py -> paper Figs. 11-15
# (files 6.5-fig9.png .. 6.5-fig14.png; originally 6.5-avg.py)
# 20 independent office runs (shared rng stream), four policies, bar charts
# with 95% confidence intervals plus the stability-latency tradeoff scatter.
# T = 5000 per run: the canonical value of Table 2, shared with the office
# rows of Table 5 and the measured LA/rho_bar numbers (the original
# 6.5-avg.py had drifted to T = 100000; the manuscript text and tables use
# 5000 throughout, so the simulator standardizes on it).
# File-name mapping:
#   6.5-fig9.png   Fig. 11  average churn rate
#   6.5-fig10.png  Fig. 12  utility loss vs greedy
#   6.5-fig11.png  (not embedded) spectrum utilization
#   6.5-fig12.png  Fig. 13  churn-based cost savings
#   6.5-fig13.png  Fig. 14  decision-latency proxy
#   6.5-fig14.png  Fig. 15  stability-latency tradeoff

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import sem, t as t_dist

from toasim import SEED
from toasim.style import (RC_BAR, BAR_STYLE, TRADEOFF_COLORS, TRADEOFF_MARKERS)
from toasim.workloads import OfficeTraffic
from toasim import policies as P

T, K = 5000, 100
N_RUNS = 20

METHOD_PARAMS = {
    'Greedy': {},
    'Global Hysteresis': {'eps_g': 0.005},
    'TOA-S': {'eps': 0.04},
    'Switching Penalty': {'lambda': 0.01},
}

# Abbreviated x-tick labels for the compact single-column 2x2 panel (Fig. 11).
SHORT_NAMES = {'Greedy': 'Greedy', 'Global Hysteresis': 'GH',
               'Switching Penalty': 'SP', 'TOA-S': 'TOA-S'}


def simulate():
    rng = np.random.default_rng(SEED)
    methods = list(METHOD_PARAMS.keys())
    metrics = {m: {'churn': [], 'loss': [], 'util': [], 'latency': []} for m in methods}

    for r in range(N_RUNS):
        sim = OfficeTraffic(rng, K=K)
        prev_allocs = {m: set() for m in methods}
        total = {m: {'churn': 0, 'loss': 0.0, 'util': 0.0, 'latency': 0.0} for m in methods}

        for t in range(T):
            active = sim.step(t)
            if not active:
                continue

            v_map = sim.v_map(active)
            sorted_uids = sorted(active, key=lambda u: v_map[u], reverse=True)

            greedy_set = P.greedy_uid(sorted_uids, K)
            max_util = sum(v_map[u] for u in greedy_set)

            allocs = {
                'Greedy': greedy_set,
                'Global Hysteresis': P.global_hysteresis_uid(
                    v_map, sorted_uids, K, prev_allocs['Global Hysteresis'],
                    METHOD_PARAMS['Global Hysteresis']['eps_g']),
                'Switching Penalty': P.switching_penalty_uid(
                    v_map, active, K, prev_allocs['Switching Penalty'],
                    METHOD_PARAMS['Switching Penalty']['lambda']),
                'TOA-S': P.toas_uid(
                    v_map, sorted_uids, K, prev_allocs['TOA-S'],
                    METHOD_PARAMS['TOA-S']['eps']),
            }

            u = len(active)
            latency_proxy = {
                'Greedy': u * np.log2(max(u, 1)),
                'Global Hysteresis': u,
                'Switching Penalty': u * np.log2(max(u, 1)),
                'TOA-S': u,
            }

            for m, curr in allocs.items():
                prev = prev_allocs[m]
                churn = len([x for x in prev if x not in curr and x in v_map]) * 2
                total[m]['churn'] += churn
                util = sum(v_map[x] for x in curr)
                total[m]['loss'] += max(0, max_util - util)
                total[m]['util'] += len(curr) / K
                total[m]['latency'] += latency_proxy[m]
                prev_allocs[m] = curr

        for m in methods:
            metrics[m]['churn'].append(total[m]['churn'] / T)
            metrics[m]['loss'].append(total[m]['loss'] / T)
            metrics[m]['util'].append(total[m]['util'] / T)
            metrics[m]['latency'].append(total[m]['latency'] / T)

    return metrics


def plot_bar(metric_dict, ylabel, path):
    methods = list(metric_dict.keys())
    means = [np.mean(metric_dict[m]) for m in methods]
    cis = [t_dist.ppf(0.975, len(metric_dict[m]) - 1) * sem(metric_dict[m])
           for m in methods]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, means, yerr=cis, capsize=6, facecolor='none', linewidth=2)
    for bar, m in zip(bars, methods):
        edge, hatch = BAR_STYLE[m]
        bar.set_edgecolor(edge)
        bar.set_hatch(hatch)
    plt.ylabel(ylabel)
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=600)
    plt.close('all')


def plot_tradeoff(metrics, path):
    # All figure text enlarged to 22 pt for the single-column manuscript embed.
    plt.rcParams.update({"font.size": 22, "axes.labelsize": 22,
                         "xtick.labelsize": 22, "ytick.labelsize": 22,
                         "legend.fontsize": 22})
    methods = ['Greedy', 'Global Hysteresis', 'TOA-S', 'Switching Penalty']
    churn_means = {m: np.mean(metrics[m]['churn']) for m in methods}
    loss_means = {m: np.mean(metrics[m]['loss']) for m in methods}
    greedy_churn = churn_means['Greedy']

    savings_means = {}
    for m in methods:
        savings_means[m] = 0 if m == 'Greedy' else \
            (greedy_churn - churn_means[m]) / greedy_churn * 100

    plt.figure(figsize=(7, 6))
    for m in methods:
        plt.scatter(loss_means[m], savings_means[m], s=160,
                    color=TRADEOFF_COLORS[m], marker=TRADEOFF_MARKERS[m],
                    edgecolor='black', label=m)
    plt.xlabel("Mean Utility Loss vs Greedy")
    plt.ylabel("Operational Cost Savings (%)")
    plt.xticks([0, 0.005, 0.01, 0.015, 0.02])
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(frameon=False, loc='lower right')
    plt.tight_layout()
    plt.savefig(path, dpi=600)
    plt.close('all')


def _bar_panel(ax, metric_dict, ylabel, title):
    methods = list(metric_dict.keys())
    means = [np.mean(metric_dict[m]) for m in methods]
    cis = [t_dist.ppf(0.975, len(metric_dict[m]) - 1) * sem(metric_dict[m])
           for m in methods]
    bars = ax.bar(range(len(methods)), means, yerr=cis, capsize=4,
                  facecolor='none', linewidth=1.8)
    for bar, m in zip(bars, methods):
        edge, hatch = BAR_STYLE[m]
        bar.set_edgecolor(edge)
        bar.set_hatch(hatch)
    ax.set_xticks([])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left')
    ax.grid(axis='y', linestyle='--', alpha=0.3)


def plot_2x2(metrics, path):
    # Three office bar charts in one single-column row (paper Fig. 11):
    # (a) churn (b) utility loss (c) cost savings. The decision-latency panel
    # was removed: controller compute is sub-ms and comparable across policies,
    # so decision-loop latency is governed by the signaling term (Table 5).
    # Bars keep the method-keyed BAR_STYLE colours, so TOA-S stays red.
    from matplotlib.patches import Patch
    rc = dict(RC_BAR)
    rc.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12,
               "xtick.labelsize": 10, "ytick.labelsize": 10})
    plt.rcParams.update(rc)

    greedy = metrics['Greedy']['churn']
    savings = {m: [(g - c) / g * 100 if g > 0 else 0
                   for g, c in zip(greedy, metrics[m]['churn'])]
               for m in metrics if m != 'Greedy'}
    savings_dict = {m: savings[m] for m in
                    ['Global Hysteresis', 'TOA-S', 'Switching Penalty']}

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    _bar_panel(axes[0], {m: metrics[m]['churn'] for m in metrics},
               "Average churn rate", "(a)")
    _bar_panel(axes[1], {m: metrics[m]['loss'] for m in metrics},
               "Utility loss", "(b)")
    _bar_panel(axes[2], savings_dict, "Cost savings (%)", "(c)")
    handles = [Patch(facecolor='none', edgecolor=BAR_STYLE[m][0],
                     hatch=BAR_STYLE[m][1], label=SHORT_NAMES[m])
               for m in metrics]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close('all')


def run(fig_dir, data_dir):
    plt.rcParams.update(RC_BAR)
    metrics = simulate()

    plot_bar({m: metrics[m]['churn'] for m in metrics},
             "Average Churn Rate", os.path.join(fig_dir, "6.5-fig9.png"))
    plot_bar({m: metrics[m]['loss'] for m in metrics},
             "Utility Loss", os.path.join(fig_dir, "6.5-fig10.png"))
    plot_bar({m: metrics[m]['util'] for m in metrics},
             "Spectrum Utilization", os.path.join(fig_dir, "6.5-fig11.png"))

    greedy = metrics['Greedy']['churn']
    savings = {}
    for m in metrics:
        if m == 'Greedy':
            continue
        savings[m] = [(g - c) / g * 100 if g > 0 else 0
                      for g, c in zip(greedy, metrics[m]['churn'])]
    savings_dict = {m: savings[m] for m in ['Global Hysteresis', 'TOA-S', 'Switching Penalty']}
    plot_bar(savings_dict, "Operational Cost Savings (%)",
             os.path.join(fig_dir, "6.5-fig12.png"))

    plot_bar({m: metrics[m]['latency'] for m in metrics},
             "Decision Latency (normalized ops)", os.path.join(fig_dir, "6.5-fig13.png"))

    plot_tradeoff(metrics, os.path.join(fig_dir, "6.5-fig14.png"))

    plot_2x2(metrics, os.path.join(fig_dir, "6.5-office-2x2.png"))

    summary = {m: {"churn_mean": round(float(np.mean(metrics[m]['churn'])), 3),
                   "loss_mean": round(float(np.mean(metrics[m]['loss'])), 5),
                   "util_mean": round(float(np.mean(metrics[m]['util'])), 4),
                   "latency_mean": round(float(np.mean(metrics[m]['latency'])), 1)}
               for m in metrics}
    return {"figures": "Fig. 11 merged 2x2 (6.5-office-2x2) + Fig. 12 tradeoff (6.5-fig14); individual bars retained",
            "files": ["6.5-office-2x2.png", "6.5-fig9.png", "6.5-fig10.png",
                      "6.5-fig11.png", "6.5-fig12.png", "6.5-fig13.png", "6.5-fig14.png"],
            "T": T, "n_runs": N_RUNS, "summary": summary}
