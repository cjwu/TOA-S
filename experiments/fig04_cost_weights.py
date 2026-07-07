# fig04_cost_weights.py -> paper Fig. 4 (file 6.3-fig3.png)
# Cost-weight (alpha/beta) sweep on the static high-contention workload
# (originally 6.3.py). The greedy run must precede the TOA-S run: each
# run() call draws its own noise block from the shared rng stream.

import os

import numpy as np
import matplotlib.pyplot as plt

from toasim import SEED
from toasim.style import RC_20
from toasim.workloads import StressTestWorkload


def run(fig_dir, data_dir):
    plt.rcParams.update(RC_20)
    rng = np.random.default_rng(SEED)
    sim = StressTestWorkload(rng, n_users=2000, k=100, t_epochs=5000)

    churn_g, util_g = sim.run(epsilon=0.0)   # greedy first (rng order)
    churn_t, util_t = sim.run(epsilon=0.03)  # then TOA-S
    utility_loss_total = util_g - util_t
    raw_saving = (churn_g - churn_t) / churn_g * 100 if churn_g > 0 else 0.0

    alphas = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    betas = [0, 0.5, 1, 2]

    curves = {}
    for beta in betas:
        sav = []
        for alpha in alphas:
            cost_g = alpha * churn_g
            cost_t = alpha * churn_t + beta * utility_loss_total
            sav.append((cost_g - cost_t) / cost_g * 100 if cost_g > 0 else 0.0)
        curves[beta] = sav

    fig, ax = plt.subplots(figsize=(10, 7))
    markers = ['o', 's', '^', 'D']
    linestyles = ['-', '--', '-.', ':']
    for i, beta in enumerate(betas):
        ax.plot(alphas, curves[beta], marker=markers[i], linestyle=linestyles[i],
                linewidth=3, markersize=12, label=r'$\beta=' + str(beta) + '$')
    ax.set_xlabel(r'Signaling Cost Coefficient ($\alpha$)', labelpad=10)
    ax.set_ylabel('Operational Cost Savings (%)', labelpad=10)
    ax.set_xticks(alphas)
    ax.set_ylim(0, 50)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Performance Weight", loc='lower right', frameon=False)

    plt.tight_layout()
    out = os.path.join(fig_dir, "6.3-fig3.png")
    plt.savefig(out, dpi=600, bbox_inches='tight')
    plt.close('all')

    return {"figure": "Fig. 4", "file": "6.3-fig3.png",
            "greedy_churn": int(churn_g), "toas_churn": int(churn_t),
            "raw_churn_reduction_pct": round(float(raw_saving), 2),
            "utility_loss_total": float(utility_loss_total)}
