# fig02_eps_wide.py -> paper Fig. 2 (file 6.2-fig2.png)
# Wide epsilon sweep [0, 0.15] on the uncorrelated-noise workload
# (originally 6.2.py; the churn/utility dual-axis figure is the one
# embedded in the paper).

import os

import numpy as np
import matplotlib.pyplot as plt

from toasim import SEED
from toasim.style import RC_20
from toasim.workloads import EpsWideWorkload


def run(fig_dir, data_dir):
    plt.rcParams.update(RC_20)
    rng = np.random.default_rng(SEED)
    sim = EpsWideWorkload(rng, n_users=2000, k=100, t_epochs=3000)

    eps_values = np.linspace(0.00, 0.15, 16)
    base_osc_churn, base_util = sim.run(0.0)

    rows = []
    for eps in eps_values:
        curr_osc_churn, curr_util = sim.run(eps)
        churn_rate = curr_osc_churn / sim.T
        util_loss_pct = ((base_util - curr_util) / base_util) * 100
        rows.append({"eps": float(eps),
                     "churn_rate": float(churn_rate),
                     "utility_loss": float(util_loss_pct)})

    x = [r["eps"] for r in rows]
    churn = [r["churn_rate"] for r in rows]
    loss = [r["utility_loss"] for r in rows]

    fig1, ax1 = plt.subplots(figsize=(10, 7))
    color_churn = 'red'
    ax1.set_xlabel(r'Stabilization Margin ($\varepsilon$)', labelpad=10)
    ax1.set_ylabel('Oscillatory Churn Rate\n(events/epoch)', color=color_churn, labelpad=10)
    lns1 = ax1.plot(x, churn, color=color_churn, linewidth=3.2, marker='o',
                    markersize=8, label='Churn Rate')
    ax1.tick_params(axis='y', labelcolor=color_churn)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color_util = 'black'
    ax2.set_ylabel('Utility Loss (%)', color=color_util, labelpad=10)
    lns2 = ax2.plot(x, loss, color=color_util, linestyle=':', linewidth=2.8,
                    marker='s', markersize=8, label='Utility Loss')
    ax2.tick_params(axis='y', labelcolor=color_util)

    lns = lns1 + lns2
    ax1.legend(lns, [l.get_label() for l in lns], loc='upper center', frameon=False)

    plt.tight_layout()
    out = os.path.join(fig_dir, "6.2-fig2.png")
    plt.savefig(out, dpi=600, bbox_inches='tight')
    plt.close('all')

    return {"figure": "Fig. 2", "file": "6.2-fig2.png",
            "base_osc_churn": int(base_osc_churn),
            "churn_rate_eps0": rows[0]["churn_rate"],
            "churn_rate_eps0.15": rows[-1]["churn_rate"],
            "max_utility_loss_pct": max(loss),
            "sweep": rows}
