# fig03_eps_discrete.py -> paper Fig. 3 (file fig15-eps-sweep.png)
# Discrete epsilon sweep, two side-by-side panels (cumulative churn / mean
# utility per admitted request); originally plot_eps_discrete.py. The former
# third panel (spectrum utilization) is flat at capacity across the sweep and
# is reported in the caption text instead of a plot.
# Reads sensitivity_suite.json; no simulation re-run.

import json
import os

import matplotlib.pyplot as plt

from toasim.style import RC_20

K = 100
TAGS = ["eps_0.02", "base", "eps_0.04", "eps_0.05", "eps_0.06"]
EPS = [0.02, 0.03, 0.04, 0.05, 0.06]


def run(fig_dir, data_dir):
    rc = dict(RC_20)
    rc["legend.fontsize"] = 16
    plt.rcParams.update(rc)

    d = json.load(open(os.path.join(data_dir, "sensitivity_suite.json")))
    toas_churn = [d[t]["metrics"]["TOA-S"]["cum_churn"] for t in TAGS]
    g_churn = d["base"]["metrics"]["Greedy"]["cum_churn"]
    toas_upr = [d[t]["metrics"]["TOA-S"]["u_mean"] / K for t in TAGS]
    g_upr = d["base"]["metrics"]["Greedy"]["u_mean"] / K

    # Two panels side by side, sized for a single manuscript column. The former
    # utilization panel is flat at capacity across the sweep and is stated in
    # the caption text instead.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    ax = axes[0]
    ax.axhline(g_churn, color="gray", linestyle="--", linewidth=2.8, label="Greedy")
    ax.plot(EPS, toas_churn, color="tab:blue", linewidth=3.2, marker="o",
            markersize=9, label="TOA-S")
    ax.set_ylabel("Cumulative churn")
    ax.set_ylim(6500, 11200)
    ax.set_title("(a)", loc="left")
    ax.set_xlabel(r"Stabilization margin $\varepsilon$")
    ax.legend(loc="center right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.axhline(g_upr, color="gray", linestyle="--", linewidth=2.8, label="Greedy")
    ax.plot(EPS, toas_upr, color="tab:blue", linewidth=3.2, marker="s",
            markersize=9, label="TOA-S")
    ax.set_ylabel("Mean utility\nper admitted request")
    ax.set_ylim(0.888, 0.904)
    ax.set_title("(b)", loc="left")
    ax.set_xlabel(r"Stabilization margin $\varepsilon$")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    for ax in axes:
        ax.set_xticks(EPS)

    plt.tight_layout()
    out = os.path.join(fig_dir, "fig15-eps-sweep.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close('all')

    return {"figure": "Fig. 3", "file": "fig15-eps-sweep.png",
            "toas_cum_churn_by_eps": dict(zip(map(str, EPS), toas_churn)),
            "greedy_cum_churn": g_churn}
