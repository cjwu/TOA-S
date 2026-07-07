# fig05_sensitivity_panels.py -> paper Fig. 5 (file fig16-sensitivity-panels.png)
# Six-panel sensitivity analysis (3x2); originally plot_sensitivity_panels.py.
# Reads sensitivity_suite.json; no simulation re-run.
# (a) membership turnover  (b) traffic load  (c) spectrum availability
# (d) admission capacity K (e) latency-budget feasibility (f) epsilon sweep

import json
import os

import matplotlib.pyplot as plt

from toasim.style import RC_PANELS, PANEL_STYLES, PANEL_LABELS

POLICIES = ["Greedy", "GH", "SP", "LA100", "TOA-S"]
MS = 6


def series(d, tags, policy, metric):
    return [d[t]["metrics"][policy][metric] for t in tags]


def run(fig_dir, data_dir):
    # 3x2 grid sized for a single manuscript column. Two panels per row keep
    # each panel near half-column width (more legible than three across); axis
    # labels are abbreviated here and the caption carries the full descriptions.
    rc = dict(RC_PANELS)
    rc.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
               "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})
    plt.rcParams.update(rc)
    d = json.load(open(os.path.join(data_dir, "sensitivity_suite.json")))
    fig, axes = plt.subplots(3, 2, figsize=(8, 9))

    # (a) membership turnover
    ax = axes[0][0]
    tags, x = ["churn_0.01", "base", "churn_0.10"], [0.01, 0.05, 0.10]
    for p in POLICIES:
        ax.plot(x, series(d, tags, p, "cum_churn"), markersize=MS, **PANEL_STYLES[p])
    ax.set_xlabel("Turnover / epoch")
    ax.set_ylabel("Cumulative churn")
    ax.set_title("(a)", loc="left")
    ax.set_xticks(x)

    # (b) traffic load
    ax = axes[0][1]
    tags, x = ["load_600", "base", "load_1400"], [600, 1000, 1400]
    for p in POLICIES:
        ax.plot(x, series(d, tags, p, "cum_churn"), markersize=MS, **PANEL_STYLES[p])
    ax.set_xlabel("Active population")
    ax.set_ylabel("Cumulative churn")
    ax.set_title("(b)", loc="left")
    ax.set_xticks(x)

    # (c) spectrum availability: utility loss vs greedy
    ax = axes[1][0]
    tags, x = ["K_50", "K_75", "base"], [0.5, 0.75, 1.0]
    for p in POLICIES:
        if p == "Greedy":
            continue
        ax.plot(x, series(d, tags, p, "u_loss_vs_greedy_pct"), markersize=MS,
                **PANEL_STYLES[p])
    ax.set_xlabel(r"Availability ($\times$ cap.)")
    ax.set_ylabel("Utility loss (%)")
    ax.set_title("(c)", loc="left")
    ax.set_xticks(x)

    # (d) admission capacity K
    ax = axes[1][1]
    tags, x = ["K_50", "base", "K_200"], [50, 100, 200]
    for p in POLICIES:
        ax.plot(x, series(d, tags, p, "cum_churn"), markersize=MS, **PANEL_STYLES[p])
    ax.set_xlabel(r"Capacity $K$")
    ax.set_ylabel("Cumulative churn")
    ax.set_title("(d)", loc="left")
    ax.set_xticks(x)

    # (e) latency budget: share of epochs meeting the budget (serialized bound)
    ax = axes[2][0]
    budgets = [0.1, 0.5, 1.0]
    keys = ["100ms", "500ms", "1000ms"]
    base = d["base"]["metrics"]
    for p in POLICIES:
        if p == "LA100":
            y = [1.0, 1.0, 1.0]  # T_decide <= T_budget by construction at 100 ms
        else:
            y = [base[p]["feas_share_by_budget"][k] for k in keys]
        ax.plot(budgets, y, markersize=MS, **PANEL_STYLES[p])
    ax.set_xlabel(r"Budget $T_{\mathrm{budget}}$ (s)")
    ax.set_ylabel("Within-budget share")
    ax.set_ylim(0.65, 1.03)
    ax.set_title("(e)", loc="left")
    ax.set_xticks(budgets)

    # (f) epsilon sweep (TOA-S) vs greedy reference
    ax = axes[2][1]
    tags = ["eps_0.02", "base", "eps_0.04", "eps_0.05", "eps_0.06"]
    x = [0.02, 0.03, 0.04, 0.05, 0.06]
    ax.axhline(d["base"]["metrics"]["Greedy"]["cum_churn"], color="black",
               linestyle=":", linewidth=2.8)
    ax.plot(x, series(d, tags, "TOA-S", "cum_churn"), markersize=MS,
            **PANEL_STYLES["TOA-S"])
    ax.set_xlabel(r"Margin $\varepsilon$")
    ax.set_ylabel("Cumulative churn")
    ax.set_title("(f)", loc="left")
    ax.set_xticks([0.02, 0.04, 0.06])

    for row in axes:
        for ax in row:
            ax.grid(alpha=0.3)

    handles = [plt.Line2D([], [], markersize=MS, label=PANEL_LABELS[p],
                          **PANEL_STYLES[p]) for p in POLICIES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    out = os.path.join(fig_dir, "fig16-sensitivity-panels.png")
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close('all')

    return {"figure": "Fig. 5", "file": "fig16-sensitivity-panels.png"}
