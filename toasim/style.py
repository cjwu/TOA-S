# style.py
# Shared matplotlib styling so every regenerated figure matches the
# published one. Font sizes and line styles are copied from the original
# scripts (6.2.py / 6.4.py / 6.5-avg.py / plot_*.py).

import matplotlib

matplotlib.use("Agg")  # headless; run_all must never block on a window

RC_20 = {
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
}

RC_HD = {  # 6.4.py
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
}

RC_BAR = {  # 6.5-avg.py
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "lines.linewidth": 3,
}

RC_PANELS = {  # plot_sensitivity_panels.py
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
}

# Line styles of the five policies (high-density time-series figures).
HD_STYLES = {
    'Greedy': {'color': 'black', 'ls': ':', 'lw': 2.8},
    'Global Hysteresis': {'color': 'blue', 'ls': '--', 'lw': 2.5},
    'Switching Penalty': {'color': 'green', 'ls': '-.', 'lw': 2.5},
    'Latency-Aware': {'color': 'darkorange', 'ls': (0, (3, 1, 1, 1)), 'lw': 2.5},
    'TOA-S': {'color': 'red', 'ls': '-', 'lw': 3.2},
}
HD_LABEL_MAP = {'Latency-Aware': 'Latency-Aware (100 ms)'}

# Marker styles of the sensitivity panels (Fig. 5).
PANEL_STYLES = {
    "Greedy": {"color": "black", "ls": ":", "lw": 2.8, "marker": "o"},
    "GH": {"color": "blue", "ls": "--", "lw": 2.5, "marker": "s"},
    "SP": {"color": "green", "ls": "-.", "lw": 2.5, "marker": "^"},
    "LA100": {"color": "darkorange", "ls": (0, (3, 1, 1, 1)), "lw": 2.5, "marker": "D"},
    "TOA-S": {"color": "red", "ls": "-", "lw": 3.2, "marker": "v"},
}
PANEL_LABELS = {"Greedy": "Greedy", "GH": "Global Hysteresis",
                "SP": "Switching Penalty", "LA100": "Latency-Aware (100 ms)",
                "TOA-S": r"TOA-S ($\varepsilon=0.03$)"}

# Bar chart styling (office figures). Keyed by method name, not bar position,
# so a policy keeps its colour whether or not every method is present. The
# savings chart omits Greedy; positional colouring would otherwise recolour
# TOA-S and Switching Penalty there and break consistency with the other
# office figures. TOA-S stays red throughout, matching every line plot.
BAR_STYLE = {
    'Greedy': ('black', '/'),
    'Global Hysteresis': ('tab:blue', '\\'),
    'TOA-S': ('tab:red', 'x'),
    'Switching Penalty': ('tab:green', '+'),
}

TRADEOFF_COLORS = {
    'Greedy': 'black',
    'Global Hysteresis': 'tab:blue',
    'TOA-S': 'tab:red',
    'Switching Penalty': 'tab:green',
}
TRADEOFF_MARKERS = {
    'Greedy': 'o',
    'Global Hysteresis': 's',
    'TOA-S': '^',
    'Switching Penalty': 'D',
}
