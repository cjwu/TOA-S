# metrics.py
# Churn and boundary metrics. The churn scope follows Section III of the
# paper: only membership flips among requests active in both epochs count
# (the P restriction); arrivals and departures drive the controller's input
# but are not churn.

import numpy as np


def chi_of(prev_set, curr_set, prev_active, curr_active):
    """P-restricted membership flips |(S_t ^ S_{t-1}) & P|."""
    if prev_set is None:
        return 0
    return len((prev_set ^ curr_set) & (prev_active & curr_active))


def conditional_element_churn(curr, prev, active_now_set, active_prev_set):
    """6.4.py's original formulation of the same quantity (tuple inputs)."""
    if prev is None:
        return 0
    P = active_now_set.intersection(active_prev_set)
    return len((set(curr) & P).symmetric_difference(set(prev) & P))


def moving_avg(x, w=50):
    if w <= 1:
        return x.astype(float)
    return np.convolve(x, np.ones(w) / w, mode="same")


def boundary_of(alloc_ids, value_lookup):
    """Lowest-valued member of the admitted set (the rank-k member when |S|=K)."""
    if not alloc_ids:
        return None
    return min(alloc_ids, key=value_lookup)


class RhoTracker:
    """Boundary churn ratio rho_t = |Delta_t & {b_{t-1}, b_t}| / |Delta_t|
    (Section III.B), with Delta_t the P-restricted symmetric difference;
    the unrestricted (raw) variant is tracked alongside as a sensitivity
    check. rho_bar averages over all epochs, counting zero-churn epochs
    as 0; the churn-positive conditional mean is reported separately.
    """

    def __init__(self):
        self.rho_all = []
        self.rho_cond = []
        self.rho_all_raw = []
        self.rho_cond_raw = []
        self.churn_sizes = []
        self.num_hits = []

    def step(self, prev_set, curr_set, b_prev, b_curr, prev_active, curr_active):
        if prev_set is None:
            return
        B = {b_prev, b_curr} - {None}
        raw = prev_set ^ curr_set
        P = prev_active & curr_active
        delta = raw & P
        for d, all_l, cond_l in ((delta, self.rho_all, self.rho_cond),
                                 (raw, self.rho_all_raw, self.rho_cond_raw)):
            if d:
                r = len(d & B) / len(d)
                all_l.append(r)
                cond_l.append(r)
            else:
                all_l.append(0.0)
        if delta:
            self.churn_sizes.append(len(delta))
            self.num_hits.append(len(delta & B))

    def summary(self):
        n = len(self.rho_all)
        nc = len(self.rho_cond)
        return {
            "epochs": n,
            "churn_positive_share": round(nc / n, 4) if n else 0.0,
            "rho_bar_all_epochs": round(float(np.mean(self.rho_all)), 4) if n else 0.0,
            "rho_bar_churn_epochs": round(float(np.mean(self.rho_cond)), 4) if nc else 0.0,
            "rho_bar_all_epochs_raw_delta": round(float(np.mean(self.rho_all_raw)), 4) if n else 0.0,
            "rho_bar_churn_epochs_raw_delta": round(float(np.mean(self.rho_cond_raw)), 4) if self.rho_cond_raw else 0.0,
            "mean_churn_size_when_positive": round(float(np.mean(self.churn_sizes)), 3) if self.churn_sizes else 0.0,
            "numerator_hit_share_ge1": round(float(np.mean([h >= 1 for h in self.num_hits])), 4) if self.num_hits else 0.0,
            "numerator_hit_share_eq2": round(float(np.mean([h == 2 for h in self.num_hits])), 4) if self.num_hits else 0.0,
        }
