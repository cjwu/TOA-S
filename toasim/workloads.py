# workloads.py
# Workload generators. Each class reproduces, RNG-call for RNG-call, the
# generator of the script that produced the published figures, so that every
# policy trajectory is bit-exact with the paper (policies consume no
# randomness). Do not reorder any rng call.
#
#   HighDensityWorkload : Section VI.A high-density generator (paper
#                         Figs. 6-10, Fig. 5 panels, Table 5 A, rho_bar).
#   OfficeTraffic       : Section VI.A realistic office generator (paper
#                         Figs. 11-15, Table 5 B, rho_bar, office LA numbers).
#                         One rng instance is shared across the 20 runs.
#   EpsWideWorkload     : uncorrelated-noise sweep workload of Fig. 2.
#   StressTestWorkload  : static high-contention workload of Fig. 4
#                         (alpha/beta cost-weight sweep).

import numpy as np


class HighDensityWorkload:
    """High-density cellular workload (originally 6.4.py).

    Anchor/contender/background population with AR(1) valuations and
    5%-per-epoch membership turnover. The constructor and epochs() consume
    the rng in exactly the original order, including the per-epoch
    A_of_t(t) draw whose value is unused (kept for stream compatibility).
    """

    B = 600  # boundary contenders

    def __init__(self, rng, N=2000, T=5000, K=100,
                 member_churn=0.05, A_high_mean=1000):
        self.rng = rng
        self.N, self.T, self.K = N, T, K
        self.member_churn = member_churn

        H = K - 3
        self.H = H
        self.anchor_ids = np.arange(H)
        self.boundary_ids = np.arange(H, H + self.B)
        self.bg_ids = np.arange(H + self.B, N)

        self.mu = np.zeros(N, dtype=float)
        self.mu[self.anchor_ids] = 0.90
        self.mu[self.boundary_ids] = 0.60
        self.mu[self.bg_ids] = 0.30

        self.sigma = np.zeros(N, dtype=float)
        self.sigma[self.anchor_ids] = 0.003
        self.sigma[self.boundary_ids] = 0.020
        self.sigma[self.bg_ids] = 0.020

        self.rho = 0.95
        self.v = self.mu.copy()

        self.p_lull = 0.12
        self.A_high_mean, self.A_high_std = A_high_mean, 60
        self.A_lull_mean, self.A_lull_std = 70, 20

        A0 = self._A_of_t(0)
        self.active = self._init_active(A0)
        self.inactive = np.setdiff1d(np.arange(N), self.active, assume_unique=False)
        self.A0 = int(A0)

    def _A_of_t(self, t):
        rng = self.rng
        if rng.random() < self.p_lull:
            a = int(np.round(rng.normal(self.A_lull_mean, self.A_lull_std)))
        else:
            a = int(np.round(rng.normal(self.A_high_mean, self.A_high_std)))
        return max(self.H + 1, min(self.N, a))

    def _init_active(self, A_init):
        rest_pool = np.setdiff1d(np.arange(self.N), self.anchor_ids, assume_unique=False)
        rest = self.rng.choice(rest_pool, size=A_init - self.H, replace=False)
        return np.concatenate([self.anchor_ids, rest])

    def epochs(self):
        """Yield (t, active_array, valuation_array) for t = 0..T-1."""
        rng = self.rng
        for t in range(self.T):
            self._A_of_t(t)  # value unused; consumes rng exactly as the original

            if t > 0:
                C = max(1, int(np.round(self.member_churn * len(self.active))))
                non_anchor_active = np.setdiff1d(self.active, self.anchor_ids)
                non_anchor_inactive = np.setdiff1d(self.inactive, self.anchor_ids)
                C_eff = min(C, len(non_anchor_active), len(non_anchor_inactive))
                if C_eff > 0:
                    drop = rng.choice(non_anchor_active, size=C_eff, replace=False)
                    add = rng.choice(non_anchor_inactive, size=C_eff, replace=False)
                    self.active = np.setdiff1d(self.active, drop)
                    self.active = np.concatenate([self.active, add])
                    self.inactive = np.setdiff1d(self.inactive, add)
                    self.inactive = np.concatenate([self.inactive, drop])

            noise = rng.normal(0.0, self.sigma[self.active], size=len(self.active))
            self.v[self.active] = (self.mu[self.active]
                                   + self.rho * (self.v[self.active] - self.mu[self.active])
                                   + noise)
            self.v[self.active] = np.clip(self.v[self.active], 0.0, 1.0)

            yield t, self.active, self.v


class OfficeTraffic:
    """Realistic office workload (originally 6.5.py / 6.5-avg.py).

    Poisson arrivals (rate 1.1), log-normal session durations (5.2, 0.9),
    Pareto(3.0) valuations normalized to [0, 1], AR(1) noise (rho 0.9,
    innovation 0.01) plus a common jitter term (0.008). The caller passes a
    shared rng so that consecutive runs continue the same stream, exactly
    as the original scripts' module-level rng did.
    """

    def __init__(self, rng, K=100):
        self.rng = rng
        self.K = K
        self.session_mean_log = 5.2
        self.session_sigma_log = 0.9
        self.arrival_rate = 1.1
        self.pareto_shape = 3.0
        self.rho = 0.9
        self.noise_std = 0.01
        self.common_std = 0.008
        self.active_users = {}
        self.next_uid = 0

    def step(self, t):
        rng = self.rng
        for uid in list(self.active_users.keys()):
            if self.active_users[uid]['end_t'] <= t:
                del self.active_users[uid]
        n_new = rng.poisson(self.arrival_rate)
        for _ in range(n_new):
            duration = int(rng.lognormal(self.session_mean_log, self.session_sigma_log))
            duration = max(duration, 1)
            base_v = min(rng.pareto(self.pareto_shape), 10.0) / 10.0
            self.active_users[self.next_uid] = {
                'base_v': base_v, 'e': 0.0, 'end_t': t + duration, 'curr_v': base_v}
            self.next_uid += 1
        common = rng.normal(0, self.common_std)
        for uid in self.active_users:
            e_prev = self.active_users[uid]['e']
            e_new = self.rho * e_prev + rng.normal(0, self.noise_std)
            self.active_users[uid]['e'] = e_new
            v_t = np.clip(self.active_users[uid]['base_v'] + e_new + common, 0.0, 1.0)
            self.active_users[uid]['curr_v'] = v_t
        return list(self.active_users.keys())

    def v_map(self, active_uids):
        return {uid: self.active_users[uid]['curr_v'] for uid in active_uids}


class EpsWideWorkload:
    """Uncorrelated-noise sweep workload of Fig. 2 (originally 6.2.py).

    Pareto base valuations, i.i.d. Gaussian per-epoch noise (std 0.05,
    the harshest case for stabilization), and a bursty active trace with
    5% membership turnover per epoch. All randomness is drawn in the
    constructor; run() is deterministic, so the same instance is reused
    across the whole epsilon sweep.
    """

    def __init__(self, rng, n_users=2000, k=100, t_epochs=3000):
        self.N = n_users
        self.K = k
        self.T = t_epochs

        raw_val = rng.pareto(a=3, size=self.N)
        self.base_vals = raw_val / np.mean(raw_val)
        self.noise = rng.normal(0, 0.05, size=(self.T, self.N))
        self.active_mask = self._generate_active_trace(rng, churn_rate=0.05)

    def _generate_active_trace(self, rng, churn_rate):
        mask = np.zeros((self.T, self.N), dtype=bool)
        curr_active = rng.choice(self.N, 1000, replace=False)
        mask[0, curr_active] = True
        for t in range(1, self.T):
            if rng.random() < 0.12:
                target = int(rng.normal(70, 20))
            else:
                target = int(rng.normal(1000, 60))
            target = np.clip(target, 10, self.N)

            n_leave = int(len(curr_active) * churn_rate)
            if n_leave > 0:
                leavers = rng.choice(curr_active, n_leave, replace=False)
                curr_active = np.setdiff1d(curr_active, leavers)

            curr_n = len(curr_active)
            if curr_n < target:
                pool = np.setdiff1d(np.arange(self.N), curr_active)
                add = min(len(pool), target - curr_n)
                if add > 0:
                    new = rng.choice(pool, add, replace=False)
                    curr_active = np.concatenate([curr_active, new])
            elif curr_n > target:
                remove = curr_n - target
                drop = rng.choice(curr_active, remove, replace=False)
                curr_active = np.setdiff1d(curr_active, drop)

            mask[t, curr_active] = True
        return mask

    def run(self, epsilon):
        """Single-boundary TOA-S vs its own greedy trace; returns
        (oscillatory churn on common actives, total utility)."""
        total_oscillatory_churn = 0
        total_utility = 0
        prev_alloc = set()
        prev_active_set = set()
        b_prev = None

        for t in range(self.T):
            vals = self.base_vals + self.noise[t]
            active_idx = np.where(self.active_mask[t])[0]
            current_active_set = set(active_idx)

            if len(active_idx) <= self.K:
                curr_alloc = set(active_idx)
                b_curr = None
            else:
                sorted_cands = sorted(active_idx, key=lambda i: vals[i], reverse=True)
                core_set = set(sorted_cands[:self.K - 1])
                b_greedy = sorted_cands[self.K - 1]

                b_final = b_greedy
                if b_prev is not None and b_prev in active_idx:
                    if b_prev not in core_set:
                        v_prev = vals[b_prev]
                        v_greedy = vals[b_greedy]
                        if v_prev >= v_greedy - epsilon:
                            b_final = b_prev

                curr_alloc = core_set.union({b_final})
                b_curr = b_final

            u_t = sum(vals[i] for i in curr_alloc)
            total_utility += u_t

            if t > 0:
                common_users = current_active_set.intersection(prev_active_set)
                alloc_common_curr = curr_alloc.intersection(common_users)
                alloc_common_prev = prev_alloc.intersection(common_users)
                churn_t = len(alloc_common_curr.symmetric_difference(alloc_common_prev))
                total_oscillatory_churn += churn_t

            prev_alloc = curr_alloc
            prev_active_set = current_active_set
            b_prev = b_curr

        return total_oscillatory_churn, total_utility


class StressTestWorkload:
    """Static high-contention workload of Fig. 4 (originally 6.3.py).

    H = K-3 anchors at 0.95 leave three slots contested by 600 candidates
    at 0.60; white noise (std 0.002) below the margin. The active set is
    static (1000 users drawn once). run() draws a fresh noise block from
    the shared rng on every call, exactly as the original: the greedy run
    and the TOA-S run see different noise realizations by design, and the
    call order (greedy first, then TOA-S) must be preserved.
    """

    def __init__(self, rng, n_users=2000, k=100, t_epochs=5000):
        self.rng = rng
        self.N = n_users
        self.K = k
        self.T = t_epochs

        H = k - 3
        B = 600
        self.anchor_ids = np.arange(H)
        self.boundary_ids = np.arange(H, H + B)
        self.bg_ids = np.arange(H + B, self.N)

        self.mu = np.zeros(self.N, dtype=float)
        self.mu[self.anchor_ids] = 0.95
        self.mu[self.boundary_ids] = 0.60
        self.mu[self.bg_ids] = 0.30

        self.noise_sigma = 0.002
        self.active_mask = self._generate_active_trace_static()

    def _generate_active_trace_static(self):
        mask = np.zeros((self.T, self.N), dtype=bool)
        active_ids = np.concatenate([
            self.anchor_ids,
            self.boundary_ids,
            self.rng.choice(self.bg_ids,
                            1000 - len(self.anchor_ids) - len(self.boundary_ids),
                            replace=False)
        ])
        for t in range(self.T):
            mask[t, active_ids] = True
        return mask

    def run(self, epsilon):
        """Returns (raw symmetric-difference churn, total utility)."""
        total_osc_churn = 0
        total_utility = 0
        prev_alloc = set()
        b_prev = None

        noises = self.rng.normal(0, self.noise_sigma, size=(self.T, self.N))

        for t in range(self.T):
            vals = self.mu + noises[t]
            active_idx = np.where(self.active_mask[t])[0]

            if len(active_idx) <= self.K:
                curr_alloc = set(active_idx)
                b_curr = None
            else:
                sorted_cands = sorted(active_idx, key=lambda i: vals[i], reverse=True)
                core_set = set(sorted_cands[:self.K - 1])
                b_greedy = sorted_cands[self.K - 1]

                b_final = b_greedy
                if b_prev is not None and b_prev in active_idx:
                    if b_prev not in core_set:
                        v_prev = vals[b_prev]
                        v_greedy = vals[b_greedy]
                        if v_prev >= v_greedy - epsilon:
                            b_final = b_prev

                curr_alloc = core_set.union({b_final})
                b_curr = b_final

            total_utility += sum(vals[i] for i in curr_alloc)

            if t > 0:
                churn_t = len(curr_alloc.symmetric_difference(prev_alloc))
                total_osc_churn += churn_t

            prev_alloc = curr_alloc
            b_prev = b_curr

        return total_osc_churn, total_utility
