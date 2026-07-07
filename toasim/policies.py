# policies.py
# Allocation policies. Two implementation families are kept deliberately
# separate and are NOT unified:
#
#   * array policies (suffix `_arr`): operate on a numpy valuation array
#     indexed by integer request id. Used by the high-density experiments
#     (paper Figs. 6-10, Fig. 5 panels, Table 5 scenario A). Top-k selection
#     uses np.argpartition, whose tie handling differs from a stable sort.
#
#   * uid-map policies (suffix `_uid`): operate on a {uid: valuation} dict
#     with Python's stable sort. Used by the office experiments
#     (paper Figs. 11-15, Table 5 scenario B).
#
# Merging the two would change tie-breaking and break bit-exact
# reproduction of the published trajectories. None of the policies
# consumes random numbers; trajectories depend only on the workload stream.

import numpy as np


# ---------------------------------------------------------------
# Array family (high-density scenario; verbatim from 6.4.py)
# ---------------------------------------------------------------

def top_k(v_arr, k, idx):
    if len(idx) <= k:
        return tuple(sorted(idx.tolist()))
    vv = v_arr[idx]
    pick = idx[np.argpartition(-vv, k - 1)[:k]]
    return tuple(sorted(pick.tolist()))


def greedy_arr(v_arr, active_idx, K):
    return top_k(v_arr, K, active_idx)


def toas_arr(v_arr, active_idx, K, tau_val, eps_val, prev_alloc):
    admitted = active_idx[v_arr[active_idx] >= tau_val]
    if len(admitted) <= K:
        return tuple(sorted(admitted.tolist()))
    core = top_k(v_arr, K - 1, admitted)
    core_set = set(core)
    rest = np.array([i for i in admitted if i not in core_set], dtype=int)
    b_new = rest[int(np.argmax(v_arr[rest]))]
    b_prev = None
    if prev_alloc is not None:
        cand = list(set(prev_alloc) - core_set)
        if cand:
            cand = np.array(cand, dtype=int)
            b_prev = cand[int(np.argmin(v_arr[cand]))]
    if b_prev is not None and v_arr[b_prev] >= v_arr[b_new] - eps_val:
        return tuple(sorted(core_set | {b_prev}))
    return tuple(sorted(core_set | {b_new}))


def global_hysteresis_arr(v_arr, active_idx, K, prev_alloc, eps_g):
    greedy_alloc = top_k(v_arr, K, active_idx)
    if prev_alloc is None:
        return greedy_alloc
    prev_set = set(prev_alloc)
    active_set = set(active_idx)
    incumbents = list(prev_set.intersection(active_set))
    keep_alloc_list = incumbents
    if len(incumbents) < K:
        remainder = list(active_set - set(incumbents))
        if remainder:
            remainder_arr = np.array(remainder, dtype=int)
            fill_count = K - len(incumbents)
            fillers = top_k(v_arr, fill_count, remainder_arr)
            keep_alloc_list.extend(fillers)
    elif len(incumbents) > K:
        incumbents_arr = np.array(incumbents, dtype=int)
        keep_alloc_list = top_k(v_arr, K, incumbents_arr)
    keep_alloc = tuple(sorted(keep_alloc_list))
    u_greedy = np.sum(v_arr[list(greedy_alloc)])
    u_keep = np.sum(v_arr[list(keep_alloc)])
    if u_greedy - u_keep >= eps_g:
        return greedy_alloc
    return keep_alloc


def switching_penalty_arr(v_arr, active_idx, K, prev_alloc, lam):
    if prev_alloc is None:
        return top_k(v_arr, K, active_idx)
    v_mod = v_arr.copy()
    prev_set = set(prev_alloc)
    valid_incumbents = np.array(list(prev_set.intersection(set(active_idx))), dtype=int)
    if len(valid_incumbents) > 0:
        v_mod[valid_incumbents] += lam
    return top_k(v_mod, K, active_idx)


def latency_aware_arr(v_arr, active_arr, K, prev_alloc, budget_events):
    """Greedy target under a per-epoch signaling-event budget (R2.5 baseline).

    Vacancy refills first (1 event each), then highest-gain swaps
    (2 events each); the remaining reconfigurations are deferred, so
    T_decide <= T_budget by construction.
    """
    if prev_alloc is None:
        return top_k(v_arr, K, active_arr)
    active_set = set(active_arr.tolist())
    survivors = [i for i in prev_alloc if i in active_set]
    surv_set = set(survivors)
    outside = np.array([i for i in active_arr.tolist() if i not in surv_set], dtype=int)
    if len(outside):
        outside = outside[np.argsort(-v_arr[outside])]
    curr = list(survivors)
    events, oi = 0, 0
    while len(curr) < K and oi < len(outside) and events < budget_events:
        curr.append(int(outside[oi])); oi += 1; events += 1
    inc_sorted = sorted(curr, key=lambda i: v_arr[i])  # weakest incumbents first
    ci = 0
    while events + 2 <= budget_events and oi < len(outside) and ci < len(inc_sorted):
        e, l = int(outside[oi]), inc_sorted[ci]
        if v_arr[e] > v_arr[l]:
            curr.remove(l); curr.append(e)
            oi += 1; ci += 1; events += 2
        else:
            break
    return tuple(sorted(curr))


# ---------------------------------------------------------------
# Uid-map family (office scenario; verbatim from 6.5-avg.py / office_la.py)
# ---------------------------------------------------------------

def greedy_uid(sorted_uids, K):
    return set(sorted_uids[:K])


def global_hysteresis_uid(v_map, sorted_uids, K, prev, eps_g):
    greedy_set = set(sorted_uids[:K])
    valid_prev = {u for u in prev if u in v_map}
    u_greedy = sum(v_map[u] for u in greedy_set)
    keep = list(valid_prev)
    if len(keep) < K:
        rem = [u for u in sorted_uids if u not in valid_prev]
        keep.extend(rem[:K - len(keep)])
    keep_set = set(keep)
    u_keep = sum(v_map[u] for u in keep_set)
    return greedy_set if u_greedy - u_keep > eps_g else keep_set


def switching_penalty_uid(v_map, active_uids, K, prev, lam):
    valid_prev = {u for u in prev if u in v_map}
    v_p = v_map.copy()
    for u in valid_prev:
        v_p[u] += lam
    sorted_p = sorted(active_uids, key=lambda u: v_p[u], reverse=True)
    return set(sorted_p[:K])


def toas_uid(v_map, sorted_uids, K, prev, eps):
    valid_prev = {u for u in prev if u in v_map}
    core_set = set(sorted_uids[:K - 1])
    b_greedy = sorted_uids[K - 1] if len(sorted_uids) >= K else None
    b_final = b_greedy
    if b_greedy is not None and valid_prev:
        incumbents = valid_prev - core_set
        if incumbents:
            b_prev = max(incumbents, key=lambda u: v_map[u])
            if v_map[b_prev] >= v_map[b_greedy] - eps:
                b_final = b_prev
    curr = core_set.copy()
    if b_final is not None:
        curr.add(b_final)
    return curr


def latency_aware_uid(v_map, sorted_uids, K, prev, budget_events):
    survivors = [u for u in prev if u in v_map]
    surv_set = set(survivors)
    outside = [u for u in sorted_uids if u not in surv_set]  # already value-sorted
    curr = list(survivors)
    events, oi = 0, 0
    while len(curr) < K and oi < len(outside) and events < budget_events:
        curr.append(outside[oi]); oi += 1; events += 1
    inc_sorted = sorted(curr, key=lambda u: v_map[u])
    ci = 0
    while events + 2 <= budget_events and oi < len(outside) and ci < len(inc_sorted):
        e_u, l_u = outside[oi], inc_sorted[ci]
        if v_map[e_u] > v_map[l_u]:
            curr.remove(l_u); curr.append(e_u)
            oi += 1; ci += 1; events += 2
        else:
            break
    return set(curr)
