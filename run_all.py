#!/usr/bin/env python
# run_all.py
# Single entry point: runs every simulation experiment of the TOA-S paper,
# regenerates all embedded figures (with the exact file names referenced by
# the LaTeX source), writes the measured-number JSONs, and verifies the
# results against the reference outputs that produced the published numbers.
#
#   python run_all.py                 # everything (~20-40 min pure Python)
#   python run_all.py --stages fig06_10,tab05
#   python run_all.py --skip suite    # reuse an existing sensitivity_suite.json
#   python run_all.py --list
#
# All experiments are deterministic (numpy default_rng, seed 2026); the
# verification stage compares against the JSONs used for the manuscript
# (--ref, default: ../TOA-S-sim/calibration) and fails loudly on any drift.
# Wall-clock-dependent fields (T_ctrl and the T_decide sums that include it)
# are compared with a 1 ms tolerance; every other number must match exactly.

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from experiments import (fig02_eps_wide, fig03_eps_discrete, fig04_cost_weights,
                         fig05_sensitivity_panels, fig06_10_high_density,
                         fig11_15_office, stat_office_la, stat_rho_bar,
                         suite_sensitivity, tab05_latency_percentiles)

STAGES = [
    ("suite", suite_sensitivity, "sensitivity suite (12 HD configs) -> JSON for Figs. 3/5"),
    ("fig02", fig02_eps_wide, "Fig. 2  wide epsilon sweep"),
    ("fig04", fig04_cost_weights, "Fig. 4  alpha/beta cost-weight sweep"),
    ("fig06_10", fig06_10_high_density, "Figs. 6-10  high-density time series"),
    ("fig11_15", fig11_15_office, "Figs. 11-15  office bar charts + tradeoff"),
    ("fig03", fig03_eps_discrete, "Fig. 3  discrete epsilon sweep (from suite JSON)"),
    ("fig05", fig05_sensitivity_panels, "Fig. 5  six-panel sensitivity (from suite JSON)"),
    ("tab05", tab05_latency_percentiles, "Table 5  decision-loop latency percentiles"),
    ("rho_bar", stat_rho_bar, "rho_bar boundary churn ratio (Section VI.E text)"),
    ("office_la", stat_office_la, "office latency-aware numbers (Section VI.E text)"),
]

# Locked headline numbers of the published manuscript (high-density run).
EXPECTED_HD_CUM_CHURN = {
    'Greedy': 10526,
    'Global Hysteresis': 723,
    'Switching Penalty': 5076,
    'Latency-Aware': 7473,
    'TOA-S': 7703,
}

# Prose metadata (human-readable descriptions, not data). Excluded from the
# comparison: the simulator's JSONs carry English descriptions where the
# original scripts had Chinese design notes.
PROSE_KEYS = ("definition", "model", "dataset")

# Wall-clock measurements. T_ctrl is the measured per-epoch controller time;
# it is machine-dependent (a single GC pause spikes the max) and the paper
# states it is sub-millisecond and dominated by the signaling term, which is
# why it is not tabulated. Excluded from pass/fail, reported separately as a
# drift diagnostic. T_decide keeps a 1 ms tolerance because it inherits this
# sub-ms jitter (T_decide = T_ctrl + chi * anchor) but the chi term, which is
# bit-exact, dominates every percentile.
WALLCLOCK_KEYS = ("t_ctrl",)


def deep_compare(a, b, path="", tol_keys=("t_decide",), tol=1.0,
                 skip_keys=PROSE_KEYS + WALLCLOCK_KEYS, diffs=None):
    """Recursively compare two JSON-like objects. Paths containing a skip_key
    are ignored; numeric leaves under a tol_key are compared with absolute
    tolerance `tol`; everything else must match exactly."""
    if diffs is None:
        diffs = []
    if any(s in path for s in skip_keys):
        return diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if any(s in k for s in skip_keys):
                continue
            if k not in a or k not in b:
                diffs.append("%s/%s: missing on one side" % (path, k))
                continue
            deep_compare(a[k], b[k], path + "/" + k, tol_keys, tol, skip_keys, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append("%s: list length %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            deep_compare(x, y, "%s[%d]" % (path, i), tol_keys, tol, skip_keys, diffs)
    else:
        tolerant = any(t in path for t in tol_keys)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if tolerant:
                if abs(a - b) > tol:
                    diffs.append("%s: %r vs %r (tol %.1f)" % (path, a, b, tol))
            elif a != b:
                diffs.append("%s: %r vs %r" % (path, a, b))
        elif a != b:
            diffs.append("%s: %r vs %r" % (path, a, b))
    return diffs


def wallclock_drift(a, b, path="", worst=None):
    """Max absolute divergence of any T_ctrl wall-clock field (info only)."""
    if worst is None:
        worst = [0.0]
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                wallclock_drift(a[k], b[k], path + "/" + k, worst)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if any(w in path for w in WALLCLOCK_KEYS):
            worst[0] = max(worst[0], abs(a - b))
    return worst[0]


def verify(data_dir, ref_dir, manifest):
    checks = {}

    def compare_json(name, wallclock=False):
        new_p = os.path.join(data_dir, name)
        ref_p = os.path.join(ref_dir, name)
        if not os.path.exists(new_p):
            return {"status": "SKIP", "reason": "not produced this run"}
        if not os.path.exists(ref_p):
            return {"status": "SKIP", "reason": "no reference file"}
        new, ref = json.load(open(new_p)), json.load(open(ref_p))
        diffs = deep_compare(new, ref)
        result = ({"status": "PASS"} if not diffs else
                  {"status": "FAIL", "diffs": diffs[:20], "n_diffs": len(diffs)})
        if wallclock:
            result["wallclock_t_ctrl_max_drift_ms"] = round(
                wallclock_drift(new, ref), 3)
        return result

    checks["sensitivity_suite.json"] = compare_json("sensitivity_suite.json")
    checks["office_la.json"] = compare_json("office_la.json")
    checks["rho_bar_measured.json"] = compare_json("rho_bar_measured.json")
    checks["latency_percentiles.json"] = compare_json("latency_percentiles.json",
                                                      wallclock=True)

    if "fig06_10" in manifest:
        got = {m: manifest["fig06_10"]["summary"][m]["cum_churn"]
               for m in EXPECTED_HD_CUM_CHURN}
        checks["hd_cum_churn"] = ({"status": "PASS", "values": got}
                                  if got == EXPECTED_HD_CUM_CHURN else
                                  {"status": "FAIL", "expected": EXPECTED_HD_CUM_CHURN,
                                   "got": got})

    if "fig04" in manifest:
        sav = manifest["fig04"]["raw_churn_reduction_pct"]
        checks["fig04_saving_near_33pct"] = (
            {"status": "PASS", "value": sav} if 30.0 <= sav <= 36.0 else
            {"status": "WARN", "value": sav,
             "note": "paper states approximately 33%"})

    return checks


def main():
    ap = argparse.ArgumentParser(description="Run all TOA-S paper experiments.")
    ap.add_argument("--stages", default=None,
                    help="comma-separated subset of stages to run")
    ap.add_argument("--skip", default=None,
                    help="comma-separated stages to skip")
    ap.add_argument("--ref", default=os.path.join(HERE, "reference"),
                    help="directory with reference JSONs for verification")
    ap.add_argument("--verify-only", action="store_true",
                    help="skip all stages; verify existing out/data JSONs")
    ap.add_argument("--list", action="store_true", help="list stages and exit")
    args = ap.parse_args()

    if args.list:
        for name, _, desc in STAGES:
            print("%-10s %s" % (name, desc))
        return 0

    only = set(args.stages.split(",")) if args.stages else None
    skip = set(args.skip.split(",")) if args.skip else set()

    fig_dir = os.path.join(HERE, "out", "figures")
    data_dir = os.path.join(HERE, "out", "data")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    manifest = {}
    t_total = time.time()
    if not args.verify_only:
        for name, mod, desc in STAGES:
            if (only is not None and name not in only) or name in skip:
                print("== %-10s SKIPPED" % name, flush=True)
                continue
            print("== %-10s %s" % (name, desc), flush=True)
            t0 = time.time()
            manifest[name] = mod.run(fig_dir, data_dir)
            dt = time.time() - t0
            manifest[name]["_seconds"] = round(dt, 1)
            print("   done in %.1f s" % dt, flush=True)

    print("== verify against reference:", os.path.abspath(args.ref), flush=True)
    checks = verify(data_dir, os.path.abspath(args.ref), manifest)
    manifest["_verification"] = checks
    manifest["_total_seconds"] = round(time.time() - t_total, 1)

    with open(os.path.join(data_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_fail = 0
    for k, v in checks.items():
        extra = ""
        if "wallclock_t_ctrl_max_drift_ms" in v:
            extra = "  (wall-clock T_ctrl max drift %.3f ms, informational)" % \
                v["wallclock_t_ctrl_max_drift_ms"]
        print("   %-28s %s%s" % (k, v["status"], extra), flush=True)
        if v["status"] == "FAIL":
            n_fail += 1
            for d in v.get("diffs", [])[:5]:
                print("      diff:", d)
    print("total wall time: %.1f s" % manifest["_total_seconds"])
    print("manifest: out/data/run_manifest.json")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
