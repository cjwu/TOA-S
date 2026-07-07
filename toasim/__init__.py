"""toasim: simulation package for the TOA-S manuscript (OJ-COMS).

Reproduces every simulation figure and measured number in the paper from
a single entry point (run_all.py).  All randomness flows through
numpy.random.default_rng(2026); the per-experiment RNG call order is kept
identical to the scripts that produced the published results, so every
trajectory is bit-exact with the paper.
"""

SEED = 2026
ANCHOR_MS = 35.8  # Berlin V2X unloaded RTT p50 (p95=57.0, p99=79.9); see calibration/
