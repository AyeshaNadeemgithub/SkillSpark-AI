"""PERF-01..06 as automated checks. Limits are generous (measured times are ~100x smaller, see
evaluation/results/performance.md) so the tests only catch a real slowdown, not a busy laptop."""
from evaluation.eval_performance import measure

LIMIT_S = {"PERF-01": 0.5, "PERF-02": 0.5, "PERF-03": 1.0, "PERF-04": 0.5, "PERF-05": 2.0, "PERF-06": 2.0}


def test_performance_limits():
    df = measure(repeats=5)
    for name, row in df.iterrows():
        key = name.split()[0]
        if key in LIMIT_S:
            assert row["median_s"] < LIMIT_S[key], f"{name}: {row['median_s']:.3f}s"
