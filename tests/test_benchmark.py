"""
Properties of the benchmark harness itself (examples/benchmark.py), not of one algorithm.
"""

import importlib.util
from pathlib import Path

import numpy as np

from adlab import data
from adlab.residual import ResidualDetector

_spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).resolve().parents[1] / "examples" / "benchmark.py")
benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark)


def test_residual_cusum_is_causal():
    """Changing the future must not change the score now, or it could not run live (lesson 12)."""
    train, _ = data.make_dataset(n_train=3, n_test=0, length=1500, seed=4)
    X, _, _, rid = data.stack(train)
    res = ResidualDetector(lags=5).fit(X, rid)
    run = data.simulate_run(1500, seed=5)
    before = benchmark.residual_cusum(res, run.X)
    data.inject(run, "level_shift", "egt", 800, 400, magnitude=3.0)
    after = benchmark.residual_cusum(res, run.X)
    assert np.array_equal(before[:800], after[:800])
    assert after[800:].max() > before[800:].max()
