"""Audit tools: deflated Sharpe, holdout seal, trial counter (synthetic data, labelled as such)."""

import numpy as np
import pandas as pd
import pytest

from src.acc import dsr, holdout_guard
from src.acc.portfolio import deflated_sharpe


def test_dsr_matches_reference_when_periods_equal():
    rng = np.random.default_rng(0)  # SYNTHETIC returns
    trials = [rng.normal(0.001, 0.02, 500) for _ in range(10)]
    x = trials[3]
    srs = [dsr.moments(t)["sr"] for t in trials]
    m = dsr.moments(x)
    ref = deflated_sharpe(m["sr"], m["n"], 10, float(np.var(srs, ddof=1)), m["skew"], m["kurt"])
    got = dsr.dsr(x, periods_per_year=1, n_trials=10, trial_srs_annual=srs)["dsr"]
    assert got == pytest.approx(ref, abs=1e-9)


def test_dsr_falls_with_more_trials():
    rng = np.random.default_rng(1)
    x = rng.normal(0.002, 0.02, 800)
    srs = list(rng.normal(0.0, 0.05, 30))
    a = dsr.dsr(x, 50, 5, srs)["dsr"]
    b = dsr.dsr(x, 50, 100, srs)["dsr"]
    assert b < a


def test_psr_noise_is_near_half():
    rng = np.random.default_rng(2)
    vals = [dsr.psr(rng.normal(0, 1, 400)) for _ in range(200)]
    assert 0.4 < float(np.mean(vals)) < 0.6


def test_holdout_sealed_by_default():
    with pytest.raises(holdout_guard.HoldoutSealed):
        holdout_guard.check()
    with pytest.raises(holdout_guard.HoldoutSealed):
        holdout_guard.assert_outside(pd.to_datetime(["2026-06-01"]))
    holdout_guard.assert_outside(pd.to_datetime(["2026-05-08", "2026-11-10"]))  # outside: fine


def test_unseal_is_scoped():
    with holdout_guard.unseal("test"):
        holdout_guard.check()
    with pytest.raises(holdout_guard.HoldoutSealed):
        holdout_guard.check()


def test_acc_run_holdout_rows_is_guarded():
    import scripts.acc_run as A

    df = pd.DataFrame({"date": pd.to_datetime(["2026-04-01", "2026-06-01"]), "end": pd.NaT, "fwd": [0.1, 0.2]})
    with pytest.raises(holdout_guard.HoldoutSealed):
        A.holdout_rows(df)
    with holdout_guard.unseal("test"):
        assert len(A.holdout_rows(df)) == 1


def test_trial_counter_is_idempotent(tmp_path, monkeypatch):
    from src.acc import mlog

    monkeypatch.setenv("SENSEI_HOME", str(tmp_path))
    assert mlog.register_trial("q", "a") == 1
    assert mlog.register_trial("q", "a") == 1
    assert mlog.register_trial("q", "b") == 2
    assert mlog.n_trials("q") == 2
