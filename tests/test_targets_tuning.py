"""Resumed Optuna tuning must not replay earlier trials."""

import pytest

optuna = pytest.importorskip("optuna")

from src.targets.tuning import duplicate_of, n_unique, open_study, tune_seed  # noqa: E402


def _objective(trial):
    return trial.suggest_float("x", 0, 1) ** 2 + trial.suggest_int("n", 1, 100) * 1e-3


def _run(storage, n):
    study, stale = open_study("s", storage)
    study.optimize(_objective, n_trials=n)
    return study, stale


def test_fixed_seed_per_call_replays_trials(tmp_path):
    """The old behaviour, kept as a reference for why the seed moves."""
    url = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    for _ in range(2):
        s = optuna.create_study(study_name="s", storage=url, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=42))
        s.optimize(_objective, n_trials=3)
    p = [t.params for t in s.trials]
    assert p[3:6] == p[0:3]


def test_resume_does_not_repeat_trials(tmp_path):
    url = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    for _ in range(3):
        study, _ = _run(url, 3)
    params = [tuple(sorted(t.params.items())) for t in study.trials]
    assert len(params) == 9 and len(set(params)) == 9
    assert tune_seed(0) != tune_seed(3)


def test_stale_running_trial_failed_and_duplicates_detected(tmp_path):
    url = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    study, _ = _run(url, 2)
    study.ask()  # simulates a process killed mid-trial
    study, stale = open_study("s", url)
    assert stale == [2]
    assert study.trials[2].state == optuna.trial.TrialState.FAIL

    study.enqueue_trial(study.trials[0].params)
    t = study.ask()
    _objective(t)
    assert duplicate_of(study, t) == 0
    t.set_user_attr("duplicate_of", 0)
    study.tell(t, 0.0)
    assert n_unique(study) == 2
