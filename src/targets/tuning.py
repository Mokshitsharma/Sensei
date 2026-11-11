"""Resumable Optuna study for the price-target models.

`targets_run.py --stage tune` is called repeatedly until the trial budget is
used. A TPESampler with a fixed seed re-created on every call replays the
same first suggestions, so resumed runs repeated earlier trials (h1 trials
7-9 = 0-2). The sampler is now seeded with base seed + trials already in the
study, trials left RUNNING by an interrupted call are marked FAIL, and a
trial whose params equal an earlier COMPLETE trial is tagged `duplicate_of`
and pruned instead of being trained again. Only COMPLETE, non-duplicate
trials count toward --max-trials.
"""

from __future__ import annotations

import optuna

TUNE_SEED = 42


def tune_seed(n_existing: int, base: int = TUNE_SEED) -> int:
    return base + n_existing


def open_study(name: str, storage: str, base_seed: int = TUNE_SEED) -> tuple[optuna.Study, list[int]]:
    """Load or create the study, fail stale RUNNING trials, reseed the sampler.
    Returns (study, numbers of trials marked FAIL)."""
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True, direction="minimize")
    stale = [t.number for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.RUNNING])]
    for n in stale:
        study.tell(n, state=optuna.trial.TrialState.FAIL)
    study.sampler = optuna.samplers.TPESampler(seed=tune_seed(len(study.trials), base_seed))
    return study, stale


def duplicate_of(study: optuna.Study, trial: optuna.trial.BaseTrial) -> int | None:
    """Number of an earlier COMPLETE trial with exactly the same params, if any."""
    for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]):
        if t.number != trial.number and t.params == trial.params:
            return t.number
    return None


def n_unique(study: optuna.Study) -> int:
    """COMPLETE trials not tagged as a duplicate."""
    return sum("duplicate_of" not in t.user_attrs
               for t in study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE]))
