"""Combinatorial Purged Cross-Validation (Lopez de Prado, AFML ch. 12).

Pre-test dates are cut into N contiguous groups; each split tests on k
groups and trains on the rest, minus
  purge:   training rows whose label window [date, end] overlaps a test
           group's date span
  embargo: training rows dated within `embargo` trading days after a test
           group ends (labels there share information with the test rows)
With N=6, k=2 there are 15 splits and every row is tested in 5 of them.
`covering_splits` picks N/k splits that test every group exactly once (a
purged k-fold), used where one prediction per row is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    test_groups: tuple[int, ...]
    train: np.ndarray  # row positions
    test: np.ndarray


def cpcv_splits(dates: pd.Series, ends: pd.Series, calendar: pd.DatetimeIndex, n_groups: int = 6,
                k_test: int = 2, embargo: int = 0) -> list[Split]:
    d = pd.to_datetime(dates).to_numpy()
    e = pd.to_datetime(ends).to_numpy()
    udates = np.sort(np.unique(d))
    bounds = np.array_split(udates, n_groups)
    spans = [(b[0], b[-1]) for b in bounds]
    group_of = np.searchsorted(np.array([b[-1] for b in bounds]), d)  # group index per row
    cal = np.asarray(calendar.values)
    out = []
    for test in combinations(range(n_groups), k_test):
        test_mask = np.isin(group_of, test)
        keep = ~test_mask
        for gi in test:
            s, t = spans[gi]
            # purge: label window [d, e] intersects [s, t]
            keep &= ~((d <= t) & (e >= s))
            if embargo:
                j = min(len(cal) - 1, int(np.searchsorted(cal, t)) + embargo)
                keep &= ~((d > t) & (d <= cal[j]))
        out.append(Split(test, np.flatnonzero(keep), np.flatnonzero(test_mask)))
    return out


def covering_splits(splits: list[Split], n_groups: int = 6, k_test: int = 2) -> list[Split]:
    want = [tuple(range(i, i + k_test)) for i in range(0, n_groups, k_test)]
    return [s for s in splits if s.test_groups in want]
