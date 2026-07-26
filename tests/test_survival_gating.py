"""Run-duration survival: hazard-direction gating, censoring-aware mean, pooling artefact."""
from __future__ import annotations

import numpy as np
import pytest

from src.models import survival as SV


def test_hazard_assessment_requires_statistical_support():
    assert SV.hazard_assessment(2.4, (1.6, 3.2), n_events=20)[0] == "INCREASING_CONFIRMED"
    assert SV.hazard_assessment(0.70, (0.38, 1.03), n_events=14)[0] == "INCONCLUSIVE_BELOW_1"
    assert SV.hazard_assessment(0.55, (0.30, 0.80), n_events=14)[0] == "DECREASING_NOT_PLAUSIBLE"
    assert SV.hazard_assessment(2.0, (1.5, 2.5), n_events=2)[0] == "INSUFFICIENT_EVENTS"
    assert SV.hazard_assessment(None)[0] == "NO_DATA"
    # the published pooled fit (shape 0.701, CI spanning 1) must NOT be usable for planning
    status, reason = SV.hazard_assessment(0.701, (0.377, 1.025), n_events=14)
    assert status != "INCREASING_CONFIRMED"
    assert "hazard direction unresolved" in reason


def test_restricted_mean_duration_is_not_below_the_naive_mean_when_censored():
    durations = np.array([100.0, 200.0, 300.0, 400.0], dtype=float)
    observed = np.array([False, False, True, False])   # mostly cut short by TAM

    rmst = SV.restricted_mean_duration(durations, observed)
    assert rmst is not None
    # a censored run's true failure time is >= its observed duration, so the censoring-aware
    # estimate can never be pulled below the naive mean by those censored observations
    assert rmst >= float(np.mean(durations)) - 1e-6


def test_scale_free_shape_exposes_the_pooling_artefact():
    """Two assets with identical shape but very different scales pool to shape < 1."""
    rng = np.random.default_rng(7)
    short = rng.weibull(2.5, 400) * 100.0
    long = rng.weibull(2.5, 400) * 1500.0
    durations = np.concatenate([short, long])
    observed = np.ones(durations.size, dtype=bool)
    labels = np.array(["A"] * short.size + ["B"] * long.size, dtype=object)

    _, pooled_shape, _, _ = SV.fit_weibull_censored(durations, observed)
    free_shape, free_ci, n = SV.scale_free_pooled_shape(durations, observed, labels)

    assert n == durations.size
    assert pooled_shape < 1.5          # heterogeneous pooling drags the shape down
    assert free_shape > pooled_shape   # removing per-asset scale recovers the true shape
    assert free_shape == pytest.approx(2.5, rel=0.25)
    assert free_ci[0] is not None and free_ci[0] > 1.0


def test_low_n_fallback_uses_the_censoring_aware_mean():
    durations = np.array([500.0, 600.0], dtype=float)
    observed = np.array([False, False])

    shape, scale, mtbc, n, confidence = SV.per_hx_survival(
        durations, observed, pooled_shape=1.4, pooled_scale=900.0, min_n=4)

    assert (n, confidence) == (2, "low")
    assert shape == 1.4
    naive_scale = float(np.mean(durations)) / SV.gammafn(1 + 1 / shape)
    assert scale >= naive_scale - 1e-6
    assert mtbc > 0
