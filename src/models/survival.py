"""
Censored survival analysis for HX run-duration reliability (ข้อ 12).

Replaces phm_analysis.py's original C3 fit (`scipy.stats.weibull_min.fit(durations, floc=0)`
on EVERY run's Duration_days, unconditionally) which treated a run ending in a plant-wide
TAM, an ambiguous mode_transition, or the current still-open run as an equivalent "failure"
event to a real threshold-driven clean. That silently biases the estimated MTBC toward
whatever mix of TAM/ambiguous/censored runs happens to be in the historical data (usually
downward, since TAM/censored runs are cut short for reasons unrelated to the HX's own
condition).

Durations + censoring flags come from pipeline/build_event_table.py's taxonomy (ข้อ 11):
threshold_driven_clean / preventive_clean are OBSERVED events (event_observed=True);
TAM / mode_transition / censored_in_progress are right-censored (event_observed=False).

Thin wrappers over `lifelines` so the rest of the codebase doesn't need to know the
library's API -- callers get back the same shape/scale/MTBC/curve fields C3 already produced,
so the dashboard's existing Weibull R(t) chart needs no changes; `fit_km` additionally
provides a model-free Kaplan-Meier curve as a sanity check on the parametric Weibull fit.
"""
from __future__ import annotations
import numpy as np
from scipy.special import gamma as gammafn
from lifelines import KaplanMeierFitter, WeibullFitter


def fit_km(durations, event_observed):
    """Kaplan-Meier non-parametric survival estimate. Returns (kmf, curve) where curve is
    a list of {t, survival, ci_lower, ci_upper} dicts suitable for direct JSON serialization
    / dashboard overlay on the parametric Weibull R(t) curve."""
    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=event_observed)
    sf = kmf.survival_function_.iloc[:, 0]
    ci = kmf.confidence_interval_
    curve = [dict(t=round(float(t), 1), survival=round(float(s), 4),
                  ci_lower=round(float(ci.iloc[i, 0]), 4), ci_upper=round(float(ci.iloc[i, 1]), 4))
             for i, (t, s) in enumerate(sf.items())]
    return kmf, curve


def _shape_confidence_interval(wf):
    """(lower, upper) 95% CI of the Weibull shape, or (None, None) if unavailable."""
    try:
        summary = wf.summary
        row = summary.loc["rho_"]
        lower = float(row.get("coef lower 95%"))
        upper = float(row.get("coef upper 95%"))
        if np.isfinite(lower) and np.isfinite(upper):
            return lower, upper
    except Exception:
        pass
    return None, None


def hazard_assessment(shape, shape_ci=(None, None), *, min_events=5, n_events=None):
    """Is an *increasing* hazard (wear-out, i.e. fouling-like) statistically supported?

    Fouling should produce shape > 1 (hazard of needing a clean grows with days on duty).
    A fitted shape below 1 says the opposite (infant mortality), which for run durations
    is almost always an artefact: pooling assets with very different scales biases the
    shape downward (unobserved heterogeneity / frailty), and heavy right-censoring makes
    the estimate fragile. Returns a status string plus the reason, so consumers can refuse
    to present age-based risk instead of quietly plotting a decreasing hazard.
    """
    lower, upper = shape_ci if shape_ci else (None, None)
    if shape is None or not np.isfinite(shape):
        return "NO_DATA", "no fitted shape"
    if n_events is not None and n_events < min_events:
        return "INSUFFICIENT_EVENTS", (
            f"only {n_events} observed (uncensored) run end(s); >= {min_events} required "
            "before an age-based hazard claim")
    if lower is not None and lower > 1.0:
        return "INCREASING_CONFIRMED", f"shape CI [{lower:.2f}, {upper:.2f}] lies above 1"
    if upper is not None and upper < 1.0:
        return "DECREASING_NOT_PLAUSIBLE", (
            f"shape CI [{lower:.2f}, {upper:.2f}] lies below 1 — a decreasing hazard is not "
            "physically plausible for fouling; treat as pooling heterogeneity/censoring "
            "artefact, not as evidence that older runs are safer")
    if shape < 1.0:
        return "INCONCLUSIVE_BELOW_1", (
            f"point shape {shape:.2f} < 1 with a CI spanning 1 — hazard direction unresolved")
    return "INCONCLUSIVE", (
        f"shape {shape:.2f} with a CI spanning 1 — increasing hazard not statistically "
        "established")


def restricted_mean_duration(durations, event_observed, horizon=None):
    """Censoring-aware mean run duration (Kaplan-Meier RMST).

    The plain arithmetic mean treats a right-censored run as if it had ended, which
    understates the true mean because a censored run's failure time is >= its observed
    duration. Used for the low-n per-HX scale fallback.
    """
    durations = np.asarray(durations, dtype=float)
    event_observed = np.asarray(event_observed, dtype=bool)
    if durations.size == 0:
        return None
    if horizon is None:
        horizon = float(np.max(durations))
    if horizon <= 0:
        return None
    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=event_observed)
    try:
        from lifelines.utils import restricted_mean_survival_time

        rmst = float(restricted_mean_survival_time(kmf, t=horizon))
    except Exception:
        return float(np.mean(durations))
    return rmst if np.isfinite(rmst) and rmst > 0 else float(np.mean(durations))


def scale_free_pooled_shape(durations, event_observed, hx_labels):
    """Pooled shape after removing per-asset scale differences.

    Each duration is divided by its own HX's median duration before the pooled fit, so a
    shape below 1 that is merely the signature of pooling short-cycling and long-cycling
    assets together shows up as a much larger scale-free shape. Returns
    ``(shape, (lower, upper), n)`` or ``(None, (None, None), 0)``.
    """
    durations = np.asarray(durations, dtype=float)
    event_observed = np.asarray(event_observed, dtype=bool)
    labels = np.asarray(hx_labels, dtype=object)
    if durations.size == 0 or labels.size != durations.size:
        return None, (None, None), 0
    scaled = np.full(durations.shape, np.nan, dtype=float)
    for label in np.unique(labels):
        mask = labels == label
        median = float(np.median(durations[mask]))
        if median > 0:
            scaled[mask] = durations[mask] / median
    usable = np.isfinite(scaled) & (scaled > 0)
    if usable.sum() < 3:
        return None, (None, None), int(usable.sum())
    try:
        wf = WeibullFitter()
        wf.fit(scaled[usable], event_observed=event_observed[usable])
        return float(wf.rho_), _shape_confidence_interval(wf), int(usable.sum())
    except Exception:
        return None, (None, None), int(usable.sum())


def fit_weibull_censored(durations, event_observed):
    """lifelines.WeibullFitter equivalent of the old `scipy.stats.weibull_min.fit(..., floc=0)`
    call, but respecting censoring. Same parameterization as scipy's floc=0 fit
    (S(t) = exp(-(t/scale)^shape)), so shape/scale/MTBC stay directly comparable to the old
    (uncensored) numbers -- the difference in the fitted values is attributable to censoring,
    not a parameterization change."""
    wf = WeibullFitter()
    wf.fit(durations, event_observed=event_observed)
    shape, scale = float(wf.rho_), float(wf.lambda_)
    mtbc = scale * gammafn(1 + 1 / shape)
    return wf, shape, scale, mtbc


def per_hx_survival(durations, event_observed, pooled_shape, pooled_scale, min_n=4):
    """Per-HX fit with the SAME low-n fallback structure the old (uncensored) C3 had:
    >=min_n runs get their own censored Weibull fit; fewer get the pooled shape with a
    per-HX scale derived from the mean duration (KNOWN SIMPLIFICATION, unchanged from the
    original code: this mean-duration fallback does not itself account for censoring --
    if an HX's few runs are ALL censored, the resulting scale still underestimates true
    MTBC, since a censored run's true failure time is >= its observed duration, not equal
    to it. Flagged here rather than silently inherited; fixing it properly needs a
    censored-mean estimator, e.g. Kaplan-Meier's restricted mean survival time, which is
    out of scope for this fallback branch); falls back further to fully pooled if there
    are zero usable runs at all. Returns (shape, scale, mtbc, n, confidence) -- confidence
    in {'ok','low','pooled'}, matching the old vocabulary."""
    n = len(durations)
    if n >= min_n:
        try:
            _, shape, scale, mtbc = fit_weibull_censored(durations, event_observed)
            return shape, scale, mtbc, n, 'ok'
        except Exception:
            pass   # fall through to pooled fallback (e.g. all-censored HX, fit can't converge)
    if n >= 1:
        shape = pooled_shape
        # Censoring-aware mean (Kaplan-Meier RMST) instead of the plain arithmetic mean the
        # original fallback used: a censored run's true failure time is >= its observed
        # duration, so averaging raw durations understated MTBC for HX whose few runs were
        # all cut short by a TAM. Falls back to the arithmetic mean only if RMST is
        # unavailable (see restricted_mean_duration).
        mean_dur = restricted_mean_duration(durations, event_observed)
        mean_dur = float(mean_dur) if mean_dur else 0.0
        scale = mean_dur / gammafn(1 + 1 / shape) if mean_dur > 0 else pooled_scale
        mtbc = scale * gammafn(1 + 1 / shape)
        return shape, scale, mtbc, n, 'low'
    mtbc = pooled_scale * gammafn(1 + 1 / pooled_shape)
    return pooled_shape, pooled_scale, mtbc, n, 'pooled'
