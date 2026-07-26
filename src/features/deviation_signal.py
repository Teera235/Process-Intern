"""Canonical Q-duty deviation signal: one sign convention, referenced per run.

CONVENTION (single source of truth for every producer and consumer)
------------------------------------------------------------------
``deviation`` is a **duty shortfall in kW**::

    deviation_raw = predicted_clean_Q - observed_Q      [kW]

so a *larger positive* value means *worse* performance, ``threshold`` is a
positive shortfall level, and a *positive* ``rate_kW_per_day`` means degrading.

WHY REFERENCING IS REQUIRED
---------------------------
``predicted_clean_Q`` comes from one pooled clean-baseline regression, so its
residual carries an asset-specific offset: measured duty can sit systematically
above or below the pooled clean model. Published example (generation
cpht-20260726_004118) — E101CD held ``current_deviation = -1067.92 kW`` while its
``threshold`` was ``+867.92 kW``, a comparison with no physical meaning: the
threshold came from a *group median* precisely because that HX's own historical
triggers were negative and were discarded by the ``deviation > 0`` filter.

Referencing each run to its own clean start removes that offset::

    offset(run)     = median(deviation_raw over the first `window_days` of the run)
    deviation       = deviation_raw - offset(run)

After this, ``deviation`` is *growth in duty shortfall since the last confirmed
clean*, which is what a cleaning trigger actually means, it starts at ~0 for every
run, and thresholds become comparable across assets and runs. Slopes (fouling
rates) are unchanged by construction — subtracting a constant per run cannot
change ``d(deviation)/d(days)``.

A run whose early window has too few points cannot be referenced honestly; it is
marked ``INSUFFICIENT_BASELINE`` and consumers must not publish a threshold
projection for it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CONVENTION = "predicted_clean_Q_minus_observed_Q_kW_referenced_to_run_start"
CONVENTION_NOTE = (
    "deviation = predicted_clean_Q - observed_Q (kW), referenced to the median of the "
    "first BASELINE_WINDOW_DAYS of each run; positive = duty shortfall growing since the "
    "last confirmed clean; threshold is a positive shortfall; positive rate = degrading."
)
BASELINE_WINDOW_DAYS = 14
MIN_BASELINE_POINTS = 5
STATUS_OK = "REFERENCED"
STATUS_INSUFFICIENT = "INSUFFICIENT_BASELINE"


@dataclass(frozen=True)
class RunReference:
    """Per-run baseline offset and whether it is usable."""

    hx: str
    run_id: float
    offset_kw: float | None
    n_baseline_points: int
    window_days: int
    status: str

    @property
    def usable(self) -> bool:
        return self.status == STATUS_OK


def run_reference(days_on_duty, deviation_raw, *, hx="", run_id=np.nan,
                  window_days=BASELINE_WINDOW_DAYS,
                  min_points=MIN_BASELINE_POINTS) -> RunReference:
    """Baseline offset for one run: median raw deviation over its first days."""
    days = pd.to_numeric(pd.Series(days_on_duty), errors="coerce").to_numpy(float)
    values = pd.to_numeric(pd.Series(deviation_raw), errors="coerce").to_numpy(float)
    if days.size != values.size:
        raise ValueError("days_on_duty and deviation_raw must have the same length")
    finite = np.isfinite(days) & np.isfinite(values)
    if not finite.any():
        return RunReference(hx, run_id, None, 0, window_days, STATUS_INSUFFICIENT)
    days, values = days[finite], values[finite]
    start = float(np.min(days))
    window = days <= start + window_days
    n_points = int(window.sum())
    if n_points < min_points:
        return RunReference(hx, run_id, None, n_points, window_days, STATUS_INSUFFICIENT)
    return RunReference(hx, run_id, float(np.median(values[window])), n_points,
                        window_days, STATUS_OK)


def reference_within_run(frame: pd.DataFrame, *, hx_col="HX", run_col="run_id",
                         days_col="days_on_duty", value_col="deviation",
                         window_days=BASELINE_WINDOW_DAYS,
                         min_points=MIN_BASELINE_POINTS) -> pd.DataFrame:
    """Return *frame* with the deviation signal referenced to each run's clean start.

    Adds/overwrites:
      * ``deviation_raw``            — the original absolute model residual (kW)
      * ``deviation``                — referenced signal (kW, 0 at run start)
      * ``deviation_offset_kw``      — offset removed for that run
      * ``deviation_baseline_points``/``deviation_baseline_window_days``
      * ``deviation_reference_status`` — REFERENCED | INSUFFICIENT_BASELINE
      * ``deviation_convention``     — the documented convention string
    """
    for column in (hx_col, run_col, days_col, value_col):
        if column not in frame.columns:
            raise ValueError(f"deviation frame missing column: {column}")

    out = frame.copy()
    if "deviation_raw" not in out.columns:
        out["deviation_raw"] = pd.to_numeric(out[value_col], errors="coerce")
    offsets, points, statuses = [], [], []
    for (_, _), group in out.groupby([hx_col, run_col], dropna=False, sort=False):
        reference = run_reference(group[days_col], group["deviation_raw"],
                                  window_days=window_days, min_points=min_points)
        offsets.append(pd.Series(reference.offset_kw if reference.usable else np.nan,
                                 index=group.index, dtype=float))
        points.append(pd.Series(reference.n_baseline_points, index=group.index, dtype=int))
        statuses.append(pd.Series(reference.status, index=group.index, dtype=object))

    if offsets:
        out["deviation_offset_kw"] = pd.concat(offsets).reindex(out.index)
        out["deviation_baseline_points"] = pd.concat(points).reindex(out.index)
        out["deviation_reference_status"] = pd.concat(statuses).reindex(out.index)
    else:
        out["deviation_offset_kw"] = np.nan
        out["deviation_baseline_points"] = 0
        out["deviation_reference_status"] = STATUS_INSUFFICIENT

    # An unreferenced run keeps its raw value but is flagged: consumers gate on the status
    # rather than silently comparing an offset-carrying residual against a threshold.
    out[value_col] = out["deviation_raw"] - out["deviation_offset_kw"].fillna(0.0)
    out["deviation_baseline_window_days"] = window_days
    out["deviation_convention"] = CONVENTION
    return out


def offset_summary(frame: pd.DataFrame, *, hx_col="HX", run_col="run_id") -> pd.DataFrame:
    """One row per (HX, run) with the offset removed and its status — audit surface."""
    columns = ["deviation_offset_kw", "deviation_baseline_points", "deviation_reference_status"]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"frame is not referenced yet, missing: {missing}")
    summary = (frame.groupby([hx_col, run_col], dropna=False)[columns]
               .first().reset_index())
    return summary.sort_values([hx_col, run_col]).reset_index(drop=True)


def validate_threshold_comparison(current_deviation, threshold, *,
                                  negative_tolerance_kw=0.0) -> str:
    """Classify a (current deviation, threshold) pair under the canonical convention.

    Returns:
      * ``OK`` — positive shortfall below the threshold: distance is meaningful;
      * ``PAST_THRESHOLD`` — shortfall already at/above the threshold;
      * ``BELOW_CLEAN_REFERENCE`` — the asset currently performs BETTER than at its clean
        reference (negative growth). There is no distance-to-threshold to project; this is a
        legitimate physical state, not a defect, and must not be turned into a date;
      * ``SIGN_INCOHERENT`` — the threshold itself is non-positive, so the comparison has no
        meaning under this convention;
      * ``NO_DATA``.
    """
    if current_deviation is None or threshold is None:
        return "NO_DATA"
    try:
        current = float(current_deviation)
        limit = float(threshold)
    except (TypeError, ValueError):
        return "NO_DATA"
    if not (np.isfinite(current) and np.isfinite(limit)):
        return "NO_DATA"
    if limit <= 0:
        return "SIGN_INCOHERENT"
    if current < -abs(negative_tolerance_kw):
        return "BELOW_CLEAN_REFERENCE"
    return "PAST_THRESHOLD" if current >= limit else "OK"


#: statuses for which no crossing forecast may be published
NOT_PROJECTABLE_STATUSES = ("BELOW_CLEAN_REFERENCE", "SIGN_INCOHERENT", "NO_DATA")
