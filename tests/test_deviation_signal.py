"""Canonical deviation-signal convention: referencing, slope invariance, and gating."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.deviation_signal import (
    BASELINE_WINDOW_DAYS,
    CONVENTION,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    offset_summary,
    reference_within_run,
    run_reference,
    validate_threshold_comparison,
)

ROOT = Path(__file__).resolve().parent.parent


def _run(hx, run_id, offset, slope, n=40, start_day=0.0):
    days = np.arange(n, dtype=float) + start_day
    return pd.DataFrame({
        "HX": hx,
        "run_id": run_id,
        "days_on_duty": days,
        "deviation": offset + slope * (days - start_day),
    })


def test_offset_is_removed_per_run_and_slope_is_preserved():
    frame = pd.concat([
        _run("E101CD", 1, offset=-1000.0, slope=2.0),
        _run("E101CD", 2, offset=-1200.0, slope=3.0),
        _run("E113A", 1, offset=+50.0, slope=1.0),
    ], ignore_index=True)

    referenced = reference_within_run(frame)

    for (hx, run_id), group in referenced.groupby(["HX", "run_id"]):
        raw_slope = np.polyfit(group["days_on_duty"], group["deviation_raw"], 1)[0]
        ref_slope = np.polyfit(group["days_on_duty"], group["deviation"], 1)[0]
        assert ref_slope == pytest.approx(raw_slope, abs=1e-9), (hx, run_id)
        # each run now starts at ~0: growth since its own clean, not an absolute residual
        first = group.sort_values("days_on_duty")["deviation"].iloc[0]
        assert abs(first) <= abs(group["deviation"].iloc[-1])
        assert first < 15.0
    assert set(referenced["deviation_reference_status"]) == {STATUS_OK}
    assert set(referenced["deviation_convention"]) == {CONVENTION}


def test_referenced_signal_makes_a_negative_residual_comparable():
    """The published E101CD failure mode: -1068 kW residual vs a +868 kW threshold."""
    frame = _run("E101CD", 1, offset=-1100.0, slope=1.0, n=60)
    referenced = reference_within_run(frame)
    current = float(referenced.sort_values("days_on_duty")["deviation"].iloc[-1])

    assert float(referenced["deviation_raw"].iloc[-1]) < 0        # raw is meaningless vs a limit
    assert current > 0                                            # referenced growth is not
    assert validate_threshold_comparison(referenced["deviation_raw"].iloc[-1], 868.0) == "BELOW_CLEAN_REFERENCE"
    assert validate_threshold_comparison(current, 868.0) in ("OK", "PAST_THRESHOLD")


def test_short_run_cannot_be_referenced_and_is_flagged():
    frame = _run("E104", 7, offset=-500.0, slope=1.0, n=3)

    reference = run_reference(frame["days_on_duty"], frame["deviation"])
    assert reference.status == STATUS_INSUFFICIENT
    assert reference.offset_kw is None
    assert not reference.usable

    referenced = reference_within_run(frame)
    assert set(referenced["deviation_reference_status"]) == {STATUS_INSUFFICIENT}
    # the raw value is preserved (no silent zero-offset claim) and the status carries the gate
    assert referenced["deviation"].tolist() == referenced["deviation_raw"].tolist()

    summary = offset_summary(referenced)
    assert summary.loc[0, "deviation_reference_status"] == STATUS_INSUFFICIENT


def test_baseline_window_uses_the_run_start_not_the_calendar_start():
    late = _run("E111", 3, offset=100.0, slope=5.0, n=30, start_day=200.0)
    reference = run_reference(late["days_on_duty"], late["deviation"])
    assert reference.usable
    # median over the first BASELINE_WINDOW_DAYS of duty, i.e. days 200..214
    expected = float(np.median(100.0 + 5.0 * np.arange(BASELINE_WINDOW_DAYS + 1)))
    assert reference.offset_kw == pytest.approx(expected)


@pytest.mark.parametrize("current,threshold,expected", [
    (100.0, 868.0, "OK"),
    (900.0, 868.0, "PAST_THRESHOLD"),
    (-5.0, 868.0, "BELOW_CLEAN_REFERENCE"),
    (100.0, -868.0, "SIGN_INCOHERENT"),
    (None, 868.0, "NO_DATA"),
    (float("nan"), 868.0, "NO_DATA"),
])
def test_threshold_comparison_classification(current, threshold, expected):
    assert validate_threshold_comparison(current, threshold) == expected


def test_producer_notebook_references_the_signal_before_publishing():
    notebook = json.loads(
        (ROOT / "notebooks" / "production" / "04_fouling_cit_impact_forecast.ipynb")
        .read_text(encoding="utf-8")
    )
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"] if cell.get("cell_type") == "code"
    )
    assert "reference_within_run(deviation_df)" in code
    write_at = code.index("Q_Deviation_Signal.csv'\ndeviation_df.to_csv")
    assert code.index("reference_within_run(deviation_df)") < write_at
    # projections must be gated on both statuses
    assert "signal_threshold_status" in code
    assert "deviation_reference_status" in code
    assert "validate_threshold_comparison" in code


def test_rul_consumer_gates_on_the_signal_status():
    source = (ROOT / "pipeline" / "phm_analysis.py").read_text(encoding="utf-8")
    assert "validate_threshold_comparison" in source
    assert "SIGNAL_NOT_COMPARABLE" in source
    assert "_signal_convention" in source


def test_not_projectable_statuses_cover_every_non_forecastable_case():
    from src.features.deviation_signal import NOT_PROJECTABLE_STATUSES

    assert set(NOT_PROJECTABLE_STATUSES) == {"BELOW_CLEAN_REFERENCE", "SIGN_INCOHERENT", "NO_DATA"}
    # an asset performing better than its clean reference is a legitimate state, not a defect,
    # and must simply produce no date
    assert validate_threshold_comparison(-300.0, 900.0) in NOT_PROJECTABLE_STATUSES
    assert validate_threshold_comparison(300.0, 900.0) not in NOT_PROJECTABLE_STATUSES
