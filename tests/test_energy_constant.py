"""The plant energy constant (0.74 MMBTU/D/KBD/°C) is the multiplier under every published baht.

It used to be carried as an unvalidated assumption with a 5-event sanity check. These tests pin
the three independent ways it is now tested (energy balance, level regression, first-difference
regression), and pin the property that matters most: the check REPORTS on the constant, it never
silently replaces the plant formula.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pipeline.export_energy_constant_check as CHECK

ROOT = Path(__file__).resolve().parent.parent


def test_first_principles_constant_follows_the_furnace_energy_balance():
    result = CHECK.first_principles_constant(charge_m3_h=525.0, cit_c=245.0, cot_c=342.0, sg=0.86)

    # fired = absorbed / efficiency
    assert result["value_mmbtu_d_kbd_c"] == pytest.approx(
        result["absorbed_only_mmbtu_d_kbd_c"] / CHECK.FURNACE_EFF, rel=0.01)
    # sanity: crude properties in a physical range, and a value of the right order
    assert 2.0 < result["cp_kj_kg_k"] < 3.5
    # a barrel is a standard-condition volume, so the mass basis uses standard density (~860),
    # not the hot density at coil temperature (~650) which would understate the constant
    assert 800 < result["rho_kg_m3"] < 950
    assert result["rho_at_coil_temperature_kg_m3"] < result["rho_kg_m3"]
    assert 0.2 < result["value_mmbtu_d_kbd_c"] < 0.6
    # the efficiency that would justify the plant constant is reported, not hidden
    assert result["implied_efficiency_if_plant_constant_true"] == pytest.approx(
        result["absorbed_only_mmbtu_d_kbd_c"] / CHECK.PLANT_STD_ENERGY, rel=0.01)


def test_first_principles_scales_with_assumed_efficiency():
    high = CHECK.first_principles_constant(525.0, 245.0, 342.0, 0.86, furnace_eff=0.9)
    low = CHECK.first_principles_constant(525.0, 245.0, 342.0, 0.86, furnace_eff=0.45)
    assert low["value_mmbtu_d_kbd_c"] > high["value_mmbtu_d_kbd_c"]


def _synthetic_process(true_constant, days=400, noise=0.5, seed=7):
    """Fuel data generated with a KNOWN CIT response, so the estimator can be checked."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    cit = 245 + rng.normal(0, 4, days)
    cot = 342 + rng.normal(0, 2, days)
    charge = 525 + rng.normal(0, 15, days)
    feed_kbd = charge * 24 / CHECK.M3_PER_BBL / 1000
    # fuel per KBD falls by true_constant for every degree of CIT
    fg_per_kbd = 300 - true_constant * cit + 0.8 * cot + rng.normal(0, noise, days)
    fg_mmbtu_d = fg_per_kbd * feed_kbd
    tph = fg_mmbtu_d * CHECK.MMBTU_TO_KJ / CHECK.LHV_FG_KJ_KG / 24 / 1000
    return pd.DataFrame({CHECK.FG_FLOW_TAG: tph, CHECK.CIT_TAG: cit, CHECK.COT_TAG: cot,
                         CHECK.CHARGE_TAG: charge, "SG_15_6C": 0.86}, index=index)


def test_regression_recovers_a_known_response_and_calls_it_consistent():
    """With data built to have exactly the plant constant, the verdict must not cry wolf."""
    payload = CHECK.build(_synthetic_process(CHECK.PLANT_STD_ENERGY))

    level = payload["level_regression"]
    assert level["usable"] is True
    assert level["implied_std_energy"] == pytest.approx(CHECK.PLANT_STD_ENERGY, abs=0.05)
    interval = level["implied_std_energy_ci"]
    assert interval["p05"] <= CHECK.PLANT_STD_ENERGY <= interval["p95"]
    assert payload["verdict"]["status"] in ("CONSISTENT", "INCONCLUSIVE")


def test_regression_detects_a_response_half_the_plant_constant():
    payload = CHECK.build(_synthetic_process(CHECK.PLANT_STD_ENERGY / 2))

    level = payload["level_regression"]
    assert level["implied_std_energy"] == pytest.approx(CHECK.PLANT_STD_ENERGY / 2, abs=0.05)
    assert payload["verdict"]["status"] == "DISAGREES"
    statuses = [f.get("status") for f in payload["verdict"]["findings"] if f.get("status")]
    assert any("OVERSTATES" in status for status in statuses)
    # the money consequence is expressed as a scaler, not as a changed formula
    scalers = payload["money_sensitivity"]["saving_scalers_vs_published"]
    assert scalers["level_regression"] == pytest.approx(0.5, abs=0.1)


def test_bootstrap_interval_uses_monthly_blocks_not_daily_rows():
    """Daily process data is autocorrelated; resampling rows would give an absurdly tight CI."""
    frame = _synthetic_process(CHECK.PLANT_STD_ENERGY, days=400)
    payload = CHECK.build(frame)
    bootstrap = payload["level_regression"]["bootstrap"]
    assert bootstrap["usable"] is True
    assert bootstrap["n_blocks"] >= 12                     # 400 days spans 13-14 months
    assert bootstrap["p95"] > bootstrap["p05"]


def test_check_refuses_when_a_required_tag_is_absent():
    frame = _synthetic_process(0.74).drop(columns=[CHECK.COT_TAG])
    payload = CHECK.build(frame)
    assert payload["available"] is False
    assert CHECK.COT_TAG in payload["missing_tags"]


def test_short_history_is_reported_as_inconclusive_not_as_agreement():
    payload = CHECK.build(_synthetic_process(0.74, days=40))
    assert payload["level_regression"]["usable"] is False
    assert payload["verdict"]["status"] == "INCONCLUSIVE"


# ── published artifact ───────────────────────────────────────────────────────────

def _published(name):
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    path = REPO_ROOT / "dashboard" / status["snapshot"] / name
    if not path.is_file():
        pytest.skip(f"{name} not in the published snapshot yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_published_check_reports_all_three_tests_and_their_confounders():
    payload = _published("energy_constant_check.json")
    if not payload.get("available"):
        pytest.skip("energy constant check unavailable in this generation")

    tests = {finding["test"] for finding in payload["verdict"]["findings"]}
    assert {"FIRST_PRINCIPLES", "LEVEL_REGRESSION", "FIRST_DIFFERENCE_REGRESSION"} <= tests
    assert payload["verdict"]["confounders_not_removed"], "an estimate without its caveats is a claim"
    assert payload["method_status"] == "CANDIDATE"
    assert payload["assumptions"]["furnace_efficiency"] == CHECK.FURNACE_EFF


def test_published_economics_still_uses_the_plant_constant():
    """The check must not have quietly rewritten the money."""
    economics = _published("economics.json")
    assert "0.74" in economics["basis"], "the published basis must still name the plant constant"
    payload = _published("energy_constant_check.json")
    if payload.get("available"):
        assert payload["money_sensitivity"]["plant_constant"] == 0.74


def test_workbench_page_shows_the_constant_verdict_with_the_money_scaler():
    page = (ROOT / "dashboard" / "scenario.html").read_text(encoding="utf-8")
    assert "ค่าคงที่พลังงานของโรงงาน" in page
    assert "saving_scalers" in page and "energy_constant" in page
    assert "สูงเกินจริง" in page          # the direction of the bias is stated, not implied


def test_energy_check_runs_after_economics_in_the_pipeline():
    from pipeline.run_all import POST

    labels = [label for label, _ in POST]
    assert labels.index('economics (CIT->฿)') < \
        labels.index('energy constant check (STD_ENERGY vs fuel data)')
    assert labels.index('energy constant check (STD_ENERGY vs fuel data)') < \
        labels.index('cleaning scenarios (clean vs no-clean)')
