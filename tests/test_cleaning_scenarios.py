"""Clean-vs-no-clean scenario artifact and the engineer-facing comparison page.

The workbench answers three engineering questions (do nothing / follow the plan / who is
affected downstream), so these tests check that the artifact keeps the physics and the gating
honest, and that the page cannot render numbers without a verified snapshot.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import pipeline.export_cleaning_scenarios as SCEN

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "dashboard" / "scenario.html"


# ── unit level: the physics helpers ───────────────────────────────────────────

def test_duty_recovery_uses_mass_flow_cp_and_the_delta_t_gap():
    """ΔQ = ṁ·Cp·(ΔT_clean − ΔT_obs) must scale with flow and with the gap, and be None
    when an input is missing rather than defaulting to zero."""
    gap_small, q_obs, cp = SCEN.duty_recovery_kw(500.0, 100.0, 120.0, dt_clean_c=25.0, dt_obs_c=20.0)
    gap_large, _, _ = SCEN.duty_recovery_kw(500.0, 100.0, 120.0, dt_clean_c=30.0, dt_obs_c=20.0)
    gap_flow, _, _ = SCEN.duty_recovery_kw(1000.0, 100.0, 120.0, dt_clean_c=25.0, dt_obs_c=20.0)

    assert gap_small > 0 and cp and cp > 1.0
    assert gap_large == pytest.approx(2 * gap_small, rel=0.02)     # twice the ΔT gap
    assert gap_flow == pytest.approx(2 * gap_small, rel=0.02)      # twice the mass flow
    assert q_obs > gap_small                                       # observed duty is the larger figure
    assert SCEN.duty_recovery_kw(None, 100.0, 120.0, 25.0, 20.0)[0] is None
    assert SCEN.duty_recovery_kw(500.0, 100.0, 120.0, None, 20.0)[0] is None


def test_projection_is_linear_and_floored():
    days = [0, 10, 20]
    assert SCEN._projection(1.0, -0.01, days) == [1.0, 0.9, 0.8]
    assert SCEN._projection(0.05, -0.01, days, floor=0.0) == [0.05, 0.0, 0.0]


def test_horizon_filter_keeps_only_events_inside_the_published_window():
    from datetime import date

    start = date(2026, 7, 1)
    assert SCEN._within_horizon("2026-08-01", start, 365) is True
    assert SCEN._within_horizon("2028-01-01", start, 365) is False
    assert SCEN._within_horizon(None, start, 365) is False


def test_standby_terminal_is_excluded_from_the_recommendation_ranking():
    rows = [
        {"HX": "E112C", "terminal_role": "STANDBY_ALTERNATE", "effort_tier": "SWAP_CAPABLE",
         "recovery": {"cit_gain_network_C": 9.4, "cit_gain_economics_C": None, "cit_gain_p10_C": None,
                      "cit_gain_p90_C": None, "duty_recovery_kW": None, "saving_thb_yr": None,
                      "saving_thb_yr_p10": None, "saving_thb_yr_p90": None,
                      "cleaning_cost_thb": None, "payback_days": None},
         "now": {"Q_gap_kW": None}, "gates": {"evidence_status": "CANDIDATE_INVESTIGATE"},
         "fouling": {"next_plan_date": None}, "reasons": [], "branch": "terminal"},
        {"HX": "E104", "terminal_role": None, "effort_tier": "ONLINE_FULL",
         "recovery": {"cit_gain_network_C": 2.9, "cit_gain_economics_C": 2.4, "cit_gain_p10_C": 1.5,
                      "cit_gain_p90_C": 3.3, "duty_recovery_kW": 2700.0, "saving_thb_yr": 9.9e6,
                      "saving_thb_yr_p10": 4.4e6, "saving_thb_yr_p90": 16.9e6,
                      "cleaning_cost_thb": 300000, "payback_days": 12.0},
         "now": {"Q_gap_kW": 2700.0}, "gates": {"evidence_status": "CANDIDATE_INVESTIGATE"},
         "fouling": {"next_plan_date": "2026-08-30"}, "reasons": ["duty ที่หายไป"], "branch": "branch_15"},
    ]
    top = SCEN.build_top5(rows, {"overall_acceptance_passed": False})

    assert [row["HX"] for row in top] == ["E104"]
    assert top[0]["decision_pole"] == "INVESTIGATE — DO NOT SCHEDULE"


def test_evidence_weighting_ranks_a_noisy_signal_below_a_confirmed_one():
    def row(hx, cit, evidence):
        return {"HX": hx, "terminal_role": None, "effort_tier": "ONLINE_FULL",
                "recovery": {"cit_gain_network_C": cit, "cit_gain_economics_C": cit,
                             "cit_gain_p10_C": None, "cit_gain_p90_C": None,
                             "duty_recovery_kW": None, "saving_thb_yr": None,
                             "saving_thb_yr_p10": None, "saving_thb_yr_p90": None,
                             "cleaning_cost_thb": None, "payback_days": None},
                "now": {"Q_gap_kW": None}, "gates": {"evidence_status": evidence},
                "fouling": {"next_plan_date": None}, "reasons": [], "branch": "b"}

    top = SCEN.build_top5([row("A", 3.0, "WITHIN_NOISE"), row("B", 2.0, "CANDIDATE_INVESTIGATE")],
                          {"overall_acceptance_passed": False})
    assert [item["HX"] for item in top] == ["B", "A"]


def test_equations_and_references_are_published_with_the_artifact():
    ids = {equation["id"] for equation in SCEN.EQUATIONS}
    assert {"Q", "LMTD", "UA", "Rf", "cfactor", "propagation", "mixing", "dQ", "furnace"} <= ids
    for reference in SCEN.REFERENCES:
        assert reference["title"] and reference["use"] and reference["file"]
    # The publisher PDFs are not redistributed in the repo. Where the local reference library
    # IS present, every citation must resolve to a real file so no reference is invented.
    library = ROOT / "reports" / "รูปโปรเจค" / "งานวิจัย"
    if not library.is_dir():
        pytest.skip("local reference library not present in this working copy")
    missing = [r["file"] for r in SCEN.REFERENCES if not (ROOT / r["file"]).exists()]
    assert missing == [], f"referenced files not found: {missing}"


# ── artifact level (skips when nothing is published yet) ──────────────────────

def _published_scenarios():
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    path = REPO_ROOT / "dashboard" / status["snapshot"] / "cleaning_scenarios.json"
    if not path.is_file():
        pytest.skip("cleaning_scenarios.json not in the published snapshot yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_published_scenarios_compare_both_cases_from_the_same_starting_cit():
    scen = _published_scenarios()
    ns = scen["network_scenarios"]
    cit_now = scen["plant"]["cit_now_C"]

    assert ns["no_clean_cit_C"][0] == pytest.approx(cit_now, abs=0.05)
    assert ns["with_plan_cit_C"][0] == pytest.approx(cit_now, abs=0.05)
    # doing nothing must end the horizon below the plan
    assert ns["no_clean_cit_C"][-1] < ns["with_plan_cit_C"][-1]
    offsets = ns["day_offsets"]
    assert offsets[0] == 0 and offsets[-1] <= scen["horizon_days"]
    assert {b - a for a, b in zip(offsets, offsets[1:])} == {7}, "weekly grid expected"
    assert len(ns["no_clean_cit_C"]) == len(offsets)
    assert ns["no_clean_loss_1yr_C"] > 0


def test_published_scenarios_carry_per_hx_physics_and_gating():
    scen = _published_scenarios()
    assert scen["method_status"] == "CANDIDATE"
    assert scen["per_hx"], "no per-HX rows"
    for row in scen["per_hx"]:
        now, scenarios = row["now"], row["scenarios"]
        assert set(scenarios) >= {"days", "no_clean_u_relative", "with_clean_u_relative",
                                  "no_clean_cit_deficit_C", "with_clean_cit_deficit_C"}
        assert len(scenarios["days"]) == len(scenarios["no_clean_cit_deficit_C"])
        if now.get("dT_gap_C") is not None and now.get("dT_clean_model_C") is not None:
            assert now["dT_gap_C"] == pytest.approx(
                now["dT_clean_model_C"] - now["dT_observed_C"], abs=0.01)
        assert "evidence_status" in row["gates"]
    # gates travel with the numbers, and nothing claims plant approval
    assert scen["gates"]["scheduler_replacement_allowed"] in (False, None)


def test_published_clean_events_carry_the_expected_gain_and_its_source():
    """Each scheduled clean in the horizon shows what that exchanger is expected to give back,
    and where the number came from — never an unattributed figure."""
    scen = _published_scenarios()
    events = scen["network_scenarios"]["clean_events"]
    if not events:
        pytest.skip("scheduler published no cleans inside the horizon")
    gains = {row["HX"]: (row["recovery"]["cit_gain_network_C"],
                         row["recovery"]["cit_gain_economics_C"]) for row in scen["per_hx"]}
    for event in events:
        assert event["date"] and event["HX"]
        network_gain, econ_gain = gains.get(event["HX"], (None, None))
        assert event["cit_gain_C"] == (network_gain if network_gain is not None else econ_gain)
        if event["cit_gain_C"] is None:
            assert event["cit_gain_basis"] is None
        else:
            assert event["cit_gain_basis"].startswith(("network_counterfactual", "economics:"))
    assert any(event["cit_gain_C"] is not None for event in events)


def test_published_scenarios_expose_the_joint_vs_additive_gap():
    scen = _published_scenarios()
    joint = scen["network"]["joint_cumulative"]
    if not joint:
        pytest.skip("network artifact published without a joint curve")
    for row in joint:
        assert row["joint_cit_recovery_c"] is not None
        assert row["additive_sum_c"] is not None
    assert scen["economics_totals"]["defensible_cit_gain_C"] <= \
        scen["economics_totals"]["additive_cit_gain_C"] + 1e-9


# ── page level ───────────────────────────────────────────────────────────────

def test_page_is_fail_closed_and_reads_only_published_artifacts():
    page = PAGE.read_text(encoding="utf-8")
    assert "/api/snapshot-status" in page
    gate = page.index("if (!status.ready) return failClosed(status);")
    load = page.index("getJSON('cleaning_scenarios.json')")
    assert gate < load, "the page must verify the snapshot before requesting artifacts"
    assert "INVESTIGATE — DO NOT SCHEDULE" in page
    # no client-side recomputation of engineering values
    for forbidden in ("Math.exp(", "1.4826", "std_energy"):
        assert forbidden not in page


def test_page_covers_the_requested_engineer_surfaces():
    page = PAGE.read_text(encoding="utf-8")
    for anchor in ("id=\"top5\"", "id=\"compare\"", "id=\"perhx\"", "id=\"network\"",
                   "id=\"gates\"", "id=\"update\"", "id=\"basis\""):
        assert anchor in page, anchor
    for label in ("5 อันดับแรกที่ควรจัดการ", "เปรียบเทียบ CIT: ล้าง vs ไม่ล้าง",
                  "ผลของการล้างต่อ Q และ U", "ผลกระทบเชิงเครือข่าย",
                  "อัปเดตข้อมูล", "สมการและงานวิจัยอ้างอิง"):
        assert label in page, label
    # data-update path uses the transient/validated endpoints, never a direct artifact write
    assert "'/api/run'" in page and "'/api/run-full'" in page


def test_demo_build_ships_the_workbench_with_data_update_disabled():
    """The anonymized build has no backend, so the page must be flagged DEMO (verification
    service absent is not a reason to hide the demo) with the update actions switched off."""
    page = PAGE.read_text(encoding="utf-8")
    assert "window.__DEMO__" in page
    assert "if (DEMO) return { ready: true, demo: true" in page
    assert "if (DEMO) return;" in page                      # bindUpdate is a no-op in demo

    builder = (ROOT / "deploy" / "anonymize_data.py").read_text(encoding="utf-8")
    assert "'scenario.html'" in builder
    scenario_block = builder[builder.index("'scenario.html'"):]
    assert "window.__DEMO__=true" in scenario_block


def test_main_dashboard_links_to_the_workbench():
    index = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "./scenario.html" in index


def test_exporter_runs_last_so_it_consumes_this_run_s_artifacts():
    from pipeline.run_all import POST

    labels = [label for label, _ in POST]
    assert labels[-1] == 'cleaning scenarios (clean vs no-clean)'
    for upstream in ('economics (CIT->฿)', 'hybrid 16-position network model',
                     'CIT sawtooth simulation (default, unconstrained)'):
        assert labels.index(upstream) < labels.index('cleaning scenarios (clean vs no-clean)')


# ── duty gap: claimed only where a clean-ΔT model supports it ─────────────────

def test_duty_bound_takes_the_smaller_of_performance_ratio_and_hot_inlet_approach():
    """U_relative alone implied a 19 MW recovery on a 3.4 MW exchanger; the cold stream cannot
    leave hotter than the hot inlet, and that limit must win."""
    ratio_only, binding = SCEN.duty_gap_upper_bound(
        q_now=3436.0, u_relative=0.15, flow_m3_h=156.0, cold_out_c=135.0, hot_in_c=201.0)
    assert binding == "APPROACH_TO_HOT_INLET"
    assert ratio_only < 3436.0 * (1 / 0.15 - 1)          # the naive ratio bound is discarded

    # a mildly fouled exchanger with plenty of hot-side approach is limited by the ratio instead
    value, binding = SCEN.duty_gap_upper_bound(
        q_now=1581.0, u_relative=0.63, flow_m3_h=127.0, cold_out_c=180.0, hot_in_c=322.0)
    assert binding == "PERFORMANCE_RATIO"
    assert value == pytest.approx(1581.0 * (1 / 0.63 - 1), rel=0.01)


def test_duty_bound_is_none_when_inputs_cannot_support_it():
    assert SCEN.duty_gap_upper_bound(None, 0.5, 100.0, 150.0, 200.0) == (None, None)
    assert SCEN.duty_gap_upper_bound(1000.0, 1.0, 100.0, 150.0, 200.0)[0] is None   # not fouled
    # hot inlet below the cold outlet cannot bound anything, and no ratio is available
    assert SCEN.duty_gap_upper_bound(1000.0, None, 100.0, 220.0, 200.0) == (None, None)


def test_published_duty_gap_is_separated_from_its_upper_bound():
    scen = _published_scenarios()
    if "Q_gap_basis" not in scen["per_hx"][0]["now"]:
        pytest.skip("published generation predates the duty-gap basis")
    modelled = bounded = 0
    for row in scen["per_hx"]:
        now = row["now"]
        basis = now["Q_gap_basis"]
        if basis == "MODEL_CLEAN_DT":
            modelled += 1
            assert now["Q_gap_kW"] is not None
            assert now["Q_gap_upper_bound_kW"] is None, "a modelled gap must not also carry a bound"
        elif str(basis).startswith("BOUND_ONLY_"):
            bounded += 1
            # a bound is never presented as the gap itself
            assert now["Q_gap_kW"] is None
            assert now["Q_gap_upper_bound_kW"] > 0
            assert now["Q_gap_bound_binding"] in ("APPROACH_TO_HOT_INLET", "PERFORMANCE_RATIO")
        else:
            assert str(basis).startswith("UNAVAILABLE_")
            assert now["Q_gap_kW"] is None and now["Q_gap_upper_bound_kW"] is None
    assert modelled >= 8, "the clean-ΔT reference should cover most exchangers"
    # the ranking may only consume modelled gaps
    for entry in scen["top5"]:
        if entry["duty_recovery_kW"] is None:
            assert str(entry["duty_recovery_basis"]).startswith(("BOUND_ONLY_", "UNAVAILABLE_"))


def test_clean_dt_reference_covers_exchangers_outside_the_branch_walk():
    """E102 and the standby terminal have accepted models but no propagation step, so their
    clean ΔT must come from the published per-HX reference."""
    scen = _published_scenarios()
    if "clean_dt_source" not in scen["per_hx"][0]["now"]:
        pytest.skip("published generation predates the per-HX clean-ΔT reference")
    off_branch = [row for row in scen["per_hx"] if not row["branch"]]
    assert off_branch, "expected CPHT-1 exchangers with no branch"
    resolved = [row for row in off_branch if row["now"]["dT_clean_model_C"] is not None]
    assert resolved, "no off-branch exchanger got a clean-ΔT reference"
    for row in resolved:
        assert row["now"]["clean_dt_source"] in ("MODEL_AT_MEASURED_INLET", "BRANCH_PROPAGATION")
        assert row["now"]["Q_gap_kW"] is not None
