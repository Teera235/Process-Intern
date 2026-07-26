"""Soundness of the CPHT-2 network reconstruction and of the mix-balance attribution.

Two defects motivated these tests:

* a per-HX clean-ΔT model that predicted ~0 °C for an exchanger the plant measured rising by
  ~21 °C had its whole rise silently deleted from the branch, which after flow weighting became
  the multi-degree mix-reconciliation excursions the network gate failed on;
* the reconstruction that the gate reported as "unanchored" is still scaled by TODAY's observed
  ΔT at every step, so its 0.37 °C residual was being read as predictive skill.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.network import hybrid

ROOT = Path(__file__).resolve().parent.parent


# ── stubs: a controllable network, so each defect can be reproduced deliberately ──

@dataclass
class StubModel:
    hx: str
    clean_dt: float | None
    cold_in_tag: str | None = None
    cold_out_tag: str | None = None
    cold_flow_tag: str | None = None
    status: str = "ACCEPTED"

    @property
    def model(self):                      # simulate_cpht2 only checks truthiness/None
        return None if self.clean_dt is None else object()

    def predict_dt(self, row, cold_in_override=None):
        return self.clean_dt


def _network(clean_overrides=None, observed_dt=20.0, flow=100.0):
    """models/row/state for the real branch topology, with per-HX overrides."""
    clean_overrides = clean_overrides or {}
    models, row = {}, {"1TI225.pv": 80.0, "1TI115.pv": 200.0}
    hx_list = [hx for path in hybrid.CPHT2_BRANCHES.values() for hx in path] + list(hybrid.TERMINAL_ALTERNATES)
    for hx in hx_list:
        cold_in, cold_out, cold_flow = f"{hx}_in", f"{hx}_out", f"{hx}_flow"
        models[hx] = StubModel(hx, clean_overrides.get(hx, 10.0), cold_in, cold_out, cold_flow)
        row[cold_in] = 100.0
        row[cold_out] = 100.0 + observed_dt
        row[cold_flow] = flow
    state = pd.Series({hx: "NORMAL" for hx in hx_list} | {"E112C": "OFF"})
    return models, pd.Series(row), state


def test_degenerate_clean_dt_falls_back_to_the_measurement_and_is_reported():
    """A ~0 °C clean prediction against a measured 20 °C rise is a broken model, not a clean HX."""
    victim = hybrid.CPHT2_BRANCHES["branch_16"][2]
    models, row, state = _network({victim: 0.0})
    result = hybrid.simulate_cpht2(row, pd.Series(dtype=float), state, models, apply_mix_bias=False)

    step = next(s for s in result["branches"]["branch_16"]["steps"] if s["HX"] == victim)
    assert step["dt_source"] == "observed_fallback_degenerate_model"
    assert step["tout_c"] - step["tin_c"] == pytest.approx(20.0, abs=0.01)   # rise kept
    flagged = [item for item in result["degraded_steps"] if item["HX"] == victim]
    assert flagged and flagged[0]["reason"] == "CLEAN_DT_DEGENERATE"
    assert result["observable"] is True


def test_a_healthy_network_reports_no_degraded_steps():
    models, row, state = _network()
    result = hybrid.simulate_cpht2(row, pd.Series(dtype=float), state, models, apply_mix_bias=False)
    assert result["degraded_steps"] == []
    assert result["measurement_fed_step_share"] is not None


def test_missing_dt_marks_the_row_unobservable_instead_of_truncating_the_branch():
    victim = hybrid.CPHT2_BRANCHES["branch_17"][1]
    models, row, state = _network({victim: None})
    row[f"{victim}_out"] = np.nan          # no model AND no measurement
    result = hybrid.simulate_cpht2(row, pd.Series(dtype=float), state, models, apply_mix_bias=False)
    assert result["observable"] is False
    assert any(item["reason"] == "NO_DT_AVAILABLE" for item in result["degraded_steps"])


def test_counterfactual_refuses_to_claim_zero_recovery_for_a_degenerate_model():
    """0.0 would read as 'cleaning this exchanger gains nothing' — a claim the model cannot make."""
    victim = hybrid.CPHT2_BRANCHES["branch_16"][2]
    models, row, state = _network({victim: 0.0})
    singles, _ = hybrid.counterfactuals(row, pd.Series(dtype=float), state, models)

    entry = next(item for item in singles if item["HX"] == victim)
    assert entry["cit_recovery_c"] is None
    assert entry["model_status"] == "CLEAN_DT_DEGENERATE_NOT_USABLE"
    # a healthy exchanger in the same run still reports a number
    healthy = next(item for item in singles if item["HX"] == hybrid.CPHT2_BRANCHES["branch_15"][0])
    assert healthy["cit_recovery_c"] is not None


def test_measurement_fed_share_counts_steps_scaled_by_todays_observation():
    models, row, state = _network()
    result = hybrid.simulate_cpht2(row, pd.Series(dtype=float), state, models, apply_mix_bias=False)
    # every stub has a model, so every step is model_scaled_by_today_observation -> share 1.0
    assert result["measurement_fed_step_share"] == pytest.approx(1.0)


# ── past-only reconstruction ──────────────────────────────────────────────────────

def _history(hx_list, factor, observed, days=30, end="2026-07-01"):
    index = pd.date_range(end=end, periods=days, freq="D")
    return {hx: {"factor": pd.Series(factor, index=index),
                 "observed_dt": pd.Series(observed, index=index)} for hx in hx_list}


def test_past_only_reconstruction_ignores_todays_observation():
    """The result must move with the LAGGED factor, not with today's measured ΔT."""
    models, row, state = _network()
    hx_list = list(models)
    timestamp = pd.Timestamp("2026-07-02")

    low = hybrid.reconstruct_past_only(row, state, models,
                                       _history(hx_list, 0.5, 5.0), timestamp)
    high = hybrid.reconstruct_past_only(row, state, models,
                                        _history(hx_list, 1.0, 5.0), timestamp)
    assert low["status"] == "OK" and high["status"] == "OK"
    assert high["cit"] > low["cit"]
    # today's cold_out is irrelevant to the reconstruction
    row_changed = row.copy()
    for hx in hx_list:
        row_changed[f"{hx}_out"] = row[f"{hx}_in"] + 60.0
    same = hybrid.reconstruct_past_only(row_changed, state, models,
                                        _history(hx_list, 0.5, 5.0), timestamp)
    assert same["cit"] == pytest.approx(low["cit"])


def test_past_only_reconstruction_refuses_when_history_is_too_short():
    models, row, state = _network()
    hx_list = list(models)
    timestamp = pd.Timestamp("2026-07-02")
    short = _history(hx_list, 0.8, 5.0, days=2)
    result = hybrid.reconstruct_past_only(row, state, models, short, timestamp)
    assert result["cit"] is None and result["status"].startswith("NO_PAST_INFORMATION")


def test_past_only_reconstruction_uses_lagged_observation_when_no_model_exists():
    models, row, state = _network()
    orphan = hybrid.CPHT2_BRANCHES["branch_15"][1]
    models[orphan] = StubModel(orphan, None, f"{orphan}_in", f"{orphan}_out", f"{orphan}_flow")
    result = hybrid.reconstruct_past_only(row, state, models,
                                          _history(list(models), 0.8, 7.0), pd.Timestamp("2026-07-02"))
    assert result["status"] == "OK"
    assert result["step_sources"]["observed_lagged"] >= 1


# ── published artifacts ───────────────────────────────────────────────────────────

def _published(name):
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    path = REPO_ROOT / "dashboard" / status["snapshot"] / name
    if not path.is_file():
        pytest.skip(f"{name} not in the published snapshot yet")
    return json.loads(path.read_text(encoding="utf-8"))


def test_published_network_reports_the_past_only_error_and_the_resolution_floor():
    network = _published("hybrid_network_model.json")
    validation = network["network_validation"]
    if "past_only_reconstruction" not in validation:
        pytest.skip("published generation predates the past-only reconstruction")
    past_only = validation["past_only_reconstruction"]

    assert past_only["usable"] is True
    assert past_only["mae_c"] > validation["mae_c"], (
        "the past-only error must be worse than the measurement-fed residual; if not, the "
        "reconstruction is still being fed same-day data")
    assert network["cit_uncertainty_floor_c"] == past_only["mae_c"]
    assert "past-only" in validation["criteria"].lower()
    # the gate cannot pass while the honest reconstruction loses to persistence
    if past_only["beats_persistence"] is False:
        assert validation["passed"] is False
    assert validation["measurement_fed_step_share_median"] is not None
    assert isinstance(validation["degraded_rows"], int)


def test_published_mix_reconciliation_attributes_the_correction():
    mix = _published("mix_reconciliation.json")
    assert mix["method_status"] == "CANDIDATE"
    attribution = mix["attribution"]
    assert attribution["n"] > 0
    shares = attribution["share_of_abs_correction"]
    assert shares["instrument_pct"] is not None and shares["propagation_pct"] is not None
    assert mix["verdict"]["dominant_component"] in ("INSTRUMENT_OFFSET", "PROPAGATION_ERROR")
    assert mix["recommended_actions"], "a failing gate must come with what to do about it"
    # the physical checks that need no model at all
    junction = mix["junction_consistency"]
    assert junction["consistent_rows"] + junction["inconsistent_rows"] == mix["window_rows"]
    weighting = mix["weighting_sensitivity"]
    assert weighting["abs_median_c"] is not None


def test_published_scenarios_flag_gains_below_the_model_error():
    scenarios = _published("cleaning_scenarios.json")
    if "cit_uncertainty_floor_C" not in scenarios["gates"]:
        pytest.skip("published generation predates the resolution floor")
    floor = scenarios["gates"]["cit_uncertainty_floor_C"]
    if floor is None:
        pytest.skip("network artifact published without a resolution floor")
    for row in scenarios["per_hx"]:
        gain = (row["recovery"]["cit_gain_network_C"] or row["recovery"]["cit_gain_economics_C"])
        flag = row["recovery"]["within_model_error"]
        assert flag == (None if gain is None else bool(abs(gain) < floor))
    for entry in scenarios["top5"]:
        assert entry["cit_uncertainty_floor_C"] == floor


def test_workbench_page_shows_the_honest_error_and_the_mix_attribution():
    page = (ROOT / "dashboard" / "scenario.html").read_text(encoding="utf-8")
    assert "ความคลาดเคลื่อนจริงของโมเดลเครือข่าย" in page
    assert "past_only_reconstruction" in page
    assert "แยกสาเหตุของ mix reconciliation" in page
    assert "เล็กกว่าความคลาดเคลื่อนโมเดล" in page       # resolution flag on the top-5 card
    panel = (ROOT / "dashboard" / "js" / "network-evidence.js").read_text(encoding="utf-8")
    assert "Past-only reconstruction" in panel and "Degraded per-HX" in panel


def test_mix_diagnostic_runs_after_the_network_model_in_the_pipeline():
    from pipeline.run_all import POST

    labels = [label for label, _ in POST]
    assert labels.index('hybrid 16-position network model') < labels.index('mix reconciliation diagnostic')


# ── cleaning efficacy: only attributable events may accept the model ──────────────

def test_confounders_flag_a_turnaround_style_multi_hx_clean():
    from pipeline.export_hybrid_network_model import _event_confounders

    stable = {"throughput_shift_pct": 0.5, "sg_shift": 0.001}
    confounders = _event_confounders(
        "E104", "2024-06-14", 3.0, stable,
        same_day_hx=["E104", "E102", "E105AB", "E113A"],
        event_meta={"confidence": "Confirmed", "event_status": "CONFIRMED_TAM"})
    assert [item["code"] for item in confounders] == ["SIMULTANEOUS_MULTI_HX"]


def test_confounders_flag_operating_shifts_and_unusable_measurements():
    from pipeline.export_hybrid_network_model import _event_confounders

    codes = lambda **kw: [item["code"] for item in _event_confounders(**kw)]
    base = dict(hx="E104", event_date="2025-04-14", measured=2.0, same_day_hx=["E104"],
                event_meta={"confidence": "Probable", "event_status": "SWITCH_CANDIDATE"})

    assert codes(**base, context={"throughput_shift_pct": 12.0, "sg_shift": 0.0}) == ["THROUGHPUT_SHIFT"]
    assert codes(**base, context={"throughput_shift_pct": 0.0, "sg_shift": 0.02}) == ["CRUDE_SHIFT"]
    assert codes(**dict(base, measured=-1.5), context={"throughput_shift_pct": 0.0, "sg_shift": 0.0}) \
        == ["MEASURED_NON_POSITIVE"]
    assert codes(**dict(base, event_meta={"confidence": "Uncertain",
                                         "event_status": "UNEXPLAINED_RECOVERY"}),
                 context={"throughput_shift_pct": 0.0, "sg_shift": 0.0}) == ["LOW_EVENT_CONFIDENCE"]
    # a clean single-HX event with a stable context has nothing against it
    assert codes(**base, context={"throughput_shift_pct": 1.0, "sg_shift": 0.001}) == []


def test_published_efficacy_gate_is_decided_on_the_attributable_subset_only():
    network = _published("hybrid_network_model.json")
    metrics = network["cleaning_event_validation"]["metrics"]
    if "attributable" not in metrics:
        pytest.skip("published generation predates the attributable-event classification")

    attributable, confounded = metrics["attributable"], metrics["confounded"]
    assert metrics["n"] == attributable["n"]
    assert metrics["mae_c"] == attributable.get("mae_c")
    assert attributable["n"] + confounded["n"] == metrics["pooled_all_events"]["n"]
    # the pooled figure must never be what accepts the model
    if attributable["n"] < 5:
        assert metrics["passed"] is False
        assert metrics["reason"] == "INSUFFICIENT_ATTRIBUTABLE_EVENTS"
        assert metrics["data_requirement_to_pass"]["shortfall"] == 5 - attributable["n"]
    # every event carries its own verdict and reasons
    for event in network["cleaning_event_validation"]["events"]:
        assert event["attributable"] == (not event["confounders"])
        assert len(event["confounder_detail"]) == len(event["confounders"])
        assert set(event["context"]) >= {"throughput_shift_pct", "sg_shift"}


def test_workbench_page_separates_attributable_from_confounded_events():
    page = (ROOT / "dashboard" / "scenario.html").read_text(encoding="utf-8")
    assert "ประสิทธิผลการล้าง: ใช้เฉพาะเหตุการณ์ที่ระบุที่มาได้" in page
    assert "cleaning_efficacy" in page and "sole_blocker_counts" in page
    panel = (ROOT / "dashboard" / "js" / "network-evidence.js").read_text(encoding="utf-8")
    assert "Cleaning efficacy (attributable events)" in panel


# ── enumerated joint sets behind the what-if selector ─────────────────────────────

def test_joint_sets_enumerate_every_offerable_combination_and_never_pair_two_terminals():
    models, row, state = _network()
    singles, _ = hybrid.counterfactuals(row, pd.Series(dtype=float), state, models)
    sets = hybrid.joint_sets(row, pd.Series(dtype=float), state, models, singles, max_size=2)

    sizes = {entry["k"] for entry in sets}
    assert sizes <= {1, 2}
    for entry in sets:
        assert entry["hx_set"] == sorted(entry["hx_set"])          # canonical key order
        assert len([hx for hx in entry["hx_set"] if hx in hybrid.TERMINAL_ALTERNATES]) <= 1
    # every single-HX gain that exists must be offerable on its own
    singles_with_gain = {item["HX"] for item in singles if item["cit_recovery_c"] is not None}
    offered = {entry["hx_set"][0] for entry in sets if entry["k"] == 1}
    assert offered == singles_with_gain


def test_joint_set_is_simulated_not_summed():
    """A joint value must differ from the additive sum on a series network, and the interaction
    must reconcile the two exactly."""
    models, row, state = _network()
    singles, _ = hybrid.counterfactuals(row, pd.Series(dtype=float), state, models)
    sets = hybrid.joint_sets(row, pd.Series(dtype=float), state, models, singles, max_size=2)

    pairs = [entry for entry in sets if entry["k"] == 2]
    assert pairs, "no pairwise sets enumerated"
    for entry in pairs:
        assert entry["interaction_c"] == pytest.approx(
            entry["joint_cit_recovery_c"] - entry["additive_sum_c"], abs=1e-3) or \
            entry["non_physical_raw_gain"]        # clipped at zero when the raw gain was negative
    assert any(entry["interaction_c"] != 0 for entry in pairs), \
        "a series network must show interaction between cleans"


def test_non_physical_sets_are_flagged_rather_than_hidden():
    models, row, state = _network()
    singles, _ = hybrid.counterfactuals(row, pd.Series(dtype=float), state, models)
    sets = hybrid.joint_sets(row, pd.Series(dtype=float), state, models, singles, max_size=2)
    for entry in sets:
        assert entry["joint_cit_recovery_c"] >= 0                  # published value is clipped
        assert isinstance(entry["non_physical_raw_gain"], bool)    # and the fact is published


def test_published_joint_sets_are_keyed_for_lookup_and_bounded_in_size():
    scenarios = _published("cleaning_scenarios.json")
    network = scenarios["network"]
    if not network.get("joint_sets"):
        pytest.skip("published generation predates the enumerated joint sets")
    status = network["joint_sets_status"]
    assert status["n_sets"] == len(network["joint_sets"])
    for key, entry in network["joint_sets"].items():
        assert key == "+".join(entry["hx_set"]), "key must be the canonical set name"
        assert entry["k"] <= status["max_set_size"]
        assert entry["joint_cit_recovery_c"] is not None
    # cleaning two exchangers must not be published as the sum of cleaning each one
    pairs = [entry for entry in network["joint_sets"].values() if entry["k"] == 2
             and entry["additive_sum_c"] > 0]
    assert pairs and any(entry["joint_cit_recovery_c"] < entry["additive_sum_c"] for entry in pairs)


def test_what_if_selector_looks_values_up_and_never_sums_joint_cit():
    page = (ROOT / "dashboard" / "scenario.html").read_text(encoding="utf-8")
    assert "What-if: เลือกชุดที่หน้างานทำได้จริง" in page
    assert "sets[chosen.join('+')]" in page, "the selector must look up the published set"
    # when a set was not simulated, the page must label the additive figure as an upper bound
    assert "ยังไม่มีค่าที่จำลองไว้สำหรับชุดนี้" in page
    assert "ขอบบน" in page
    assert "bindWhatIf(scen)" in page
