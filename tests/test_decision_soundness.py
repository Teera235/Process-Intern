"""Soundness regressions for the decision layer.

Covers the three review findings that were about *meaning* rather than plumbing:

* the network reconstruction gate must not be able to pass on an anchored identity;
* a Q-drop inside the campaign's own scatter, or on too little history, must never be
  published as an action;
* interactive what-if runs must not leave publishable bytes behind, and any operator
  override that shaped a published run must appear in its manifest.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.network.hybrid import CPHT2_BRANCHES, TERMINAL_ALTERNATES, simulate_cpht2

ROOT = Path(__file__).resolve().parent.parent


class _StubModel:
    """Duck-typed EmpiricalHXModel: constant clean rise, tag-based observed rise."""

    def __init__(self, hx, clean_dt):
        self.hx = hx
        self.clean_dt = clean_dt
        self.cold_in_tag = f"{hx}_ci"
        self.cold_out_tag = f"{hx}_co"
        self.cold_flow_tag = f"{hx}_flow"
        self.status = "ACCEPTED"
        self.accepted = True

    def predict_dt(self, row, cold_in_override=None):
        return self.clean_dt


def _stub_network(observed_dt=4.0, clean_dt=5.0, measured_mixed=None, inlet=100.0):
    hx_ids = [hx for branch in CPHT2_BRANCHES.values() for hx in branch] + list(TERMINAL_ALTERNATES)
    models = {hx: _StubModel(hx, clean_dt) for hx in hx_ids}
    row = {"1TI225.pv": inlet}
    branch_outlets = []
    for branch in CPHT2_BRANCHES.values():
        temperature = inlet
        for hx in branch:
            row[f"{hx}_ci"] = temperature
            row[f"{hx}_co"] = temperature + observed_dt
            row[f"{hx}_flow"] = 100.0
            temperature += observed_dt
        branch_outlets.append(temperature)
    # equal branch flows -> the flow-weighted mix is the mean of the branch outlets
    unanchored_mixed = float(np.mean(branch_outlets))
    row["1TI115.pv"] = unanchored_mixed if measured_mixed is None else measured_mixed
    for hx in TERMINAL_ALTERNATES:
        row[f"{hx}_ci"] = row["1TI115.pv"]
        row[f"{hx}_co"] = row["1TI115.pv"] + observed_dt
        row[f"{hx}_flow"] = 100.0
    series = pd.Series(row, dtype=float)
    state = pd.Series({"E113A": "NORMAL", "E112C": "OFF"})
    return series, series, state, models, unanchored_mixed


def test_anchored_simulation_is_an_identity_and_unanchored_is_not():
    """The mix anchor forces simulated == measured, so it cannot validate anything."""
    row, features, state, models, unanchored_mixed = _stub_network(measured_mixed=140.0)

    anchored = simulate_cpht2(row, features, state, models)
    free = simulate_cpht2(row, features, state, models, apply_mix_bias=False)

    assert anchored["mix_bias_applied"] is True
    assert free["mix_bias_applied"] is False
    # anchored mixed temperature == the measurement, by construction
    assert anchored["mixed_c"] == pytest.approx(140.0, abs=1e-6)
    assert free["mixed_c"] == pytest.approx(unanchored_mixed, abs=1e-3)   # outputs are 4-dp rounded
    # and therefore the two CIT values differ by exactly the reconciliation correction
    assert anchored["cit"] - free["cit"] == pytest.approx(anchored["mix_balance_correction_c"], abs=1e-3)


def test_network_gate_requires_unanchored_reconstruction_and_bounded_mix_correction():
    source = (ROOT / "pipeline" / "export_hybrid_network_model.py").read_text(encoding="utf-8")
    assert "apply_mix_bias=False" in source
    assert "UNANCHORED" in source
    # the gate must combine all four conditions, none of which the identity satisfies
    for condition in ("propagation_mae <= PROPAGATION_MAE_LIMIT_C",
                      "beats_persistence",
                      "correction_bounded"):
        assert condition in source
    assert "anchored_mae_c" in source and "anchored_is_identity" in source


def test_published_network_gate_is_not_passing_on_an_identity():
    """If a snapshot is present, its network gate must not be a tautological pass."""
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    artifact = REPO_ROOT / "dashboard" / status["snapshot"] / "hybrid_network_model.json"
    if not artifact.is_file():
        pytest.skip("hybrid network artifact is optional and absent")
    validation = json.loads(artifact.read_text(encoding="utf-8"))["network_validation"]
    assert "mix_correction_bounded" in validation
    if validation.get("passed"):
        assert validation["anchored_is_identity"] is False or validation["mae_c"] > 0
        assert validation["mix_correction_bounded"] is True
        assert validation["beats_persistence"] is True


# ── screening rule: noise and evidence guards ─────────────────────────────────

def _trigger_cell_source():
    notebook = json.loads(
        (ROOT / "notebooks" / "production" / "14_cit_model_feature_matrix.ipynb")
        .read_text(encoding="utf-8")
    )
    cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and "evidence_status" in "".join(cell.get("source", []))
    ]
    assert cells, "notebook 14 no longer publishes an evidence_status"
    return cells[0]


def test_screening_rule_has_noise_and_minimum_evidence_guards():
    source = _trigger_cell_source()
    for token in ("RECENT_WINDOW_DAYS", "NOISE_SIGMA_MULT", "MIN_CAMPAIGN_DAYS",
                  "MIN_CAMPAIGN_POINTS", "drop_over_noise", "INSUFFICIENT_EVIDENCE",
                  "WITHIN_NOISE", "CANDIDATE_INVESTIGATE"):
        assert token in source, token
    # the single most-recent point must no longer decide an action on its own
    assert "np.median(recent.values)" in source
    assert "'Clean now (past trigger)'" not in source


def test_dashboard_reads_evidence_status_instead_of_label_prose():
    source = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "u.evidence_status" in source
    for state in ("INSUFFICIENT_EVIDENCE", "WITHIN_NOISE", "CANDIDATE_INVESTIGATE"):
        assert state in source
    # old snapshots still render, but "Clean now" is no longer produced or advertised
    assert "a.startsWith('Clean now')" in source
    assert 'label="ต้องล้างด่วน"' not in source


def test_published_recommendations_carry_evidence_status():
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    artifact = REPO_ROOT / "dashboard" / status["snapshot"] / "cleaning_recommendations.json"
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    rows = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    assert rows
    allowed = {"CANDIDATE_INVESTIGATE", "WITHIN_NOISE", "INSUFFICIENT_EVIDENCE",
               "STABLE", "PROJECTED_CROSSING", None}
    for row in rows:
        assert row.get("evidence_status") in allowed
        assert not str(row.get("recommended_action", "")).startswith("Clean now")


# ── interactive scenarios stay out of publishable bytes ───────────────────────

def test_transient_plan_inputs_restores_publishable_artifacts(tmp_path, monkeypatch):
    from backend import server

    monkeypatch.setattr(server, "DASH", tmp_path / "dashboard")
    data_dir = tmp_path / "dashboard" / "data"
    data_dir.mkdir(parents=True)
    plan = data_dir / "cleaning_plan.json"
    plan.write_text('{"published": true}', encoding="utf-8")

    with server._transient_plan_inputs():
        plan.write_text('{"scenario": true}', encoding="utf-8")
        (data_dir / "cost_overrides.json").write_text('{"E113A": 1}', encoding="utf-8")
        assert json.loads(plan.read_text(encoding="utf-8")) == {"scenario": True}

    assert json.loads(plan.read_text(encoding="utf-8")) == {"published": True}
    assert not (data_dir / "cost_overrides.json").exists()


def test_committed_overrides_persist_but_the_plan_artifact_never_does(tmp_path, monkeypatch):
    from backend import server

    monkeypatch.setattr(server, "DASH", tmp_path / "dashboard")
    data_dir = tmp_path / "dashboard" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "cleaning_plan.json").write_text('{"published": true}', encoding="utf-8")

    with server._transient_plan_inputs(commit_inputs=True):
        (data_dir / "cost_overrides.json").write_text('{"E113A": 250000}', encoding="utf-8")
        (data_dir / "cleaning_plan.json").write_text('{"scenario": true}', encoding="utf-8")

    assert json.loads((data_dir / "cost_overrides.json").read_text(encoding="utf-8")) == {"E113A": 250000}
    assert json.loads((data_dir / "cleaning_plan.json").read_text(encoding="utf-8")) == {"published": True}


def test_scenarios_are_appended_to_an_audit_log(tmp_path, monkeypatch):
    from backend import server

    log_path = tmp_path / "interactive_scenarios.jsonl"
    monkeypatch.setattr(server, "SCENARIO_LOG", log_path)
    first = server.append_scenario({"endpoint": "/api/recompute-plan"})
    second = server.append_scenario({"endpoint": "/api/run"})

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["scenario_id"] for line in lines] == [first["scenario_id"], second["scenario_id"]]
    assert all("created_at" in json.loads(line) for line in lines)


def test_quick_upload_never_writes_the_publishable_topology():
    source = (ROOT / "backend" / "server.py").read_text(encoding="utf-8")
    run_block = source[source.index("def do_POST"):source.index("def _review_event")]
    assert "TOPO_OUT" not in run_block          # no write into dashboard/data
    assert "previews" in run_block
    assert "topology_preview" in run_block


# ── crude alignment policy at the pipeline boundary ───────────────────────────

def test_crude_alignment_marks_assays_older_than_the_configured_limit(monkeypatch):
    from src.features.crude_profile import (
        CRUDE_MAX_AGE_ENV, PROPERTY_COLUMNS, align_crude_profile,
    )

    profile = pd.DataFrame({
        "Date": pd.to_datetime(["2026-01-01"]),
        **{column: [1.0] for column in PROPERTY_COLUMNS},
    })
    targets = pd.to_datetime(["2026-01-02", "2026-01-20"])

    monkeypatch.setenv(CRUDE_MAX_AGE_ENV, "7")
    result = align_crude_profile(targets, profile)
    statuses = list(result.frame["crude_alignment_status"])
    assert statuses == ["available", "stale"]
    assert np.isfinite(result.frame[PROPERTY_COLUMNS[0]].iloc[0])
    assert pd.isna(result.frame[PROPERTY_COLUMNS[0]].iloc[1])
    assert result.audit["policy_version"]
    assert result.audit["max_age_days"] == 7
