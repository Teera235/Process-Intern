"""Economics uncertainty intervals and the joint-simulation ceiling."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pipeline.export_economics as ECON
from src.network.hybrid import CPHT2_BRANCHES, TERMINAL_ALTERNATES, counterfactuals, simulate_cpht2
from tests.test_decision_soundness import _stub_network

ROOT = Path(__file__).resolve().parent.parent


def test_bootstrap_interval_widens_with_event_spread():
    rng = np.random.default_rng(1)
    tight = ECON._cit_gain_draws(rng, 3000, samples=[4.0, 4.1, 3.9, 4.05])
    wide = ECON._cit_gain_draws(rng, 3000, samples=[0.5, 4.0, 8.0, 2.0])

    tight_interval = ECON._percentiles(tight)
    wide_interval = ECON._percentiles(wide)
    tight_width = tight_interval["p90"] - tight_interval["p10"]
    wide_width = wide_interval["p90"] - wide_interval["p10"]
    assert wide_width > tight_width * 3
    assert tight_interval["p10"] <= tight_interval["p50"] <= tight_interval["p90"]


def test_single_event_gets_an_assumed_spread_not_certainty():
    rng = np.random.default_rng(2)
    draws = ECON._cit_gain_draws(rng, 2000, samples=[3.0])
    interval = ECON._percentiles(draws)
    assert interval["p10"] < 3.0 < interval["p90"]      # never presented as exact
    assert interval["p10"] > 0


def test_saving_draws_propagate_price_efficiency_and_decay_uncertainty():
    rng = np.random.default_rng(3)
    cit = np.full(4000, 2.0)
    draws = ECON.saving_draws(rng, cit, feed_kbd=80.0)
    point = 2.0 * ECON.PLANT["STD_ENERGY"] * 80.0 * ECON.PLANT["NG_PRICE"] * \
        ECON.PLANT["DAYS_PER_YEAR"] * ECON.PLANT["CIT_DECAY_FACTOR"]
    interval = ECON._percentiles(draws, digits=0)
    assert interval["p10"] < point < interval["p90"]
    assert (draws >= 0).all()


def test_negative_cit_draws_never_produce_a_saving():
    rng = np.random.default_rng(4)
    draws = ECON.saving_draws(rng, np.full(100, -1.0), feed_kbd=80.0)
    assert (draws == 0).all()


def test_joint_counterfactuals_are_unanchored_so_branch_hx_are_not_structurally_zero():
    """With the mix anchor on, every non-terminal recovery is exactly 0 by construction."""
    row, features, state, models, _ = _stub_network(observed_dt=4.0, clean_dt=5.0,
                                                   measured_mixed=140.0)
    branch_hx = [hx for branch in CPHT2_BRANCHES.values() for hx in branch]

    anchored, _ = counterfactuals(row, features, state, models, apply_mix_bias=True)
    unanchored, _ = counterfactuals(row, features, state, models, apply_mix_bias=False)

    anchored_branch = [r["cit_recovery_c"] for r in anchored if r["HX"] in branch_hx]
    unanchored_branch = [r["cit_recovery_c"] for r in unanchored if r["HX"] in branch_hx]
    assert set(anchored_branch) == {0.0}                    # the published failure mode
    assert max(unanchored_branch) > 0.0                     # physical propagation is visible
    # default must be the unanchored (usable) basis
    default, _ = counterfactuals(row, features, state, models)
    assert [r["cit_recovery_c"] for r in default] == [r["cit_recovery_c"] for r in unanchored]


class _InletDependentModel:
    """Clean ΔT falls as the inlet rises (approach-temperature behaviour), so the benefit of
    cleaning an upstream HX genuinely changes what a downstream HX can add."""

    def __init__(self, hx, clean_dt):
        self.hx = hx
        self.clean_dt = clean_dt
        self.cold_in_tag = f"{hx}_ci"
        self.cold_out_tag = f"{hx}_co"
        self.cold_flow_tag = f"{hx}_flow"
        self.status = "ACCEPTED"
        self.accepted = True

    def predict_dt(self, row, cold_in_override=None):
        inlet = cold_in_override if cold_in_override is not None else row.get(self.cold_in_tag)
        if inlet is None:
            return self.clean_dt
        return max(0.5, self.clean_dt * (1.0 - (float(inlet) - 100.0) / 400.0))


def test_joint_set_is_simulated_together_not_summed():
    row, features, state, models, _ = _stub_network(observed_dt=4.0, clean_dt=6.0)
    models = {hx: _InletDependentModel(hx, 6.0) for hx in models}
    branch = list(CPHT2_BRANCHES["branch_16"])[:2]
    base = simulate_cpht2(row, features, state, models, apply_mix_bias=False)["cit"]
    singles = [simulate_cpht2(row, features, state, models, {hx}, apply_mix_bias=False)["cit"] - base
               for hx in branch]
    joint = simulate_cpht2(row, features, state, models, set(branch), apply_mix_bias=False)["cit"] - base

    assert joint > 0
    # a series train shares heat: the joint gain is NOT the naive sum of the singles
    assert joint != pytest.approx(sum(singles), rel=1e-3)
    assert joint < sum(singles)      # interaction is negative here (additive overstates)


def test_published_economics_carries_intervals_and_a_defensible_ceiling():
    from pipeline.run_integrity import ROOT as REPO_ROOT, published_snapshot_status

    status = published_snapshot_status()
    if not status["ready"]:
        pytest.skip("no verified published snapshot in this working copy")
    econ = json.loads((REPO_ROOT / "dashboard" / status["snapshot"] / "economics.json")
                      .read_text(encoding="utf-8"))
    totals = econ["totals"]
    for key in ("cum_cit_C_p10", "cum_cit_C_p90", "saving_thb_yr_p10", "saving_thb_yr_p90",
                "defensible_cit_gain_C", "defensible_saving_thb_yr", "joint_simulation"):
        assert key in totals, key
    assert totals["defensible_cit_gain_C"] <= totals["cum_cit_C"] + 1e-9
    assert totals["saving_thb_yr_p10"] <= totals["saving_thb_yr_p90"]
    for row in econ["per_hx"]:
        assert row["cit_gain_p10_C"] <= row["cit_gain_p50_C"] <= row["cit_gain_p90_C"]
        assert row["uncertainty_basis"] in ("bootstrap_of_audited_events", "assumed_relative_spread")


def test_economics_refuses_a_non_monotonic_joint_curve_as_a_ceiling():
    source = (ROOT / "pipeline" / "export_economics.py").read_text(encoding="utf-8")
    assert "joint_usable = bool(joint_rows) and bool(joint_status.get('monotonic', False))" in source
    assert "defensible_cit_gain_C" in source
    hybrid = (ROOT / "pipeline" / "export_hybrid_network_model.py").read_text(encoding="utf-8")
    assert "monotonic_vs_previous" in hybrid
    assert "_joint_cumulative" in hybrid
    # the network model must be published BEFORE economics so the ceiling is same-generation
    from pipeline.run_all import POST

    labels = [label for label, _ in POST]
    assert labels.index('hybrid 16-position network model') < labels.index('economics (CIT->฿)')
    # and network diagnostics still runs after economics, which it reads
    assert labels.index('economics (CIT->฿)') < labels.index('network condition/consequence diagnostics')
