"""The customer-facing deck must not become a second, softer version of the truth.

It reads the same verified snapshot as the workbench, fails closed without one, and is required
to carry the uncomfortable numbers (past-only error, attributable-event shortfall, the energy
constant verdict) on the same slides as the value story.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "dashboard" / "deck.html"


def test_deck_verifies_the_snapshot_before_reading_any_artifact():
    page = DECK.read_text(encoding="utf-8")
    gate = page.index("if (!status.ready) return failClosed(status);")
    load = page.index("getJSON('cleaning_scenarios.json')")
    assert gate < load
    assert "/api/snapshot-status" in page


def test_deck_states_the_decision_pole_and_never_claims_a_schedule():
    page = DECK.read_text(encoding="utf-8")
    assert "INVESTIGATE — DO NOT SCHEDULE" in page
    assert "ไม่ใช่คำสั่งล้าง" in page
    assert "ไม่เขียนค่าใด ๆ กลับไปที่ DCS" in page
    assert "CANDIDATE" in page


def test_deck_carries_the_limitations_not_only_the_value():
    page = DECK.read_text(encoding="utf-8")
    # the honest error, the evidence shortfall and the energy-constant verdict must all appear
    assert "past_only_reconstruction" in page
    assert "cleaning_efficacy" in page and "shortfall" in page
    assert "energy_constant" in page and "สูงเกินจริง" in page
    # and the resolution floor caveat on the ranked table
    assert "cit_uncertainty_floor_C" in page


def test_deck_reads_published_values_and_computes_no_engineering():
    page = DECK.read_text(encoding="utf-8")
    for forbidden in ("Math.exp(", "1.4826", "predict", "0.74 *"):
        assert forbidden not in page
    # the only arithmetic allowed is presentation-level (unit scaling and a difference of two
    # published series endpoints)
    assert "deltaEndOfYear" in page


def test_deck_is_keyboard_navigable_and_printable():
    page = DECK.read_text(encoding="utf-8")
    assert "ArrowRight" in page and "ArrowLeft" in page
    assert "aria-label=\"สไลด์ถัดไป\"" in page
    assert "@media print" in page
    assert "aria-current" in page


def test_deck_is_linked_from_both_surfaces_and_shipped_in_the_demo():
    index = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    workbench = (ROOT / "dashboard" / "scenario.html").read_text(encoding="utf-8")
    assert "./deck.html" in index and "./deck.html" in workbench

    builder = (ROOT / "deploy" / "anonymize_data.py").read_text(encoding="utf-8")
    assert "'scenario.html', 'deck.html'" in builder
    assert "window.__DEMO__=true" in builder
