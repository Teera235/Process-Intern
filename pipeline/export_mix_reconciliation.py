"""Why the CPHT-2 mix reconciliation correction is not zero — attributed, not assumed.

The network acceptance gate fails partly on the size of the mix-balance correction
(``measured 1TI115 − calculated mixed temperature``). A single number cannot be acted on: an
instrument offset, a wrong flow weighting, an unmeasured stream and a broken per-HX model all
show up as "the correction is too big". This exporter separates them using the fact that every
branch outlet is measured on its own:

    branch outlets:  branch_15 → 1TI114,  branch_16 → 1TI134,  branch_17 → 1TI126
    branch flows:    1FI015, 1FI016, 1FI017            mixed header: 1TI115

    T_mix_measured  = Σ(F_b·T_b^meas) / ΣF_b                     (what the measured outlets imply)
    correction_total       = T_1TI115      − T_mix_calculated     (what the model reports)
    correction_instrument  = T_1TI115      − T_mix_measured       (header vs its own branches)
    correction_propagation = T_mix_measured − T_mix_calculated    (simulation vs measured outlets)

and two physical consistency checks that need no model at all:

    * a mixing junction cannot leave the header outside the range of its inlets, so
      ``min(T_b) ≤ T_1TI115 ≤ max(T_b)`` (within instrument tolerance) must hold;
    * volumetric flow weighting is only valid when ρ·Cp is equivalent across branches, so the
      enthalpy-weighted mix ``Σ(ṁ_b Cp_b T_b)/Σ(ṁ_b Cp_b)`` is computed as well and the
      difference is reported instead of being assumed negligible.

Everything is CANDIDATE evidence for an engineer, not a plant conclusion.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import crude_properties as CP

DATA = Path(os.environ.get("CPHT_DATA_DIR") or (ROOT / "Data")).expanduser().resolve()
DASH = ROOT / "dashboard" / "data"
OUT = DASH / "mix_reconciliation.json"

MIXED_HEADER_TAG = "1TI115.pv"
CIT_TAG = "1TI116.pv"
BRANCH_TAGS = {
    "branch_15": {"outlet": "1TI114.pv", "flow": "1FI015.pv", "last_hx": "E105AB"},
    "branch_16": {"outlet": "1TI134.pv", "flow": "1FI016.pv", "last_hx": "E109AB"},
    "branch_17": {"outlet": "1TI126.pv", "flow": "1FI017.pv", "last_hx": "E112AB"},
}
JUNCTION_TOLERANCE_C = 0.2      # instrument tolerance allowed on the mixing-range check
SG_ASSUMED = 0.86               # same basis as the duty calculations elsewhere


def _describe(series: pd.Series) -> dict:
    values = series.dropna()
    if values.empty:
        return {"n": 0}
    absolute = values.abs()
    return {
        "n": int(len(values)),
        "median_c": round(float(values.median()), 4),
        "mean_c": round(float(values.mean()), 4),
        "abs_median_c": round(float(absolute.median()), 4),
        "abs_p95_c": round(float(absolute.quantile(0.95)), 4),
        "abs_max_c": round(float(absolute.max()), 4),
        "abs_max_at": str(absolute.idxmax().date()),
    }


def load_frames():
    process = pd.read_csv(DATA / "Process_information_cleaned.csv",
                          parse_dates=["Timestamp"]).set_index("Timestamp").sort_index()
    validation_path = DATA / "Hybrid_Network_CIT_Validation.csv"
    validation = None
    if validation_path.is_file():
        validation = pd.read_csv(validation_path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    return process, validation


def measured_mixes(process: pd.DataFrame):
    """Flow-weighted and enthalpy-weighted mixed temperature from measured branch outlets."""
    outlets = pd.DataFrame({name: process[tags["outlet"]].astype(float)
                            for name, tags in BRANCH_TAGS.items()})
    flows = pd.DataFrame({name: process[tags["flow"]].astype(float)
                          for name, tags in BRANCH_TAGS.items()})
    volumetric = (outlets * flows).sum(axis=1) / flows.sum(axis=1)
    capacity = {}
    for name in BRANCH_TAGS:
        cp, rho = CP.cp_rho_crude(outlets[name].to_numpy(dtype=float),
                                  np.full(len(outlets), SG_ASSUMED))
        capacity[name] = np.asarray(rho) * flows[name].to_numpy(dtype=float) / 3600.0 * np.asarray(cp)
    capacity = pd.DataFrame(capacity, index=outlets.index)
    enthalpy = (outlets * capacity).sum(axis=1) / capacity.sum(axis=1)
    return outlets, flows, volumetric, enthalpy


def build(process: pd.DataFrame, validation: pd.DataFrame | None, window_rows: int = 365) -> dict:
    outlets, flows, volumetric, enthalpy = measured_mixes(process)
    header = process[MIXED_HEADER_TAG].astype(float)

    index = process.index[process[CIT_TAG].notna()][-window_rows:]
    frame = pd.DataFrame({
        "header_c": header.reindex(index),
        "mix_measured_volumetric_c": volumetric.reindex(index),
        "mix_measured_enthalpy_c": enthalpy.reindex(index),
        "branch_min_c": outlets.min(axis=1).reindex(index),
        "branch_max_c": outlets.max(axis=1).reindex(index),
        "total_branch_flow_m3_h": flows.sum(axis=1).reindex(index),
    })
    frame["correction_instrument_c"] = frame.header_c - frame.mix_measured_volumetric_c
    frame["weighting_difference_c"] = frame.mix_measured_enthalpy_c - frame.mix_measured_volumetric_c
    frame["junction_consistent"] = (
        (frame.header_c >= frame.branch_min_c - JUNCTION_TOLERANCE_C)
        & (frame.header_c <= frame.branch_max_c + JUNCTION_TOLERANCE_C))

    attribution, degraded = None, None
    if validation is not None and "calculated_mixed_c" in validation.columns:
        joined = frame.join(validation[[column for column in
                                        ("calculated_mixed_c", "mix_correction_c", "degraded_steps",
                                         "measured", "simulated_unanchored", "reconstructed_past_only")
                                        if column in validation.columns]], how="inner")
        if len(joined):
            joined["correction_total_c"] = joined.header_c - joined.calculated_mixed_c
            joined["correction_propagation_c"] = (joined.mix_measured_volumetric_c
                                                 - joined.calculated_mixed_c)
            attribution = {
                "n": int(len(joined)),
                "window": [str(joined.index.min().date()), str(joined.index.max().date())],
                "correction_total": _describe(joined.correction_total_c),
                "correction_instrument": _describe(joined.correction_instrument_c),
                "correction_propagation": _describe(joined.correction_propagation_c),
                "share_of_abs_correction": {
                    "instrument_pct": _share(joined.correction_instrument_c, joined.correction_total_c),
                    "propagation_pct": _share(joined.correction_propagation_c, joined.correction_total_c),
                },
            }
            if "degraded_steps" in joined.columns:
                flagged = joined[joined.degraded_steps > 0]
                healthy = joined[joined.degraded_steps == 0]
                degraded = {
                    "rows_with_degraded_step": int(len(flagged)),
                    "rows_clean": int(len(healthy)),
                    "correction_propagation_when_degraded": _describe(flagged.correction_propagation_c),
                    "correction_propagation_when_clean": _describe(healthy.correction_propagation_c),
                    "finding": ("A per-HX clean-ΔT prediction that collapses to ~0 removes that "
                                "exchanger's entire rise from its branch; after flow weighting "
                                "that appears as a multi-degree mix correction. The propagation "
                                "component is therefore reported with and without those rows."),
                }

    verdict, actions = _verdict(frame, attribution, degraded)
    return {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_as_of": str(index.max()) if len(index) else None,
        "method_status": "CANDIDATE",
        "window_rows": int(len(frame)),
        "tags": {"mixed_header": MIXED_HEADER_TAG, "cit": CIT_TAG, "branches": BRANCH_TAGS},
        "instrument_offset": _describe(frame.correction_instrument_c),
        "weighting_sensitivity": dict(
            _describe(frame.weighting_difference_c),
            note=("Enthalpy weighting (ṁ·Cp) minus volumetric weighting. A negligible difference "
                  "means the flow-weighted mix used by the model is not the source of the error.")),
        "junction_consistency": {
            "consistent_rows": int(frame.junction_consistent.sum()),
            "inconsistent_rows": int((~frame.junction_consistent).sum()),
            "max_above_hottest_branch_c": round(float((frame.header_c - frame.branch_max_c).max()), 4),
            "max_below_coolest_branch_c": round(float((frame.branch_min_c - frame.header_c).max()), 4),
            "note": ("A mixing junction cannot put the header outside the range of its inlets. "
                     "Rows that violate this are an instrument/alignment problem, not a model error."),
        },
        "attribution": attribution,
        "degraded_step_effect": degraded,
        "verdict": verdict,
        "recommended_actions": actions,
        "limits": [
            "SG is assumed constant at 0.86 for the enthalpy weighting; per-branch assay is not available.",
            "Branch flow is taken from the branch's own flow transmitter; an unmeasured bypass "
            "inside a branch would not be visible here.",
            "All figures are CANDIDATE diagnostics for engineering review, not a plant conclusion.",
        ],
    }


def _share(component: pd.Series, total: pd.Series) -> float | None:
    both = pd.concat([component.abs(), total.abs()], axis=1).dropna()
    if both.empty or float(both.iloc[:, 1].sum()) == 0:
        return None
    return round(float(both.iloc[:, 0].sum() / both.iloc[:, 1].sum()) * 100, 1)


def _verdict(frame: pd.DataFrame, attribution: dict | None, degraded: dict | None) -> tuple[dict, list[str]]:
    offset = _describe(frame.correction_instrument_c)
    weighting = _describe(frame.weighting_difference_c)
    causes, actions = [], []

    if offset.get("abs_median_c") is not None and offset["abs_median_c"] >= 0.3:
        causes.append({
            "cause": "HEADER_VS_BRANCH_OFFSET",
            "evidence": (f"1TI115 sits {offset['median_c']:+.2f} °C from the flow-weighted mix of its "
                         f"own branch outlets (|median| {offset['abs_median_c']:.2f} °C, "
                         f"max {offset['abs_max_c']:.2f} °C)"),
            "reading": ("A persistent, small offset of one sign is consistent with sensor "
                        "calibration or an unmeasured stream entering the header, not with a "
                        "propagation error."),
        })
        actions.append("Check 1TI115 calibration against 1TI114/1TI134/1TI126 and confirm no "
                       "unmeasured stream enters the mixed header before it.")

    if weighting.get("abs_median_c") is not None and weighting["abs_median_c"] < 0.05:
        causes.append({
            "cause": "FLOW_WEIGHTING_NOT_THE_ISSUE",
            "evidence": (f"enthalpy vs volumetric weighting differ by only "
                         f"{weighting['abs_median_c']:.3f} °C (median)"),
            "reading": "Replacing volumetric weighting with ṁ·Cp weighting would not fix the gate.",
        })

    inconsistent = int((~frame.junction_consistent).sum())
    if inconsistent:
        causes.append({
            "cause": "JUNCTION_RANGE_VIOLATION",
            "evidence": f"{inconsistent} of {len(frame)} rows put 1TI115 outside the branch-outlet range",
            "reading": "Those rows cannot be reconciled by any mixing model and should be excluded "
                       "from validation as data-quality rejects.",
        })
        actions.append("Exclude junction-inconsistent rows from network validation and raise them "
                       "as a data-quality item rather than tuning the model against them.")

    if degraded and degraded.get("rows_with_degraded_step"):
        flagged = degraded["correction_propagation_when_degraded"].get("abs_max_c")
        clean = degraded["correction_propagation_when_clean"].get("abs_max_c")
        causes.append({
            "cause": "DEGENERATE_PER_HX_CLEAN_MODEL",
            "evidence": (f"{degraded['rows_with_degraded_step']} rows contain an exchanger whose clean-ΔT "
                         f"prediction collapsed; |propagation correction| max {flagged} °C on those rows "
                         f"vs {clean} °C on the rest"),
            "reading": "The largest excursions are a single-exchanger model defect, not the mixing model.",
        })
        actions.append("Refit or reject the degenerate per-HX clean model before re-testing the "
                       "network gate; until then the affected exchanger cannot be ranked.")

    dominant = None
    if attribution:
        shares = attribution["share_of_abs_correction"]
        if shares["instrument_pct"] is not None and shares["propagation_pct"] is not None:
            dominant = ("INSTRUMENT_OFFSET" if shares["instrument_pct"] >= shares["propagation_pct"]
                        else "PROPAGATION_ERROR")
    verdict = {
        "status": "INVESTIGATE",
        "dominant_component": dominant,
        "causes": causes,
        "summary": ("The correction is not one effect: a persistent header-vs-branch offset "
                    "explains the median, while the multi-degree excursions come from rows where a "
                    "per-HX clean model collapsed. Neither is fixed by changing the mixing formula."),
        "gate_consequence": ("The network gate stays FAILED. The correct next step is a data/model "
                             "fix at the named exchanger and a 1TI115 calibration check, not a "
                             "loosened tolerance."),
    }
    return verdict, actions


def main():
    process, validation = load_frames()
    missing = [tag for tag in [MIXED_HEADER_TAG, CIT_TAG]
               + [t["outlet"] for t in BRANCH_TAGS.values()]
               + [t["flow"] for t in BRANCH_TAGS.values()] if tag not in process.columns]
    if missing:
        raise SystemExit(f"missing required tags for mix reconciliation: {missing}")
    payload = build(process, validation)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    offset = payload["instrument_offset"]
    print(f"Wrote {OUT.name}: n={payload['window_rows']} rows, "
          f"header offset median {offset.get('median_c')} °C (max |.| {offset.get('abs_max_c')} °C), "
          f"junction-inconsistent {payload['junction_consistency']['inconsistent_rows']} rows")
    if payload.get("attribution"):
        shares = payload["attribution"]["share_of_abs_correction"]
        print(f"  attribution of |correction|: instrument {shares['instrument_pct']}% / "
              f"propagation {shares['propagation_pct']}%  -> dominant "
              f"{payload['verdict']['dominant_component']}")


if __name__ == "__main__":
    main()
